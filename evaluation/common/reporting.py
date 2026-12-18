"""Shared batch statistics and assessment persistence."""

import csv
import logging
import signal
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from evaluation.common.database import connect_database
from evaluation.common.recorder import RunRecorder
from evaluation.common.uncertainty import CONFIDENCE_LEVEL, wilson_interval
from training.metrics import write_json
from training.utils import _require_positive_integer
from utils.timestamps import utc_now

logger = logging.getLogger(__name__)


@contextmanager
def stop_on_interrupt():
    """Finish the current game on first Ctrl+C; interrupt immediately on second."""
    requested = False

    def request_stop(_signal, _frame):
        nonlocal requested
        if requested:
            raise KeyboardInterrupt
        requested = True
        logger.info("Stop requested; finishing the current game")

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        yield lambda: requested
    finally:
        signal.signal(signal.SIGINT, previous)


def create_assessment_directory(output_root: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H-%M-%S_%f_UTC")
    directory = Path(output_root).expanduser().resolve() / f"{stamp}_{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def run_assessment(
    directory: Path,
    metadata: dict[str, Any],
    combinations: Iterable[dict[str, Any]],
    evaluate_batch: Callable,
    statistics: Callable,
    summary: Callable,
    *,
    fields: Sequence[str],
    should_stop: Callable[[], bool],
) -> Path:
    """Persist batches and partial evidence using one lifecycle for both games."""
    batches = metadata["batches"]
    status = "completed"
    write_json(directory / "assessment.json", metadata)
    try:
        with (
            closing(connect_database(directory / "games.sqlite3")) as connection,
            (directory / "evaluation.csv").open(
                "x", newline="", encoding="utf-8"
            ) as stream,
        ):
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            stream.flush()
            for batch in combinations:
                if should_stop():
                    status = "interrupted"
                    break
                metadata["active_batch"] = batch
                write_json(directory / "assessment.json", metadata)
                result = evaluate_batch(batch, RunRecorder(connection))
                row = {
                    **batch,
                    **asdict(result),
                    "average_return": result.average_return,
                    **statistics(
                        batch["opponent"],
                        result.games,
                        result.losses,
                        complete_batch=result.status == "completed",
                    ),
                }
                batches.append(row)
                metadata["active_batch"] = None
                writer.writerow(row)
                stream.flush()
                metadata["summary"] = summary(batches)
                write_json(directory / "assessment.json", metadata)
                logger.info(
                    "vs %s, seat %s: %s games (%s)",
                    batch["opponent"],
                    batch["seat"].upper(),
                    result.games,
                    result.status,
                )
                if result.status != "completed":
                    status = "interrupted"
                    break
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as error:
        status = "failed"
        metadata["error"] = str(error)
        raise
    finally:
        metadata.update(status=status, finished_at=utc_now(), summary=summary(batches))
        write_json(directory / "assessment.json", metadata)
    return directory


def loss_statistics(
    games: int,
    losses: int,
    *,
    deterministic: bool = False,
    complete_batch: bool = True,
    deterministic_reason: str = "deterministic_opponent",
) -> dict[str, Any]:
    """Describe observed losses and interval applicability explicitly."""
    reason = None
    if not complete_batch:
        reason = "incomplete_batch"
    elif not games:
        reason = "no_completed_games"
    elif deterministic:
        reason = deterministic_reason
    lower, upper = wilson_interval(losses, games) if reason is None else (None, None)
    return {
        "loss_rate": losses / games if games else None,
        "loss_rate_ci_lower": lower,
        "loss_rate_ci_upper": upper,
        "loss_rate_ci_method": "wilson" if reason is None else None,
        "loss_rate_ci_confidence": CONFIDENCE_LEVEL if reason is None else None,
        "loss_rate_ci_reason": reason,
    }


def summarise(
    batches: list[dict[str, Any]],
    opponents: Sequence[str],
    seats: Sequence[str],
    batch_count: int,
    statistics: Callable[..., dict[str, Any]],
    *,
    batch_type: str = "seed",
) -> list[dict[str, Any]]:
    """Pool only full batches; partial batches remain available as audit rows."""
    summary = []
    for opponent in opponents:
        for seat in seats:
            rows = [
                row
                for row in batches
                if row["opponent"] == opponent
                and row["seat"] == seat
                and row["status"] == "completed"
            ]
            counts = {
                key: sum(row[key] for row in rows)
                for key in ("games", "wins", "draws", "losses")
            }
            summary.append(
                {
                    "opponent": opponent,
                    "seat": seat,
                    **counts,
                    **statistics(opponent, counts["games"], counts["losses"]),
                    f"completed_{batch_type}_batches": len(rows),
                    f"requested_{batch_type}_batches": batch_count,
                    "average_return": (counts["wins"] - counts["losses"])
                    / counts["games"]
                    if counts["games"]
                    else None,
                }
            )
    return summary


def format_loss_statistics(row: dict[str, Any]) -> str:
    rate = f"{row['loss_rate']:.2%}" if row["loss_rate"] is not None else "n/a"
    if row["loss_rate_ci_lower"] is not None:
        return f"loss {rate} (95% CI {row['loss_rate_ci_lower']:.2%}-{row['loss_rate_ci_upper']:.2%})"
    reason = str(row["loss_rate_ci_reason"]).replace("_", " ")
    return f"loss {rate} (95% CI N/A: {reason})"


CSV_FIELDS = [
    "base_seed",
    "seed",
    "opponent",
    "seat",
    "games",
    "wins",
    "draws",
    "losses",
    "average_return",
    "loss_rate",
    "loss_rate_ci_lower",
    "loss_rate_ci_upper",
    "loss_rate_ci_method",
    "loss_rate_ci_confidence",
    "loss_rate_ci_reason",
    "duration_seconds",
    "status",
    "db_run_id",
]


def validate_settings(
    opponents: Sequence[str],
    seats: Sequence[str],
    seeds: Sequence[int],
    games: int,
    allowed_opponents: Sequence[str] = (),
) -> None:
    _require_positive_integer(games, "games")
    for name, values, allowed in (
        ("opponents", opponents, allowed_opponents),
        ("seats", seats, ("x", "o")),
    ):
        if not values or any(value not in allowed for value in values):
            raise ValueError(f"Invalid evaluation {name}")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate evaluation {name}")
    if not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32
        for seed in seeds
    ):
        raise ValueError("Evaluation seeds must be integers in [0, 2**32)")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate evaluation seeds")
