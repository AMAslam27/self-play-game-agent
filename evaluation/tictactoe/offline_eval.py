"""Evaluate a saved Tic-Tac-Toe checkpoint without resuming training."""

import argparse
import json
import logging
import platform
import random
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from evaluation.common.artifacts import display_project_path
from evaluation.common.database import PROJECT_ROOT
from evaluation.common.model_registry import (
    DEFAULT_REGISTRY_PATH,
    checkpoint_hash,
    connect_registry,
    protocol_identity,
)
from evaluation.common.recorder import ModelIdentity
from evaluation.common.reporting import (
    CSV_FIELDS,
    create_assessment_directory,
    loss_statistics,
    run_assessment,
    stop_on_interrupt,
    summarise,
    validate_settings,
)
from evaluation.common.reporting import (
    format_loss_statistics as _format_loss_statistics,
)
from evaluation.common.uncertainty import CONFIDENCE_LEVEL
from evaluation.tictactoe.matches import (
    evaluate_matches,
    evaluation_seed,
    make_opponent,
)
from games.tictactoe.rules import TicTacToe
from players.load_checkpoints import load_model_checkpoint, resolve_checkpoint
from players.saved_agent import SavedAgentPlayer
from players.tictactoe_player import TicTacToePlayerAdapter, build_tictactoe_model
from training.checkpoints import preserve_rng_state
from utils.timestamps import utc_now

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "tictactoe" / "evaluations"
EVALUATOR_VERSION = "tictactoe-sampled-v1"
logger = logging.getLogger(__name__)


def _validate_settings(opponents, seats, seeds, games):
    validate_settings(opponents, seats, seeds, games, ("random", "minimax"))


def _load_player(
    selection: str | Path, registry_path: Path, protocol_id: str | None, device: str
) -> tuple[SavedAgentPlayer[TicTacToe, int], ModelIdentity, dict[str, Any]]:
    expected_hash = None
    if isinstance(selection, str) and selection in ("latest", "best"):
        with closing(connect_registry(registry_path)) as registry:
            path = resolve_checkpoint(
                selection, connection=registry, protocol_id=protocol_id
            )
            record = registry.execute(
                "SELECT checkpoint_hash, protocol_id FROM model_checkpoints WHERE path=? AND is_final=1",
                (str(path),),
            ).fetchone()
            if record is None:
                raise ValueError("Selected checkpoint is no longer registered")
            expected_hash = record["checkpoint_hash"]
            protocol_id = record["protocol_id"]
    else:
        path = resolve_checkpoint(selection)
    identity = checkpoint_hash(path)
    if expected_hash is not None and expected_hash != identity:
        raise ValueError("Selected checkpoint changed after resolution")
    loaded = load_model_checkpoint(path, build_tictactoe_model, device)
    if checkpoint_hash(path) != identity:
        raise ValueError("Checkpoint changed while loading the model")
    name = str(loaded.config.get("experiment", {}).get("name", loaded.run_id))
    model = ModelIdentity(
        loaded.run_id, name, str(path), identity, str(selection), protocol_id
    )
    policy = SavedAgentPlayer(loaded.model, TicTacToePlayerAdapter(), device=device)
    return policy, model, loaded.config


def _loss_statistics(opponent, games, losses, *, complete_batch=True):
    return loss_statistics(
        games,
        losses,
        deterministic=opponent == "minimax",
        complete_batch=complete_batch,
    )


def _summarise(batches, opponents, seats, seed_count):
    return summarise(batches, opponents, seats, seed_count, _loss_statistics)


def evaluate_checkpoint(
    selection: str | Path,
    *,
    opponents: Sequence[str] = ("random", "minimax"),
    seats: Sequence[str] = ("x", "o"),
    seeds: Sequence[int] = (12345,),
    games: int = 1000,
    device: str = "auto",
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    protocol_id: str | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Save a unique assessment directory; never alter training artifacts.

    Games are requested per opponent, seat, and base seed. Each combination
    receives an independent opponent RNG, using the training seed-offset rule.
    Completed games are committed to SQLite individually. Batch CSV/JSON results
    are flushed after each batch, including gracefully interrupted batches.
    Failures preserve metadata and recorded games, then propagate to callers.
    Offline evidence is separate from the registry's existing ranking inputs.
    """
    opponents, seats, seeds = tuple(opponents), tuple(seats), tuple(seeds)
    _validate_settings(opponents, seats, seeds, games)
    if protocol_id is not None and selection != "best":
        raise ValueError("protocol_id is only used when selecting best")
    stop = should_stop if should_stop is not None else lambda: False
    policy, model, config = _load_player(selection, registry_path, protocol_id, device)
    protocol = {
        "game": "tictactoe",
        "evaluator_id": EVALUATOR_VERSION,
        "opponents": list(opponents),
        "seats": list(seats),
        "base_seeds": list(seeds),
        "games_per_opponent_per_seat_per_seed": games,
        "epsilon": 0.0,
        "encoding": "current-player-relative-v1",
        "selection": "greedy-lowest-index-v1",
        "seed_rule": "base + opponent_index * 2 + (seat == o)",
        "minimax_tie_break": "lowest-index-v1",
    }
    assessment_protocol, _ = protocol_identity(protocol)
    evaluation_model = replace(model, protocol_id=assessment_protocol)
    directory = create_assessment_directory(output_root)
    assessment_id = directory.name
    batches: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "schema_version": 2,
        "assessment_id": assessment_id,
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "model": asdict(model),
        "model_config": config,
        "device": str(policy.device),
        "protocol_id": assessment_protocol,
        "protocol": protocol,
        "runtime": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
        },
        "requested_batches": len(opponents) * len(seats) * len(seeds),
        "uncertainty": {
            "metric": "loss_rate",
            "method": "wilson",
            "confidence_level": CONFIDENCE_LEVEL,
            "units": "proportion",
            "scope": "Sampling uncertainty for a fixed model against the random opponent",
            "assumption": "Independent games with a fixed loss probability",
            "excluded_opponents": ["minimax"],
            "incomplete_batches": "Excluded from intervals and pooled summaries",
            "training_seed_variation": "Not estimated",
        },
        "batches": batches,
        "active_batch": None,
        "summary": [],
    }
    combinations = (
        {
            "base_seed": base_seed,
            "seed": evaluation_seed(base_seed, index, seat),
            "opponent": opponent,
            "seat": seat,
        }
        for base_seed in seeds
        for index, opponent in enumerate(opponents)
        for seat in seats
    )

    def evaluate_batch(batch, recorder):
        return evaluate_matches(
            policy,
            make_opponent(batch["opponent"], random.Random(batch["seed"])),
            seat=batch["seat"],
            games=games,
            recorder=recorder,
            agent_label=f"dqn:{model.experiment_run_id}",
            opponent_label=batch["opponent"],
            seed=batch["seed"],
            model=evaluation_model,
            should_stop=stop,
        )

    with preserve_rng_state():
        return run_assessment(
            directory,
            metadata,
            combinations,
            evaluate_batch,
            _loss_statistics,
            lambda rows: _summarise(rows, opponents, seats, len(seeds)),
            fields=CSV_FIELDS,
            should_stop=stop,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--agent", choices=("latest", "best"))
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--protocol", help="Registry protocol ID used to select best")
    parser.add_argument(
        "--opponents",
        nargs="+",
        choices=("random", "minimax"),
        default=["random", "minimax"],
    )
    parser.add_argument("--seats", nargs="+", choices=("x", "o"), default=["x", "o"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[12345])
    parser.add_argument(
        "--games", type=int, default=1000, help="Games per opponent, seat, and seed"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    if args.protocol is not None and args.agent != "best":
        parser.error("--protocol requires --agent best")
    try:
        _validate_settings(args.opponents, args.seats, args.seeds, args.games)
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with stop_on_interrupt() as should_stop:
        try:
            directory = evaluate_checkpoint(
                args.checkpoint if args.checkpoint is not None else args.agent,
                opponents=args.opponents,
                seats=args.seats,
                seeds=args.seeds,
                games=args.games,
                device=args.device,
                registry_path=args.registry,
                protocol_id=args.protocol,
                output_root=args.output_root,
                should_stop=should_stop,
            )
        except Exception as error:
            logging.error("Offline evaluation failed: %s", error)
            return 1
    metadata = json.loads((directory / "assessment.json").read_text(encoding="utf-8"))
    print(
        f"Agent: {metadata['model']['experiment_name']} | checkpoint {display_project_path(metadata['model']['checkpoint_path'])}"
    )
    for row in metadata["summary"]:
        average = (
            f"{row['average_return']:.3f}"
            if row["average_return"] is not None
            else "n/a"
        )
        print(
            f"vs {row['opponent']}, agent {row['seat'].upper()}: {row['wins']} wins, {row['draws']} draws, {row['losses']} losses | {_format_loss_statistics(row)} | return {average} | {row['completed_seed_batches']}/{row['requested_seed_batches']} complete seed batches"
        )
    print(f"Assessment {metadata['status']}: {display_project_path(directory)}")
    return 0 if metadata["status"] == "completed" else 130


if __name__ == "__main__":
    raise SystemExit(main())
