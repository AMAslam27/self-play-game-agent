"""Run repeatable Connect Four baseline matches and save isolated assessments."""

import argparse
import json
import logging
import platform
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from evaluation.common.artifacts import display_project_path
from evaluation.common.database import PROJECT_ROOT
from evaluation.common.model_registry import protocol_identity
from evaluation.common.reporting import (
    CSV_FIELDS,
    create_assessment_directory,
    format_loss_statistics,
    loss_statistics,
    run_assessment,
    stop_on_interrupt,
    summarise,
    validate_settings,
)
from evaluation.common.uncertainty import CONFIDENCE_LEVEL
from evaluation.connect4.matches import (
    POLICIES,
    SEED_RULE,
    batch_seed,
    evaluate_matches,
    make_policy,
    policy_definition,
)
from training.utils import _require_positive_integer
from utils.timestamps import utc_now

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "connect4" / "evaluations"
EVALUATOR_VERSION = "connect4-sampled-v1"


def evaluate(
    policy: str = "alpha_beta",
    *,
    depth: int = 4,
    opponents: Sequence[str] = ("random",),
    opponent_depth: int = 4,
    seats: Sequence[str] = ("x", "o"),
    seeds: Sequence[int] = (12345,),
    games: int = 100,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Games are requested per opponent, candidate seat and base seed.

    Each batch resets independent candidate/opponent RNGs. Deterministic
    policies start from the empty board and repeat regardless of seed.
    """
    opponents, seats, seeds = tuple(opponents), tuple(seats), tuple(seeds)
    validate_settings(opponents, seats, seeds, games, POLICIES)
    _require_positive_integer(opponent_depth, "opponent_depth")
    candidate = policy_definition(policy, depth)
    opponent_definitions = {
        name: policy_definition(name, opponent_depth) for name in opponents
    }
    stop = should_stop if should_stop is not None else lambda: False
    protocol = {
        "game": "connect4",
        "evaluator_id": EVALUATOR_VERSION,
        "candidate": candidate,
        "opponents": opponent_definitions,
        "seats": list(seats),
        "base_seeds": list(seeds),
        "games_per_opponent_per_seat_per_seed": games,
        "seed_rule": SEED_RULE,
        "initial_position": "empty-board-v1",
    }
    identity, _ = protocol_identity(protocol)
    directory = create_assessment_directory(output_root)
    metadata = {
        "schema_version": 1,
        "assessment_id": directory.name,
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "protocol_id": identity,
        "protocol": protocol,
        "runtime": {"python": platform.python_version()},
        "requested_batches": len(opponents) * len(seats) * len(seeds),
        "uncertainty": {
            "metric": "loss_rate",
            "method": "wilson",
            "confidence_level": CONFIDENCE_LEVEL,
            "scope": "Sampling uncertainty for fixed policies with at least one random participant",
            "assumption": "Independent games with a fixed loss probability",
            "deterministic_matchups": "Intervals omitted; seeds do not vary the opening",
            "incomplete_batches": "Excluded from intervals and pooled summaries",
        },
        "batches": [],
        "active_batch": None,
        "summary": [],
    }
    combinations = (
        {
            "base_seed": base_seed,
            "seed": batch_seed(base_seed, opponent, seat, "opponent"),
            "candidate_seed": batch_seed(base_seed, opponent, seat, "candidate"),
            "opponent": opponent,
            "seat": seat,
        }
        for base_seed in seeds
        for opponent in opponents
        for seat in seats
    )

    def statistics(opponent, games, losses, *, complete_batch=True):
        return loss_statistics(
            games,
            losses,
            deterministic=policy != "random" and opponent != "random",
            deterministic_reason="deterministic_matchup",
            complete_batch=complete_batch,
        )

    def evaluate_batch(batch, recorder):
        return evaluate_matches(
            make_policy(policy, random.Random(batch["candidate_seed"]), depth),
            make_policy(
                batch["opponent"], random.Random(batch["seed"]), opponent_depth
            ),
            seat=batch["seat"],
            games=games,
            recorder=recorder,
            agent_label=policy,
            opponent_label=batch["opponent"],
            seed=batch["seed"],
            should_stop=stop,
        )

    return run_assessment(
        directory,
        metadata,
        combinations,
        evaluate_batch,
        statistics,
        lambda rows: summarise(rows, opponents, seats, len(seeds), statistics),
        fields=[*CSV_FIELDS, "candidate_seed"],
        should_stop=stop,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=POLICIES, default="alpha_beta")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--opponents", nargs="+", choices=POLICIES, default=["random"])
    parser.add_argument("--opponent-depth", type=int, default=4)
    parser.add_argument("--seats", nargs="+", choices=("x", "o"), default=["x", "o"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[12345])
    parser.add_argument(
        "--games", type=int, default=100, help="Games per opponent, seat and seed"
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    try:
        validate_settings(args.opponents, args.seats, args.seeds, args.games, POLICIES)
        policy_definition(args.policy, args.depth)
        _require_positive_integer(args.opponent_depth, "opponent_depth")
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with stop_on_interrupt() as should_stop:
        try:
            directory = evaluate(**vars(args), should_stop=should_stop)
        except Exception as error:
            logging.error("Connect Four evaluation failed: %s", error)
            return 1
    metadata = json.loads((directory / "assessment.json").read_text(encoding="utf-8"))
    for row in metadata["summary"]:
        print(
            f"vs {row['opponent']}, candidate {row['seat'].upper()}: "
            f"{row['wins']} wins, {row['draws']} draws, {row['losses']} losses | "
            f"{format_loss_statistics(row)} | "
            f"{row['completed_seed_batches']}/{row['requested_seed_batches']} complete seed batches"
        )
    print(f"Assessment {metadata['status']}: {display_project_path(directory)}")
    return 0 if metadata["status"] == "completed" else 130


if __name__ == "__main__":
    raise SystemExit(main())
