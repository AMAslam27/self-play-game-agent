"""Evaluate Connect Four baselines or DQN checkpoints and save assessments."""

import argparse
import json
import logging
import platform
import random
from collections.abc import Callable, Sequence
from pathlib import Path

from evaluation.common.artifacts import display_project_path
from evaluation.common.database import PROJECT_ROOT
from evaluation.common.model_registry import checkpoint_hash, protocol_identity
from evaluation.common.recorder import ModelIdentity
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
    Policy,
    batch_seed,
    evaluate_matches,
    make_policy,
    policy_definition,
)
from games.connect4.play import game_from_opening
from training.utils import _require_positive_integer
from utils.timestamps import utc_now

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "results" / "connect4" / "evaluations"
EVALUATOR_VERSION = "connect4-sampled-v1"


def _read_openings(path: Path) -> list[list[int]]:
    openings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(openings, list) or not openings:
        raise ValueError("Openings must be a nonempty JSON array of move sequences")
    positions = set()
    for number, opening in enumerate(openings, start=1):
        if not isinstance(opening, list) or not opening:
            raise ValueError(f"Opening {number} must be a nonempty array of columns")
        try:
            game = game_from_opening(opening)
        except ValueError as error:
            raise ValueError(f"Invalid opening {number}: {error}") from error
        position = (tuple(game.board), game.current_player)
        if position in positions:
            raise ValueError(f"Opening {number} duplicates an earlier position")
        positions.add(position)
    return openings


def _load_checkpoint_policy(path: Path) -> tuple[Policy, str, str, str, str]:
    import torch

    from players.connect4_player import Connect4PlayerAdapter, build_connect4_model
    from players.load_checkpoints import load_model_checkpoint
    from players.saved_agent import SavedAgentPlayer

    path = path.expanduser().resolve()
    digest = checkpoint_hash(path)
    loaded = load_model_checkpoint(
        path, build_connect4_model, device="cpu", expected_game="connect4"
    )
    if checkpoint_hash(path) != digest:
        raise ValueError("Checkpoint changed while it was being loaded")
    player = SavedAgentPlayer(loaded.model, Connect4PlayerAdapter(), device="cpu")
    experiment_name = loaded.config.get("experiment", {}).get("name", loaded.run_id)
    return player, digest, loaded.run_id, experiment_name, str(torch.__version__)


def evaluate(
    policy: str | None = None,
    *,
    depth: int = 4,
    opponents: Sequence[str] = ("random",),
    opponent_depth: int = 4,
    seats: Sequence[str] = ("x", "o"),
    seeds: Sequence[int] = (12345,),
    games: int | None = None,
    checkpoint: Path | None = None,
    openings: Path | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Games are requested per opponent, candidate seat and base seed.

    Fixed openings each play once per opponent and seat with deterministic policies.
    """
    if policy is not None and checkpoint is not None:
        raise ValueError("Choose either a baseline policy or a checkpoint")
    policy_name = policy if policy is not None else "alpha_beta"
    opponents, seats, seeds = tuple(opponents), tuple(seats), tuple(seeds)
    if games is None:
        games = 1 if openings is not None else 100
    validate_settings(opponents, seats, seeds, games, POLICIES)
    _require_positive_integer(opponent_depth, "opponent_depth")
    opening_moves = None
    if openings is not None:
        if len(seeds) != 1 or games != 1:
            raise ValueError("Fixed openings require one seed and one game per opening")
        if policy_name == "random" or "random" in opponents:
            raise ValueError("Fixed openings require deterministic policies")
        opening_moves = _read_openings(openings)
    model = saved_policy = None
    runtime = {"python": platform.python_version()}
    if checkpoint is None:
        candidate = policy_definition(policy_name, depth)
        agent_label = policy_name
    else:
        saved_policy, digest, run_id, experiment_name, torch_version = (
            _load_checkpoint_policy(checkpoint)
        )
        candidate = {
            "name": "dqn",
            "checkpoint_sha256": digest,
            "selection": "greedy-legal-lowest-column-tie-v1",
            "device": "cpu",
        }
        runtime["torch"] = torch_version
        agent_label = f"dqn:{digest}"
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
    if opening_moves is not None:
        protocol["initial_position"] = "fixed-openings-v1"
        protocol["openings"] = opening_moves
        del protocol["games_per_opponent_per_seat_per_seed"]
        protocol["games_per_opponent_per_seat_per_opening"] = games
    identity, _ = protocol_identity(protocol)
    if checkpoint is not None:
        model = ModelIdentity(
            experiment_run_id=run_id,
            experiment_name=experiment_name,
            checkpoint_path=display_project_path(checkpoint.expanduser().resolve()),
            checkpoint_hash=digest,
            selection="explicit",
            protocol_id=identity,
        )
    indices: Sequence[int | None] = (
        range(1, len(opening_moves) + 1) if opening_moves is not None else (None,)
    )
    batches_per_matchup = len(seeds) * len(indices)
    directory = create_assessment_directory(output_root)
    metadata = {
        "schema_version": 1,
        "assessment_id": directory.name,
        "status": "running",
        "started_at": utc_now(),
        "finished_at": None,
        "protocol_id": identity,
        "protocol": protocol,
        "runtime": runtime,
        "requested_batches": len(opponents) * len(seats) * batches_per_matchup,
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
    if model is not None:
        metadata["checkpoint"] = {
            "path": model.checkpoint_path,
            "run_id": model.experiment_run_id,
        }
    combinations = (
        {
            "base_seed": base_seed,
            "seed": batch_seed(base_seed, opponent, seat, "opponent"),
            "candidate_seed": batch_seed(base_seed, opponent, seat, "candidate"),
            "opponent": opponent,
            "seat": seat,
            **({"opening_index": index} if index is not None else {}),
        }
        for base_seed in seeds
        for opponent in opponents
        for seat in seats
        for index in indices
    )

    def statistics(opponent, games, losses, *, complete_batch=True):
        return loss_statistics(
            games,
            losses,
            deterministic=policy_name != "random" and opponent != "random",
            deterministic_reason="deterministic_matchup",
            complete_batch=complete_batch,
        )

    def evaluate_batch(batch, recorder):
        opening = (
            opening_moves[batch["opening_index"] - 1]
            if opening_moves is not None
            else ()
        )
        return evaluate_matches(
            saved_policy
            if saved_policy is not None
            else make_policy(
                policy_name, random.Random(batch["candidate_seed"]), depth
            ),
            make_policy(
                batch["opponent"], random.Random(batch["seed"]), opponent_depth
            ),
            seat=batch["seat"],
            games=games,
            recorder=recorder,
            agent_label=agent_label,
            opponent_label=batch["opponent"],
            seed=batch["seed"],
            model=model,
            opening=opening,
            should_stop=stop,
        )

    fields = [*CSV_FIELDS, "candidate_seed"]
    if opening_moves is not None:
        fields.append("opening_index")
    return run_assessment(
        directory,
        metadata,
        combinations,
        evaluate_batch,
        statistics,
        lambda rows: summarise(
            rows,
            opponents,
            seats,
            batches_per_matchup,
            statistics,
            batch_type="opening" if opening_moves is not None else "seed",
        ),
        fields=fields,
        should_stop=stop,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument(
        "--policy", choices=POLICIES, help="Baseline (default: alpha_beta)"
    )
    candidate.add_argument(
        "--checkpoint", type=Path, help="Connect Four DQN checkpoint"
    )
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--opponents", nargs="+", choices=POLICIES, default=["random"])
    parser.add_argument("--opponent-depth", type=int, default=4)
    parser.add_argument("--seats", nargs="+", choices=("x", "o"), default=["x", "o"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[12345])
    parser.add_argument(
        "--games", type=int, help="Games per opponent, seat and seed (default: 100)"
    )
    parser.add_argument(
        "--openings", type=Path, help="JSON file of zero-based opening moves"
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)
    try:
        games = args.games if args.games is not None else (1 if args.openings else 100)
        validate_settings(args.opponents, args.seats, args.seeds, games, POLICIES)
        policy_definition(args.policy or "alpha_beta", args.depth)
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
    batch_type = "opening" if args.openings is not None else "seed"
    for row in metadata["summary"]:
        completed = row[f"completed_{batch_type}_batches"]
        requested = row[f"requested_{batch_type}_batches"]
        print(
            f"vs {row['opponent']}, candidate {row['seat'].upper()}: "
            f"{row['wins']} wins, {row['draws']} draws, {row['losses']} losses | "
            f"{format_loss_statistics(row)} | "
            f"{completed}/{requested} complete {batch_type} batches"
        )
    print(f"Assessment {metadata['status']}: {display_project_path(directory)}")
    return 0 if metadata["status"] == "completed" else 130


if __name__ == "__main__":
    raise SystemExit(main())
