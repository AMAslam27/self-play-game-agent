"""Train a Connect Four DQN against random play and resume saved runs."""

import argparse
import logging
import random
import signal
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

from evaluation.connect4.matches import batch_seed, evaluate_matches, make_policy
from models.connect4_q_network import Connect4QNetwork
from players.connect4_player import Connect4PlayerAdapter
from training import run
from training.checkpoints import load_checkpoint
from training.config import DEFAULT_CONFIG, load_config, resolve_config
from training.connect4.environment import Connect4Adapter, Observation
from training.evaluation import evaluate_agent, greedy_player
from training.training_plots import plot_training_metrics

logger = logging.getLogger(__name__)
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.example.yaml"
CONNECT4_DEFAULTS = {
    **DEFAULT_CONFIG,
    "experiment": {
        **DEFAULT_CONFIG["experiment"],
        "name": "connect4-dqn-random",
        "device": "cuda",
    },
    "network": {
        **DEFAULT_CONFIG["network"],
        "hidden_sizes": [128, 128],
        "dropout_probability": 0.0,
    },
    "evaluation": {
        **DEFAULT_CONFIG["evaluation"],
        "opponents": ["random"],
        "games_per_opponent_per_seat": 20,
        "seed": 87654,
    },
}


def _evaluation_seed(base_seed: int, _opponent_index: int, seat: str) -> int:
    return batch_seed(base_seed, "random", seat, "opponent")


def _training_environment(rng: random.Random) -> Connect4Adapter:
    return Connect4Adapter(make_policy("random", rng))


def _resolve_settings(config: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
    settings = resolve_config(
        config, DEFAULT_RUNS_DIR, defaults=CONNECT4_DEFAULTS, **overrides
    )
    if settings["environment"]["opponent"] != "random":
        raise ValueError("Connect Four training currently supports the random opponent")
    if settings["evaluation"]["opponents"] != ["random"]:
        raise ValueError(
            "Connect Four training evaluation requires opponents: [random]"
        )
    return settings


def run_training(
    config: Mapping[str, Any],
    *,
    resume: Path | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Path:
    """Train or resume a Connect Four agent at episode boundaries."""
    return run.run_training(
        config,
        game="connect4",
        resolve_settings=_resolve_settings,
        network_factory=Connect4QNetwork,
        observation_factory=Observation,
        environment_factory=_training_environment,
        evaluate_agent=partial(
            evaluate_agent,
            player=partial(greedy_player, adapter=Connect4PlayerAdapter()),
            evaluate_matches=evaluate_matches,
            make_opponent=make_policy,
            evaluation_seed=_evaluation_seed,
        ),
        plot_training_metrics=plot_training_metrics,
        resume=resume,
        should_stop=should_stop,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="YAML settings")
    source.add_argument("--resume", type=Path, help="Checkpoint to resume")
    parser.add_argument("--episodes", type=int, help="Total episode target")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "auto"),
        help="Training device (default: cuda)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        if args.resume is not None:
            checkpoint = load_checkpoint(args.resume)
            if checkpoint.get("game") != "connect4":
                raise ValueError("Checkpoint does not belong to Connect Four")
            config = _resolve_settings(
                checkpoint["config"], episodes=args.episodes, device=args.device
            )
        else:
            config = load_config(
                args.config or DEFAULT_CONFIG_PATH,
                DEFAULT_RUNS_DIR,
                defaults=CONNECT4_DEFAULTS,
                episodes=args.episodes,
                device=args.device,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    requested = False

    def request_stop(_signal: int, _frame: Any) -> None:
        nonlocal requested
        if requested:
            raise KeyboardInterrupt
        requested = True
        logger.info("Stop requested; finishing the current game and saving progress")

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        run_training(config, resume=args.resume, should_stop=lambda: requested)
    except ValueError as error:
        parser.error(str(error))
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main()
