"""Run reproducible Tic-Tac-Toe DQN experiments and resume saved runs."""

from __future__ import annotations

import argparse
import logging
import signal
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

from evaluation.common.model_registry import DEFAULT_REGISTRY_PATH
from evaluation.tictactoe.model_registry import import_tictactoe_run
from models.tictactoe_q_network import TicTacToeQNetwork
from training import run
from training.checkpoints import load_checkpoint
from training.config import load_config, resolve_config
from training.dqn import DQNAgent as DQNAgent
from training.tictactoe.environment import Observation, TicTacToeAdapter
from training.tictactoe.evaluation import evaluate_agent
from training.tictactoe.opponents import TrainingOpponents
from training.training_plots import plot_training_metrics

logger = logging.getLogger(__name__)
DEFAULT_RUNS_DIR = Path(__file__).resolve().parent / "runs"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.example.yaml"


def run_training(
    config: Mapping[str, Any],
    *,
    resume: Path | None = None,
    should_stop: Callable[[], bool] | None = None,
    registry_path: Path | None = None,
) -> Path:
    """Train or resume a Tic-Tac-Toe agent at episode boundaries."""
    return run.run_training(
        config,
        game="tictactoe",
        resolve_settings=partial(resolve_config, default_output_root=DEFAULT_RUNS_DIR),
        network_factory=TicTacToeQNetwork,
        observation_factory=Observation,
        environment_factory=lambda _: TicTacToeAdapter(),
        evaluate_agent=evaluate_agent,
        plot_training_metrics=plot_training_metrics,
        opponents_factory=TrainingOpponents,
        resume=resume,
        should_stop=should_stop,
        registry_path=registry_path
        if registry_path is not None
        else DEFAULT_REGISTRY_PATH,
        register_run=import_tictactoe_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--config", type=Path, help="YAML settings (default: config.example.yaml)"
    )
    source.add_argument(
        "--resume", type=Path, help="Resume a checkpoint in its existing run directory"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        help="Override the total episode target, including prior episodes",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY_PATH,
        help="Model registry for completed runs",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        if args.resume is not None:
            config = resolve_config(
                load_checkpoint(args.resume)["config"],
                DEFAULT_RUNS_DIR,
                episodes=args.episodes,
                device=args.device,
            )
        else:
            config = load_config(
                args.config or DEFAULT_CONFIG_PATH,
                DEFAULT_RUNS_DIR,
                episodes=args.episodes,
                device=args.device,
            )
    except (ValueError, OSError) as error:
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
        run_training(
            config,
            resume=args.resume,
            should_stop=lambda: requested,
            registry_path=args.registry,
        )
    finally:
        signal.signal(signal.SIGINT, previous_handler)


if __name__ == "__main__":
    main()
