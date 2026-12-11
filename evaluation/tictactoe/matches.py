"""Tic Tac Toe opponent construction and bindings to shared batch execution."""

import random
from collections.abc import Callable
from functools import lru_cache, partial

from evaluation.common.database import PROJECT_ROOT
from evaluation.common.matches import MatchResult as MatchResult
from evaluation.common.matches import evaluate_matches as _evaluate_matches
from evaluation.common.matches import evaluation_seed as evaluation_seed
from games.tictactoe.play import play_game
from games.tictactoe.rules import TicTacToe
from players.minimax import minimax_policy
from players.random import random_policy

Policy = Callable[[TicTacToe], int | None]
DEFAULT_DB_PATH = PROJECT_ROOT / "results" / "games.sqlite3"


@lru_cache(maxsize=6000)
def _minimax_action(board: tuple[int, ...], current_player: int) -> int:
    game = TicTacToe()
    game.board = list(board)
    game.current_player = current_player
    return minimax_policy(game)


def make_opponent(name: str, rng: random.Random) -> Policy:
    if name == "random":
        return partial(random_policy, rng=rng)
    if name == "minimax":
        return lambda game: _minimax_action(tuple(game.board), game.current_player)
    raise ValueError(f"Unsupported opponent: {name}")


def evaluate_matches(policy: Policy, opponent: Policy, **kwargs) -> MatchResult:
    """Preserve the Tic Tac Toe interface and bind its existing game loop."""
    return _evaluate_matches(policy, opponent, play_game=play_game, **kwargs)
