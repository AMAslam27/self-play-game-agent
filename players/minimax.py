"""Configurable minimax policies backed by one optionally pruned search."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from math import inf, isfinite
from typing import Literal

from players.game_search import GameSearchAdapter, SearchGame

Evaluator = Callable[[SearchGame, int], float]
MoveOrder = Callable[[Sequence[int]], Sequence[int]]


@dataclass(frozen=True)
class SearchConfig:
    """Depth counts individual moves, including the move being selected.

    None searches to completion. Cutoff evaluations must be finite and strictly
    between -win_score and win_score. Ordering affects traversal only;
    tie_break selects equal-valued moves (first means first in traversal order).
    """

    max_depth: int | None = None
    evaluator: Evaluator | None = None
    move_order: MoveOrder = sorted
    tie_break: Literal["lowest", "highest", "first"] = "lowest"
    win_score: float = 1.0

    def __post_init__(self):
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")
        if self.max_depth is not None and self.evaluator is None:
            raise ValueError("Depth-limited search requires an evaluator")
        if not isfinite(self.win_score) or self.win_score <= 0:
            raise ValueError("win_score must be finite and positive")
        if self.tie_break not in ("lowest", "highest", "first"):
            raise ValueError("tie_break must be lowest, highest, or first")


DEFAULT_ADAPTER = GameSearchAdapter()


def _config_for(game: SearchGame, config: SearchConfig | None) -> SearchConfig:
    if config is not None:
        return config
    # Lazy imports keep game-specific settings out of the recursive engine.
    from games.connect4.rules import Connect4
    from games.connect4.search import DEFAULT_SEARCH as CONNECT4_SEARCH
    from games.tictactoe.search import DEFAULT_SEARCH as TICTACTOE_SEARCH

    return CONNECT4_SEARCH if isinstance(game, Connect4) else TICTACTOE_SEARCH


def _actions(game: SearchGame, config: SearchConfig, adapter: GameSearchAdapter):
    legal = list(adapter.legal_actions(game))
    ordered = list(config.move_order(legal.copy()))
    if sorted(ordered) != sorted(legal):
        raise ValueError("move_order must return every legal action exactly once")
    return ordered


def _search(game, bot, depth, alpha, beta, config, pruning, adapter):
    terminal = adapter.terminal_score(game, bot, config.win_score)
    if terminal is not None:
        return terminal
    if depth == 0:
        score = config.evaluator(game, bot)
        if not isfinite(score) or abs(score) >= config.win_score:
            raise ValueError(
                "Evaluator must return a finite score inside terminal bounds"
            )
        return score

    maximizing = game.current_player == bot
    value = -inf if maximizing else inf
    for action in _actions(game, config, adapter):
        score = _search(
            adapter.successor(game, action),
            bot,
            None if depth is None else depth - 1,
            alpha,
            beta,
            config,
            pruning,
            adapter,
        )
        value = max(value, score) if maximizing else min(value, score)
        if pruning:
            if maximizing:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                break
    return value


def score_game(
    game: SearchGame,
    bot: int,
    config: SearchConfig | None = None,
    *,
    alpha_beta: bool = False,
    adapter: GameSearchAdapter = DEFAULT_ADAPTER,
) -> float:
    """Score a position from bot's perspective using either search mode."""
    settings = _config_for(game, config)
    return _search(
        game, bot, settings.max_depth, -inf, inf, settings, alpha_beta, adapter
    )


def _choose_action(game, config, pruning, adapter):
    settings = _config_for(game, config)
    if (
        adapter.terminal_score(game, game.current_player, settings.win_score)
        is not None
    ):
        raise ValueError("Cannot choose a move after the game ends")
    best_action, best_score = None, -inf
    for action in _actions(game, settings, adapter):
        # Each root candidate gets an exact value, not a cutoff bound. This
        # preserves tie-breaking even with a different traversal order.
        score = _search(
            adapter.successor(game, action),
            game.current_player,
            None if settings.max_depth is None else settings.max_depth - 1,
            -inf,
            inf,
            settings,
            pruning,
            adapter,
        )
        preferred = best_action is not None and (
            (settings.tie_break == "lowest" and action < best_action)
            or (settings.tie_break == "highest" and action > best_action)
        )
        if score > best_score or (score == best_score and preferred):
            best_action, best_score = action, score
    return best_action


def minimax_policy(
    game: SearchGame,
    config: SearchConfig | None = None,
    *,
    adapter: GameSearchAdapter = DEFAULT_ADAPTER,
) -> int:
    """Plain minimax; defaults preserve the original Tic Tac Toe policy."""
    return _choose_action(game, config, False, adapter)


def alpha_beta_minimax_policy(
    game: SearchGame,
    config: SearchConfig | None = None,
    *,
    adapter: GameSearchAdapter = DEFAULT_ADAPTER,
) -> int:
    """The same minimax search with alpha-beta cutoffs enabled."""
    return _choose_action(game, config, True, adapter)


def make_minimax_policy(
    config: SearchConfig | None = None,
    *,
    alpha_beta: bool = False,
    adapter: GameSearchAdapter = DEFAULT_ADAPTER,
) -> Callable[[SearchGame], int]:
    """Bind settings to the existing policy(game) interface."""
    policy = alpha_beta_minimax_policy if alpha_beta else minimax_policy
    return partial(policy, config=config, adapter=adapter)


def score_position(board, turn, bot):
    """Compatibility entry point for the original exact Tic Tac Toe scorer."""
    from games.tictactoe.rules import TicTacToe

    game = TicTacToe()
    game.board = list(board)
    game.current_player = turn
    return score_game(game, bot)
