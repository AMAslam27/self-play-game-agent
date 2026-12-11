"""Common operations for games with a flat board and alternating turns."""

from collections.abc import Sequence
from copy import copy
from typing import Protocol


class SearchGame(Protocol):
    board: list[int]
    current_player: int

    def legal_actions(self) -> Sequence[int]: ...
    def step(self, action: int) -> tuple[list[int], float, bool]: ...
    def winner(self) -> int: ...
    def is_terminal(self) -> bool: ...


class GameSearchAdapter:
    """Reuse game rules and step only independent position copies.

    Both supported games store mutable position state in board only. Games
    with additional mutable state should override successor.
    """

    def legal_actions(self, game: SearchGame) -> Sequence[int]:
        return game.legal_actions()

    def successor(self, game: SearchGame, action: int) -> SearchGame:
        child = copy(game)
        child.board = game.board.copy()
        child.step(action)
        return child

    def terminal_score(
        self, game: SearchGame, bot: int, win_score: float
    ) -> float | None:
        winner = game.winner()
        if winner:
            return win_score if winner == bot else -win_score
        return 0.0 if game.is_terminal() else None
