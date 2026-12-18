"""Agent decisions against a fixed opponent in Connect Four."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from games.connect4.rules import COLUMNS, PLAYER_O, PLAYER_X, Connect4

Policy = Callable[[Connect4], int | None]


def encode_board(board: Sequence[int], player: int) -> tuple[int, ...]:
    """Keep row-major order and encode pieces relative to the learner."""
    return tuple(piece * player for piece in board)


@dataclass(frozen=True)
class Observation:
    board: tuple[int, ...]
    action_mask: tuple[bool, ...]


class Connect4Adapter:
    """Include the opponent reply in each learner transition."""

    def __init__(self, opponent: Policy) -> None:
        self.opponent = opponent
        self._game = Connect4()
        self._player = PLAYER_X
        self._done = True

    def reset(self, player: int = PLAYER_X) -> Observation:
        if player not in (PLAYER_X, PLAYER_O):
            raise ValueError("Learner must play X or O")
        self._done = True
        self._game.reset()
        self._player = player
        if player == PLAYER_O:
            self._opponent_move()
        self._done = False
        return self._observation()

    def step(self, action: int) -> tuple[Observation, float, bool]:
        if self._done:
            raise RuntimeError("Call reset before stepping a new episode")
        _, _, done = self._game.step(action)
        self._done = True
        if not done:
            done = self._opponent_move()
        self._done = done
        reward = float(self._game.winner() * self._player) if done else 0.0
        return self._observation(), reward, done

    def _opponent_move(self) -> bool:
        action = self.opponent(self._game)
        if action is None:
            raise ValueError("Training opponent must return a legal move")
        _, _, done = self._game.step(action)
        return done

    def _observation(self) -> Observation:
        legal = set() if self._done else set(self._game.legal_actions())
        return Observation(
            encode_board(self._game.board, self._player),
            tuple(column in legal for column in range(COLUMNS)),
        )
