"""Uniform random legal moves shared by all games."""

import random
from collections.abc import Sequence
from typing import Protocol


class RandomGame(Protocol):
    def legal_actions(self) -> Sequence[int]: ...


def random_policy(game: RandomGame, *, rng: random.Random | None = None) -> int:
    """Choose without changing the game or reordering its legal actions.

    By default use Python's global generator, preserving existing random.seed()
    behavior. Supply a generator to isolate reproducible training/evaluation.
    Call only while the game is ongoing and has at least one legal action.
    """
    generator = random if rng is None else rng
    return generator.choice(game.legal_actions())
