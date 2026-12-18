"""Connect Four policy configuration and bindings to common match execution."""

import random
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial

from evaluation.common.matches import MatchResult
from evaluation.common.matches import evaluate_matches as _evaluate_matches
from evaluation.common.model_registry import protocol_identity
from games.connect4.play import play_game
from games.connect4.rules import Connect4
from games.connect4.search import DEFAULT_SEARCH, HEURISTIC_VERSION
from players.minimax import make_minimax_policy
from players.random import random_policy
from training.utils import _require_positive_integer

POLICIES = ("random", "minimax", "alpha_beta")
Policy = Callable[[Connect4], int | None]
SEED_RULE = "sha256-canonical-json-connect4-batch-v1-first-15-hex"


def policy_definition(name: str, depth: int) -> dict:
    if name not in POLICIES:
        raise ValueError(f"Unsupported Connect Four policy: {name}")
    _require_positive_integer(depth, "depth")
    if name == "random":
        return {"name": name, "selection": "uniform-legal-action-v1"}
    return {
        "name": name,
        "max_depth": depth,
        "evaluator": HEURISTIC_VERSION,
        "move_order": "centre-first-v1",
        "tie_break": DEFAULT_SEARCH.tie_break,
        "win_score": DEFAULT_SEARCH.win_score,
    }


def make_policy(name: str, rng: random.Random, depth: int = 4) -> Policy:
    policy_definition(name, depth)
    if name == "random":
        return partial(random_policy, rng=rng)
    return make_minimax_policy(
        replace(DEFAULT_SEARCH, max_depth=depth), alpha_beta=name == "alpha_beta"
    )


def batch_seed(base_seed: int, opponent: str, seat: str, role: str) -> int:
    """Independent local streams, unaffected by traversal or candidate policy.

    Using the same opponent stream across candidate algorithms allows direct
    comparisons. Role identifies candidate/opponent; seat is the candidate seat.
    The 60-bit result fits SQLite's signed integer field.
    """
    identity, _ = protocol_identity(
        {
            "game": "connect4",
            "seed_rule": SEED_RULE,
            "base_seed": base_seed,
            "opponent": opponent,
            "seat": seat,
            "role": role,
        }
    )
    return int(identity[:15], 16)


def evaluate_matches(
    policy: Policy, opponent: Policy, *, opening: Sequence[int] = (), **kwargs
) -> MatchResult:
    return _evaluate_matches(
        policy, opponent, play_game=partial(play_game, opening=opening), **kwargs
    )
