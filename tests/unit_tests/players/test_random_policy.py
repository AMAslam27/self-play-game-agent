"""Shared legality checks and regression checks against original random draws."""

import random
from functools import partial

import pytest

from evaluation.tictactoe.matches import make_opponent
from games.connect4.rules import Connect4
from games.tictactoe.play import random_policy as legacy_import
from games.tictactoe.rules import TicTacToe
from players.random import random_policy


def play_batch(game_type, policy, seat, games=20):
    """Capture entire trajectories, including deterministic opponent replies."""
    results = []
    for _ in range(games):
        game = game_type()
        moves = []
        while not game.is_terminal():
            action = policy(game) if game.current_player == seat else game.legal_actions()[0]
            moves.append((game.current_player, action))
            game.step(action)
        results.append((tuple(moves), tuple(game.board), game.winner()))
    return results


@pytest.fixture
def preserve_global_random():
    state = random.getstate()
    yield
    random.setstate(state)


def test_tictactoe_reexports_the_same_policy():
    assert legacy_import is random_policy


@pytest.mark.parametrize("game_type, moves", [(TicTacToe, [0, 4]), (Connect4, [0] * 6)])
def test_chooses_from_exact_legal_actions_without_mutation(game_type, moves):
    game = game_type()
    for move in moves:
        game.step(move)
    original = game.board.copy(), game.current_player
    legal = game.legal_actions()

    class RecordingRandom(random.Random):
        def choice(self, actions):
            assert actions == legal
            return actions[-1]

    assert random_policy(game, rng=RecordingRandom()) == legal[-1]
    assert 0 not in legal  # Occupied square / full column.
    assert (game.board, game.current_player) == original


@pytest.mark.parametrize("seed", [0, 1, 42, 12345, 2**63])
@pytest.mark.parametrize("seat", [1, -1])
def test_tictactoe_global_seed_matches_original_move_for_move(preserve_global_random, seed, seat):
    reference = random.Random(seed)
    # Original implementation: one choice from legal_actions(), without sorting.
    expected = play_batch(TicTacToe, lambda game: reference.choice(game.legal_actions()), seat)
    random.seed(seed)
    actual = play_batch(TicTacToe, legacy_import, seat)
    assert actual == expected
    assert random.getstate() == reference.getstate()


@pytest.mark.parametrize("seed", [0, 42, 12345])
@pytest.mark.parametrize("seat", [1, -1])
@pytest.mark.parametrize("source", ["tictactoe", "connect4", "evaluation"])
def test_local_generators_preserve_sequences_and_do_not_touch_global_state(seed, seat, source):
    game_type = Connect4 if source == "connect4" else TicTacToe
    reference, actual_rng = random.Random(seed), random.Random(seed)
    policy = (make_opponent("random", actual_rng) if source == "evaluation"
              else partial(random_policy, rng=actual_rng))
    before = random.getstate()
    expected = play_batch(game_type, lambda game: reference.choice(game.legal_actions()), seat)
    assert play_batch(game_type, policy, seat) == expected
    assert actual_rng.getstate() == reference.getstate()
    assert random.getstate() == before
