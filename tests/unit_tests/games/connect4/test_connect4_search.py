"""Connect Four behavior through either shared search policy."""

from dataclasses import replace

import pytest

from games.connect4.rules import Connect4
from games.connect4.search import DEFAULT_SEARCH, WINDOWS, centre_first, evaluate_position
from players.minimax import alpha_beta_minimax_policy, minimax_policy, score_game


@pytest.mark.parametrize("policy", [minimax_policy, alpha_beta_minimax_policy])
@pytest.mark.parametrize("bot", [1, -1])
@pytest.mark.parametrize("moves, expected", [([0, 6, 1, 6, 2, 5], 3),
                                           ([6, 0, 6, 1, 5, 2], 3)])
def test_wins_and_blocks_without_mutating_game(policy, bot, moves, expected):
    game = Connect4()
    for move in moves:
        game.step(move)
    game.board = [cell * bot for cell in game.board]
    game.current_player *= bot
    original = game.board.copy(), game.current_player
    assert policy(game, replace(DEFAULT_SEARCH, max_depth=2)) == expected
    assert (game.board, game.current_player) == original


@pytest.mark.parametrize("policy", [minimax_policy, alpha_beta_minimax_policy])
def test_skips_full_columns_and_rejects_terminal_positions(policy):
    game = Connect4()
    for _ in range(6):
        game.step(3)
    assert policy(game, replace(DEFAULT_SEARCH, max_depth=1)) in game.legal_actions()
    game = Connect4()
    for move in [0, 6, 1, 6, 2, 5, 3]:
        game.step(move)
    with pytest.raises(ValueError, match="game ends"):
        policy(game)


@pytest.mark.parametrize("policy", [minimax_policy, alpha_beta_minimax_policy])
def test_unlimited_search_can_finish_near_full_board(policy):
    game = Connect4()
    moves = [0, 2, 2, 0] * 3 + [1, 3, 3, 1] * 3 + [4, 6, 6, 4] * 3 + [5] * 6
    for move in moves[:-1]:
        game.step(move)
    config = replace(DEFAULT_SEARCH, max_depth=None)
    assert policy(game, config) == 5
    game.step(5)
    assert score_game(game, 1, config) == 0
    with pytest.raises(ValueError, match="game ends"):
        policy(game, config)


def test_centre_order_and_heuristic():
    assert len(WINDOWS) == 69
    assert centre_first(range(7)) == [3, 2, 4, 1, 5, 0, 6]
    game = Connect4()
    assert evaluate_position(game, 1) == 0
    game.step(3)
    centre = evaluate_position(game, 1)
    assert 0 < centre < 1
    assert evaluate_position(game, -1) == -centre
    game = Connect4()
    game.step(0)
    assert evaluate_position(game, 1) < centre


def test_playable_threat_is_worth_more_than_unsupported_threat():
    game = Connect4()
    game.board[28:31] = [1, 1, 1]
    unsupported = evaluate_position(game, 1)
    game.board[38] = -1  # Support the empty square completing the horizontal line.
    assert evaluate_position(game, 1) > unsupported
