"""Exact compatibility with the original Tic Tac Toe minimax."""

from functools import lru_cache

from games.tictactoe.rules import TicTacToe, winner
from games.tictactoe.search import evaluate_position
from players.minimax import alpha_beta_minimax_policy, minimax_policy, score_position


@lru_cache(None)
def legacy_score(board, turn, bot):
    """Frozen original algorithm, memoized only to speed up this test oracle."""
    result = winner(board)
    if result != 0:
        return 1 if result == bot else -1
    legal = [i for i, cell in enumerate(board) if cell == 0]
    if not legal:
        return 0
    scores = []
    for action in legal:
        next_board = list(board)
        next_board[action] = turn
        scores.append(legacy_score(tuple(next_board), -turn, bot))
    return max(scores) if turn == bot else min(scores)


def reachable_positions():
    pending = [(tuple([0] * 9), 1)]
    visited = set()
    while pending:
        board, turn = pending.pop()
        if (board, turn) in visited:
            continue
        visited.add((board, turn))
        yield board, turn
        if winner(board):
            continue
        for action, cell in enumerate(board):
            if cell == 0:
                child = list(board)
                child[action] = turn
                pending.append((tuple(child), -turn))


def test_every_reachable_position_preserves_legacy_scores_and_moves():
    count = 0
    for board, turn in reachable_positions():
        count += 1
        game = TicTacToe()
        game.board, game.current_player = list(board), turn
        expected_score = legacy_score(board, turn, turn)
        assert score_position(list(board), turn, turn) == expected_score, board
        assert score_position(list(board), turn, -turn) == -expected_score, board
        if game.is_terminal():
            continue
        # The original policy traversed ascending indices and replaced only
        # on strictly greater scores: max therefore retains the first tie.
        def action_score(action):
            child = list(board)
            child[action] = turn
            return legacy_score(tuple(child), -turn, turn)

        expected_action = max(game.legal_actions(), key=action_score)
        assert minimax_policy(game) == expected_action, board
        assert alpha_beta_minimax_policy(game) == expected_action, board
        assert game.board == list(board)
        assert game.current_player == turn
    assert count == 5478


def test_heuristic_is_symmetric_and_prefers_open_two_to_one():
    game = TicTacToe()
    game.board[0] = 1
    one = evaluate_position(game, 1)
    game.board[1] = 1
    two = evaluate_position(game, 1)
    assert 0 < one < two < 1
    assert evaluate_position(game, -1) == -two
