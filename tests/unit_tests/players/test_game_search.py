import pytest

from games.connect4.rules import Connect4
from games.tictactoe.rules import TicTacToe
from players.game_search import GameSearchAdapter


@pytest.mark.parametrize("game_type, action, index", [(TicTacToe, 3, 3), (Connect4, 3, 38)])
def test_successor_reuses_rules_without_changing_parent(game_type, action, index):
    game = game_type()
    adapter = GameSearchAdapter()
    child = adapter.successor(game, action)
    assert child.board[index] == 1
    assert child.current_player == -1
    assert game.board == [0] * len(game.board)
    assert game.current_player == 1
    assert child.board is not game.board


@pytest.mark.parametrize("game_type, moves", [(TicTacToe, [0, 3, 1, 4, 2]),
                                            (Connect4, [0, 6, 1, 6, 2, 5, 3])])
def test_terminal_score_uses_winner_even_when_turn_does_not_change(game_type, moves):
    game = game_type()
    adapter = GameSearchAdapter()
    assert adapter.terminal_score(game, 1, 10) is None
    for move in moves:
        game.step(move)
    assert game.current_player == 1
    assert adapter.terminal_score(game, 1, 10) == 10
    assert adapter.terminal_score(game, -1, 10) == -10
