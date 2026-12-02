import pytest

from games.connect4.rules import (
    COLUMNS,
    EMPTY,
    PLAYER_O,
    PLAYER_X,
    ROWS,
    Connect4,
    winner,
)


def test_initial_state():
    game = Connect4()
    assert game.board == [EMPTY] * 42
    assert game.current_player == PLAYER_X
    assert game.legal_actions() == list(range(7))
    assert game.winner() == EMPTY
    assert game.is_terminal() is False


def test_reset_clears_game_and_returns_copy():
    game = Connect4()
    game.step(3)
    board = game.reset()
    assert board == [EMPTY] * 42
    assert game.current_player == PLAYER_X
    board[0] = PLAYER_O
    assert game.board == [EMPTY] * 42


def test_gravity_and_alternating_turns():
    game = Connect4()
    board, reward, done = game.step(3)
    assert board[38] == PLAYER_X
    assert sum(cell != EMPTY for cell in board) == 1
    assert (reward, done) == (0.0, False)
    assert game.current_player == PLAYER_O
    board, reward, done = game.step(3)
    assert board[31] == PLAYER_O
    assert board[38] == PLAYER_X
    assert (reward, done) == (0.0, False)
    assert game.current_player == PLAYER_X
    assert game.is_terminal() is False
    board[0] = PLAYER_X
    assert game.board[0] == EMPTY


def test_full_column_is_excluded_and_rejected_without_mutation():
    game = Connect4()
    for _ in range(ROWS):
        game.step(0)
    assert game.legal_actions() == list(range(1, 7))
    board, player = list(game.board), game.current_player
    with pytest.raises(ValueError, match="Illegal action"):
        game.step(0)
    assert (game.board, game.current_player) == (board, player)


@pytest.mark.parametrize("action", [-1, 7, 42, 1.0, "1", None, True, False, []])
def test_invalid_action_leaves_state_unchanged(action):
    game = Connect4()
    with pytest.raises(ValueError, match="Illegal action"):
        game.step(action)
    assert game.board == [EMPTY] * 42
    assert game.current_player == PLAYER_X


@pytest.mark.parametrize("player", [PLAYER_X, PLAYER_O])
@pytest.mark.parametrize("dr,dc", [(0, 1), (1, 0), (1, 1), (1, -1)])
def test_winner_detects_every_four_cell_window(player, dr, dc):
    for row in range(ROWS):
        for column in range(COLUMNS):
            if not (0 <= row + 3 * dr < ROWS and 0 <= column + 3 * dc < COLUMNS):
                continue
            board = [EMPTY] * 42
            for offset in range(4):
                board[(row + offset * dr) * COLUMNS + column + offset * dc] = player
            assert winner(board) == player


@pytest.mark.parametrize(
    "indices", [(35, 36, 37), (35, 36, 38, 39), (5, 6, 7, 8), (0, 6, 12, 18)]
)
def test_incomplete_gapped_and_wrapped_lines_do_not_win(indices):
    board = [EMPTY] * 42
    for index in indices:
        board[index] = PLAYER_X
    assert winner(board) == EMPTY


def test_line_longer_than_four_wins():
    board = [EMPTY] * 35 + [PLAYER_O] * 5 + [EMPTY] * 2
    assert winner(board) == PLAYER_O


@pytest.mark.parametrize(
    "moves, expected_winner",
    [
        ([0, 6, 1, 6, 2, 5, 3], PLAYER_X),
        ([6, 0, 6, 1, 5, 2, 5, 3], PLAYER_O),
        ([0, 1, 0, 1, 0, 1, 0], PLAYER_X),
        ([0, 1, 1, 2, 4, 2, 2, 3, 4, 3, 5, 3, 3], PLAYER_X),
        ([6, 5, 5, 4, 2, 4, 4, 3, 2, 3, 1, 3, 3], PLAYER_X),
    ],
)
def test_winning_games_and_rejection_of_further_moves(moves, expected_winner):
    game = Connect4()
    for action in moves[:-1]:
        _, reward, done = game.step(action)
        assert (reward, done) == (0.0, False)
    board, reward, done = game.step(moves[-1])
    assert (reward, done) == (1.0, True)
    assert game.winner() == expected_winner
    assert game.current_player == expected_winner
    assert game.is_terminal() is True
    assert game.legal_actions() == []
    with pytest.raises(ValueError, match="Illegal action"):
        game.step(4)
    assert game.board == board
    assert game.current_player == expected_winner
    assert game.reset() == [EMPTY] * 42
    assert game.legal_actions() == list(range(7))


def test_full_board_draw():
    game = Connect4()
    # Alternating pairs of columns produce no horizontal or diagonal fours.
    moves = [0, 2, 2, 0] * 3 + [1, 3, 3, 1] * 3 + [4, 6, 6, 4] * 3 + [5] * 6
    for action in moves[:-1]:
        _, reward, done = game.step(action)
        assert (reward, done) == (0.0, False)
    board, reward, done = game.step(moves[-1])
    assert EMPTY not in board
    assert (reward, done) == (0.0, True)
    assert game.winner() == EMPTY
    assert game.current_player == PLAYER_O
    assert game.is_terminal() is True
    assert game.legal_actions() == []
    with pytest.raises(ValueError, match="Illegal action"):
        game.step(0)
    assert game.board == board


def test_render(capsys):
    game = Connect4()
    game.step(0)
    game.step(6)
    game.render()
    assert capsys.readouterr().out == (
        ". . . . . . .\n" * 5 + "X . . . . . O\n0 1 2 3 4 5 6\n\n"
    )
