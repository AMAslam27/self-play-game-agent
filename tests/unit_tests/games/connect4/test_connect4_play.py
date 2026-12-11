import pytest

from games.connect4.play import human_policy, main, parse_args, play_game, show_board
from games.connect4.rules import EMPTY, PLAYER_O, PLAYER_X, Connect4


def test_show_board(capsys):
    game = Connect4()
    game.step(0)
    game.step(6)
    show_board(game)
    assert capsys.readouterr().out == (
        "\n"
        + " . | . | . | . | . | . | .\n" * 5
        + " X | . | . | . | . | . | O\n 1   2   3   4   5   6   7\n\n"
    )


@pytest.mark.parametrize("column", range(1, 8))
def test_human_policy_converts_columns(monkeypatch, column):
    game = Connect4()
    monkeypatch.setattr("builtins.input", lambda prompt: f" {column} ")
    assert human_policy(game) == column - 1
    assert game.board == [EMPTY] * 42


@pytest.mark.parametrize("text", ["q", "Q", " quit ", "QUIT"])
def test_human_policy_quits(monkeypatch, text):
    monkeypatch.setattr("builtins.input", lambda prompt: text)
    assert human_policy(Connect4()) is None


@pytest.mark.parametrize("text", ["", "abc", "0", "8", "-1", "1.5", "²"])
def test_human_policy_retries_invalid_input(monkeypatch, capsys, text):
    answers = iter([text, "4"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert human_policy(Connect4()) == 3
    assert "Please enter a number from 1 to 7." in capsys.readouterr().out


def test_human_policy_retries_full_column_without_changing_turn(monkeypatch, capsys):
    game = Connect4()
    for _ in range(6):
        game.step(0)
    board = list(game.board)
    answers = iter(["1", "2"])
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    assert human_policy(game) == 1
    assert game.board == board
    assert game.current_player == PLAYER_X
    assert all("Player X" in prompt for prompt in prompts)
    assert "That column is full." in capsys.readouterr().out


@pytest.mark.parametrize(
    "moves, result, message",
    [
        ([0, 6, 1, 6, 2, 5, 3], PLAYER_X, "Player X wins!"),
        ([6, 0, 6, 1, 5, 2, 5, 3], PLAYER_O, "Player O wins!"),
        (
            [0, 2, 2, 0] * 3 + [1, 3, 3, 1] * 3 + [4, 6, 6, 4] * 3 + [5] * 6,
            EMPTY,
            "It's a draw!",
        ),
    ],
)
def test_two_humans_complete_game(monkeypatch, capsys, moves, result, message):
    answers = iter(str(action + 1) for action in moves)
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    assert play_game(human_policy, human_policy) == result
    output = capsys.readouterr().out
    assert message in output
    assert output.count(" 1   2   3   4   5   6   7") == len(moves) + 1
    assert len(prompts) == len(moves)
    for index, prompt in enumerate(prompts):
        assert f"Player {'X' if index % 2 == 0 else 'O'}" in prompt


@pytest.mark.parametrize("answers", [["q"], ["1", "q"]])
def test_either_human_can_quit(monkeypatch, capsys, answers):
    inputs = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    assert play_game(human_policy, human_policy) is None
    assert "Game abandoned." in capsys.readouterr().out


def test_quiet_game_prints_nothing(capsys):
    moves = iter([0, 6, 1, 6, 2, 5, 3])
    assert (
        play_game(lambda game: next(moves), lambda game: next(moves), verbose=False)
        == PLAYER_X
    )
    assert capsys.readouterr().out == ""


def test_main_replays_with_fresh_board(monkeypatch, capsys):
    moves = ["1", "7", "2", "7", "3", "6", "4"]
    answers = iter(moves + [" YES "] + moves + ["n"])
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", answer)
    main([])
    output = capsys.readouterr().out
    assert output.count("Player X wins!") == 2
    assert prompts.count("Play again? (y/n): ") == 2
    assert "Player X" in prompts[0]
    assert "Player X" in prompts[8]


def test_main_does_not_offer_replay_after_quitting(monkeypatch, capsys):
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return "q"

    monkeypatch.setattr("builtins.input", answer)
    main([])
    assert len(prompts) == 1
    assert "Game abandoned." in capsys.readouterr().out


@pytest.mark.parametrize("error", [EOFError, KeyboardInterrupt])
def test_main_handles_closed_or_interrupted_input(monkeypatch, capsys, error):
    def interrupt(prompt):
        raise error

    monkeypatch.setattr("builtins.input", interrupt)
    main([])
    assert "Session ended." in capsys.readouterr().out


def test_search_cli_options():
    args = parse_args(["--x", "minimax", "--o", "alpha_beta", "--depth", "2"])
    assert (args.x, args.o, args.depth) == ("minimax", "alpha_beta", 2)


@pytest.mark.parametrize("seat", ["x", "o"])
def test_cli_accepts_random_opponent(seat):
    args = parse_args([f"--{seat}", "random"])
    assert getattr(args, seat) == "random"


@pytest.mark.parametrize("seat", ["x", "o"])
def test_main_uses_shared_random_policy_in_either_seat(monkeypatch, seat):
    from games.connect4 import play
    from players.random import random_policy

    called = []

    def fake_match(policy_x, policy_o):
        assert policy_x is (random_policy if seat == "x" else human_policy)
        assert policy_o is (random_policy if seat == "o" else human_policy)
        called.append(True)
        return None

    monkeypatch.setattr(play, "play_game", fake_match)
    main([f"--{seat}", "random"])
    assert called == [True]


def test_random_only_match_finishes_without_replay_prompt(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Unexpected prompt"))
    main(["--x", "random", "--o", "random"])
    output = capsys.readouterr().out
    assert "wins!" in output or "It's a draw!" in output


@pytest.mark.parametrize("depth", ["0", "-1", "abc"])
def test_cli_rejects_invalid_depth(depth):
    with pytest.raises(SystemExit):
        parse_args(["--depth", depth])


def test_computer_match_selects_policies_and_does_not_prompt_for_replay(monkeypatch):
    from games.connect4 import play

    called = []

    def fake_match(policy_x, policy_o):
        game = Connect4()
        assert policy_x(game) == policy_o(game) == 3
        assert game.board == [0] * 42
        called.append(True)
        return 0

    monkeypatch.setattr(play, "play_game", fake_match)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("Unexpected replay prompt"))
    main(["--x", "minimax", "--o", "alpha_beta", "--depth", "1"])
    assert called == [True]
