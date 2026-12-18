"""Configurable terminal play: python -m games.connect4.play."""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace

from players.minimax import make_minimax_policy
from players.random import random_policy

from .rules import COLUMNS, EMPTY, PLAYER_O, PLAYER_X, ROWS, Connect4
from .search import DEFAULT_SEARCH

NAMES = {PLAYER_X: "X", PLAYER_O: "O"}


def show_board(game: Connect4) -> None:
    """Show the board from top to bottom with human-facing columns 1-7."""
    symbols = {EMPTY: ".", **NAMES}
    print()
    for row in range(ROWS):
        cells = game.board[row * COLUMNS : (row + 1) * COLUMNS]
        print(" " + " | ".join(symbols[cell] for cell in cells))
    print(" " + "   ".join(str(column) for column in range(1, COLUMNS + 1)))
    print()


def human_policy(game: Connect4) -> int | None:
    """Prompt for a legal column, returning its zero-based index or None to quit."""
    legal = game.legal_actions()
    while True:
        text = (
            input(
                f"Player {NAMES[game.current_player]}, choose a column (1-7, or 'q' to quit): "
            )
            .strip()
            .lower()
        )
        if text in ("q", "quit"):
            return None
        if text not in tuple(str(column) for column in range(1, COLUMNS + 1)):
            print("Please enter a number from 1 to 7.")
            continue
        action = int(text) - 1
        if action not in legal:
            print("That column is full. Try again.")
            continue
        return action


def game_from_opening(opening: Sequence[int]) -> Connect4:
    """Replay a legal move sequence and return the resulting nonterminal game."""
    game = Connect4()
    for action in opening:
        if game.step(action)[2]:
            raise ValueError("An opening must end before the game is over")
    return game


def play_game(
    policy_x: Callable[[Connect4], int | None],
    policy_o: Callable[[Connect4], int | None],
    verbose: bool = True,
    *,
    opening: Sequence[int] = (),
) -> int | None:
    """Play from a fresh opening; return the winner, EMPTY for a draw, or None on quit."""
    game = game_from_opening(opening)
    policies = {PLAYER_X: policy_x, PLAYER_O: policy_o}
    while True:
        if verbose:
            show_board(game)
        action = policies[game.current_player](game)
        if action is None:
            if verbose:
                print("Game abandoned.")
            return None
        _, _, done = game.step(action)
        if done:
            result = game.winner()
            if verbose:
                show_board(game)
                if result == EMPTY:
                    print("It's a draw!")
                else:
                    print(f"Player {NAMES[result]} wins!")
            return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Play Connect Four.")
    for seat in ("x", "o"):
        parser.add_argument(
            f"--{seat}",
            choices=("human", "random", "minimax", "alpha_beta"),
            default="human",
        )
    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_SEARCH.max_depth,
        help="Search depth in individual moves (default: 4)",
    )
    args = parser.parse_args(argv)
    if args.depth < 1:
        parser.error("--depth must be a positive integer")
    return args


def main(argv=None) -> None:
    """Run selected players, retaining two-human play as the default."""
    args = parse_args(argv)
    settings = replace(DEFAULT_SEARCH, max_depth=args.depth)
    policies = {
        "human": human_policy,
        "random": random_policy,
        "minimax": make_minimax_policy(settings),
        "alpha_beta": make_minimax_policy(settings, alpha_beta=True),
    }
    print("Connect Four: X moves first. Choose columns 1-7; enter 'q' to quit.")
    try:
        while play_game(policies[args.x], policies[args.o]) is not None:
            if "human" not in (args.x, args.o):
                break
            if input("Play again? (y/n): ").strip().lower() not in ("y", "yes"):
                break
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.")


if __name__ == "__main__":
    main()
