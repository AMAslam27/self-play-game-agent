"""Standard Connect Four rules on a flat, top-to-bottom board."""

from collections.abc import Sequence

ROWS = 6
COLUMNS = 7
CONNECT = 4
EMPTY = 0
PLAYER_X = 1
PLAYER_O = -1


def winner(board: Sequence[int]) -> int:
    """Return the player with four in a row, or EMPTY if there is no winner."""
    for row in range(ROWS):
        for column in range(COLUMNS):
            player = board[row * COLUMNS + column]
            if player == EMPTY:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row = row + (CONNECT - 1) * dr
                end_column = column + (CONNECT - 1) * dc
                if not (0 <= end_row < ROWS and 0 <= end_column < COLUMNS):
                    continue
                if all(
                    board[(row + offset * dr) * COLUMNS + column + offset * dc]
                    == player
                    for offset in range(1, CONNECT)
                ):
                    return player
    return EMPTY


class Connect4:
    def __init__(self):
        self.reset()

    def reset(self) -> list[int]:
        """Clear the board, set X to move first, and return a board copy."""
        self.board = [EMPTY] * (ROWS * COLUMNS)
        self.current_player = PLAYER_X
        return list(self.board)

    def legal_actions(self) -> list[int]:
        """Return non-full columns (0-6), or no actions once the game ends."""
        if self.is_terminal():
            return []
        return [column for column in range(COLUMNS) if self.board[column] == EMPTY]

    def step(self, action: int) -> tuple[list[int], float, bool]:
        """Drop a piece and return (board copy, mover's reward, done).

        A win rewards +1; a draw or ongoing game rewards 0. Invalid moves,
        including moves after completion, raise ValueError without changing state.
        """
        if (
            not isinstance(action, int)
            or isinstance(action, bool)
            or action not in self.legal_actions()
        ):
            raise ValueError(f"Illegal action: {action}")

        for row in range(ROWS - 1, -1, -1):
            index = row * COLUMNS + action
            if self.board[index] == EMPTY:
                self.board[index] = self.current_player
                break

        reward = 1.0 if self.winner() != EMPTY else 0.0
        done = self.is_terminal()
        if not done:
            self.current_player = -self.current_player
        return list(self.board), reward, done

    def winner(self) -> int:
        """Return the winning player, or EMPTY if neither player has won."""
        return winner(self.board)

    def is_terminal(self) -> bool:
        """Return whether a player has won or the board is full."""
        return self.winner() != EMPTY or EMPTY not in self.board

    def render(self) -> None:
        """Print rows from top to bottom, followed by zero-based column labels."""
        symbols = {PLAYER_X: "X", PLAYER_O: "O", EMPTY: "."}
        for row in range(ROWS):
            print(
                " ".join(
                    symbols[cell]
                    for cell in self.board[row * COLUMNS : (row + 1) * COLUMNS]
                )
            )
        print(" ".join(str(column) for column in range(COLUMNS)))
        print()
