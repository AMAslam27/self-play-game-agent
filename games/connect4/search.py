"""Connect Four heuristics and defaults; recursion lives in players.minimax."""

from collections.abc import Sequence

from games.connect4.rules import COLUMNS, CONNECT, EMPTY, ROWS
from players.game_search import SearchGame
from players.minimax import SearchConfig

HEURISTIC_VERSION = "connect4-open-lines-playable-threats-v1"

WINDOWS = tuple(
    tuple(
        (row + offset * dr) * COLUMNS + column + offset * dc
        for offset in range(CONNECT)
    )
    for row in range(ROWS)
    for column in range(COLUMNS)
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
    if 0 <= row + (CONNECT - 1) * dr < ROWS
    and 0 <= column + (CONNECT - 1) * dc < COLUMNS
)


def centre_first(actions: Sequence[int]) -> list[int]:
    return sorted(actions, key=lambda column: (abs(column - COLUMNS // 2), column))


def evaluate_position(game: SearchGame, bot: int) -> float:
    """Reward open lines and playable threats symmetrically for both seats."""
    board = game.board
    score = 3 * sum(board[row * COLUMNS + COLUMNS // 2] * bot for row in range(ROWS))
    weights = (0, 1, 8, 40, 0)
    for window in WINDOWS:
        cells = [board[index] for index in window]
        own, opposing = cells.count(bot), cells.count(-bot)
        if own and opposing:
            continue
        count = own or opposing
        value = weights[count]
        if count == CONNECT - 1:
            empty = next(index for index in window if board[index] == EMPTY)
            if empty // COLUMNS == ROWS - 1 or board[empty + COLUMNS] != EMPTY:
                value += 80
        score += value if own else -value
    # Each window contributes at most 120, and centre control at most 3*ROWS.
    return score / (len(WINDOWS) * 120 + 3 * ROWS + 1)


DEFAULT_SEARCH = SearchConfig(
    max_depth=4,
    evaluator=evaluate_position,
    move_order=centre_first,
    tie_break="first",
)
