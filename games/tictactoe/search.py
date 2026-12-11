"""Tic Tac Toe evaluation and compatibility defaults for shared search."""

from games.tictactoe.rules import WIN_LINES
from players.game_search import SearchGame
from players.minimax import SearchConfig


def evaluate_position(game: SearchGame, bot: int) -> float:
    """Score unblocked lines; stay strictly inside terminal +/-1."""
    score = 0
    for line in WIN_LINES:
        cells = [game.board[index] for index in line]
        own, opposing = cells.count(bot), cells.count(-bot)
        if not opposing:
            score += own * own
        if not own:
            score -= opposing * opposing
    return score / (len(WIN_LINES) * 9 + 1)


DEFAULT_SEARCH = SearchConfig(evaluator=evaluate_position)
