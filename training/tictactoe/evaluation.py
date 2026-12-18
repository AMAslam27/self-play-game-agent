"""Fixed opponents and independent evaluation matches for Tic-Tac-Toe."""

from functools import partial

from evaluation.tictactoe.matches import (
    evaluate_matches,
    evaluation_seed,
    make_opponent,
)
from players.tictactoe_player import TicTacToePlayerAdapter
from training.evaluation import evaluate_agent as evaluate_training_agent
from training.evaluation import greedy_player

evaluate_agent = partial(
    evaluate_training_agent,
    player=partial(greedy_player, adapter=TicTacToePlayerAdapter()),
    evaluate_matches=evaluate_matches,
    make_opponent=make_opponent,
    evaluation_seed=evaluation_seed,
)
