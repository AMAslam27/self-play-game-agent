from dataclasses import replace

import pytest

from games.connect4.rules import Connect4
from games.connect4.search import DEFAULT_SEARCH as C4_SEARCH
from games.tictactoe.rules import TicTacToe
from games.tictactoe.search import DEFAULT_SEARCH as TTT_SEARCH
from players.game_search import GameSearchAdapter
from players.minimax import (
    SearchConfig, alpha_beta_minimax_policy, make_minimax_policy,
    minimax_policy, score_game,
)

POLICIES = (minimax_policy, alpha_beta_minimax_policy)


@pytest.mark.parametrize("game_type, defaults", [(TicTacToe, TTT_SEARCH), (Connect4, C4_SEARCH)])
def test_pruning_reduces_work_without_changing_value_or_move(game_type, defaults):
    class CountingAdapter(GameSearchAdapter):
        def __init__(self):
            self.nodes = 0

        def successor(self, game, action):
            self.nodes += 1
            return super().successor(game, action)

    game = game_type()
    config = replace(defaults, max_depth=4)
    plain, pruned = CountingAdapter(), CountingAdapter()
    assert minimax_policy(game, config, adapter=plain) == alpha_beta_minimax_policy(
        game, config, adapter=pruned
    )
    assert 0 < pruned.nodes < plain.nodes
    assert score_game(game, 1, config) == score_game(game, 1, config, alpha_beta=True)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("tie, expected", [("lowest", 0), ("highest", 8), ("first", 8)])
def test_ties_are_independent_of_traversal_order(policy, tie, expected):
    config = SearchConfig(max_depth=1, evaluator=lambda game, bot: 0,
                          move_order=lambda actions: list(reversed(actions)), tie_break=tie)
    assert policy(TicTacToe(), config) == expected


@pytest.mark.parametrize("policy", POLICIES)
def test_depth_counts_root_move_and_checks_terminal_before_evaluator(policy):
    seen = []

    def evaluate(game, bot):
        seen.append(sum(cell != 0 for cell in game.board))
        return 0

    config = SearchConfig(max_depth=1, evaluator=evaluate, win_score=10)
    game = TicTacToe()
    game.board = [1, 1, 0, -1, -1, 0, 0, 0, 0]
    assert policy(game, config) == 2
    assert set(seen) == {5}


@pytest.mark.parametrize("depth", [0, -1, True, 1.5])
def test_invalid_depth_rejected(depth):
    with pytest.raises(ValueError, match="max_depth"):
        SearchConfig(max_depth=depth, evaluator=lambda game, bot: 0)


def test_depth_limit_requires_evaluator():
    with pytest.raises(ValueError, match="evaluator"):
        SearchConfig(max_depth=1)


@pytest.mark.parametrize("value", [1, -1, float("nan"), float("inf")])
def test_invalid_heuristics_rejected(value):
    config = SearchConfig(max_depth=1, evaluator=lambda game, bot: value)
    with pytest.raises(ValueError, match="Evaluator"):
        minimax_policy(TicTacToe(), config)


@pytest.mark.parametrize("win_score", [0, -1, float("nan"), float("inf")])
def test_invalid_terminal_score_rejected(win_score):
    with pytest.raises(ValueError, match="win_score"):
        SearchConfig(win_score=win_score)


def test_invalid_ordering_rejected():
    config = replace(TTT_SEARCH, move_order=lambda actions: actions[:-1])
    with pytest.raises(ValueError, match="every legal action"):
        minimax_policy(TicTacToe(), config)


@pytest.mark.parametrize("game_type, defaults", [(TicTacToe, TTT_SEARCH), (Connect4, C4_SEARCH)])
@pytest.mark.parametrize("pruning", [False, True])
def test_factory_binds_settings_for_both_games(game_type, defaults, pruning):
    config = replace(defaults, max_depth=1)
    game = game_type()
    policy = make_minimax_policy(config, alpha_beta=pruning)
    direct = alpha_beta_minimax_policy if pruning else minimax_policy
    assert policy(game) == direct(game, config)
