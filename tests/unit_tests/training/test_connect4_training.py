import json

import pytest
import torch

from games.connect4.rules import PLAYER_O, PLAYER_X, Connect4
from players.connect4_player import Connect4PlayerAdapter, build_connect4_model
from players.load_checkpoints import load_model_checkpoint
from players.saved_agent import SavedAgentPlayer
from training.checkpoints import load_checkpoint
from training.connect4.environment import Connect4Adapter
from training.connect4.train import _resolve_settings, run_training
from training.metrics import read_metrics


def test_both_seats_encode_pieces_relative_to_the_learner():
    adapter = Connect4Adapter(lambda _: 0)
    x = adapter.reset(PLAYER_X)
    assert x.board == (0,) * 42
    assert x.action_mask == (True,) * 7
    o = adapter.reset(PLAYER_O)
    assert o.board[35] == -1
    after_move, reward, done = adapter.step(1)
    assert (after_move.board[28], after_move.board[36], reward, done) == (-1, 1, 0, False)


def test_full_column_is_masked_and_rejected_without_losing_the_turn():
    adapter = Connect4Adapter(lambda _: 0)
    adapter.reset()
    for _ in range(3):
        observation, _, _ = adapter.step(0)
    assert observation.action_mask == (False, True, True, True, True, True, True)
    with pytest.raises(ValueError, match="Illegal action"):
        adapter.step(0)


@pytest.mark.parametrize(("seat", "opponent_column", "action", "reward"), [
    (PLAYER_X, 1, 0, 1.0),
    (PLAYER_O, 0, 1, -1.0),
])
def test_terminal_transition_masks_all_columns(seat, opponent_column, action, reward):
    adapter = Connect4Adapter(lambda _: opponent_column)
    adapter.reset(seat)
    for _ in range(4 if seat == PLAYER_X else 3):
        observation, actual_reward, done = adapter.step(action)
    assert (actual_reward, done, observation.action_mask) == (reward, True, (False,) * 7)
    with pytest.raises(RuntimeError, match="Call reset"):
        adapter.step(2)


def test_full_board_draw_is_terminal_with_zero_reward():
    moves = [0, 2, 2, 0] * 3 + [1, 3, 3, 1] * 3 + [4, 6, 6, 4] * 3 + [5] * 6
    opponent_moves = iter(moves[1::2])
    adapter = Connect4Adapter(lambda _: next(opponent_moves))
    adapter.reset()
    for action in moves[:-2:2]:
        _, reward, done = adapter.step(action)
        assert (reward, done) == (0.0, False)
    observation, reward, done = adapter.step(moves[-2])
    assert (reward, done, observation.action_mask) == (0.0, True, (False,) * 7)


def test_cuda_is_default_and_cpu_is_explicit():
    assert _resolve_settings({})["experiment"]["device"] == "cuda"
    assert _resolve_settings({}, device="cpu")["experiment"]["device"] == "cpu"


def test_cuda_unavailable_exits_before_creating_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match="CUDA training requires"):
        run_training({"artifacts": {"output_root": str(output)}})
    assert not output.exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_updates_resumes_and_loads_checkpoint(tmp_path, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr("training.connect4.train.plot_training_metrics", lambda *_: [])
    config = {
        "training": {"episodes": 2, "batch_size": 4, "learning_starts": 4},
        "evaluation": {"games_per_opponent_per_seat": 2},
        "artifacts": {"output_root": str(tmp_path), "save_code_version": False},
    }
    if device == "cpu":
        config["experiment"] = {"device": "cpu"}
    run_dir = run_training(config)
    checkpoint = run_dir / "checkpoints" / "latest.pt"
    before = load_checkpoint(checkpoint)
    assert before["game"] == "connect4"
    assert before["agent"]["learning_updates"] > 0
    assert list(read_metrics(run_dir, "evaluation"))

    config["training"]["episodes"] = 3
    assert run_training(config, resume=checkpoint) == run_dir
    after = load_checkpoint(checkpoint)
    assert after["agent"]["learning_updates"] > before["agent"]["learning_updates"]
    assert [row["seat"] for row in read_metrics(run_dir, "episodes")] == ["x", "o", "x"]
    metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert [session["device"] for session in metadata["sessions"]] == [device, device]

    loaded = load_model_checkpoint(checkpoint, build_connect4_model, device="cpu")
    policy = SavedAgentPlayer(loaded.model, Connect4PlayerAdapter(), device="cpu")
    game = Connect4()
    for _ in range(6):
        game.step(0)
    assert policy(game) in game.legal_actions()
