"""Repeatability, recording, isolation and interruption of Connect Four batches."""

import csv
import json
import random
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from evaluation.common.database import PROJECT_ROOT, connect_database
from evaluation.common.recorder import RunRecorder
from evaluation.connect4 import evaluate as module
from evaluation.connect4 import matches


def assessment(directory):
    metadata = json.loads((directory / "assessment.json").read_text())
    with (directory / "evaluation.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with closing(sqlite3.connect(directory / "games.sqlite3")) as connection:
        games = connection.execute("SELECT run_id, game_number, winner FROM games ORDER BY run_id, game_number").fetchall()
        runs = connection.execute("SELECT id, policy_x, policy_o, requested_games, seed, status FROM runs ORDER BY id").fetchall()
    return metadata, rows, games, runs


def test_repeated_runs_preserve_outcomes_protocol_and_global_rng(tmp_path):
    before = random.getstate()
    first = module.evaluate(depth=1, seeds=[11, 22], games=3, output_root=tmp_path)
    existing = {path.name: path.read_bytes() for path in first.iterdir()}
    second = module.evaluate(depth=1, seeds=[11, 22], games=3, output_root=tmp_path)
    a, b = assessment(first), assessment(second)
    assert first != second
    assert a[2:] == b[2:]
    assert a[0]["protocol_id"] == b[0]["protocol_id"]
    assert a[0]["summary"] == b[0]["summary"]
    assert a[0]["protocol"]["game"] == "connect4"
    assert a[0]["requested_batches"] == len(a[1]) == 4
    assert len(a[2]) == 12
    assert all(row["games"] == 6 for row in a[0]["summary"])
    assert all(row["loss_rate_ci_method"] == "wilson" for row in a[0]["summary"])
    assert existing == {path.name: path.read_bytes() for path in first.iterdir()}
    assert random.getstate() == before


@pytest.mark.parametrize("seat, expected", [("x", (2, 0)), ("o", (0, 2))])
def test_shared_batch_runner_counts_candidate_perspective(tmp_path, seat, expected):
    first_legal = lambda game: game.legal_actions()[0]
    with closing(connect_database(tmp_path / "games.sqlite3")) as connection:
        result = matches.evaluate_matches(first_legal, first_legal, seat=seat, games=2,
                                          recorder=RunRecorder(connection))
        assert (result.wins, result.losses) == expected
        assert result.draws == 0 and result.games == 2
        assert connection.execute("SELECT winner FROM games").fetchall() == [(1,), (1,)]


def test_opponent_order_does_not_change_batch_results(tmp_path):
    results = []
    for opponents in (("random", "minimax"), ("minimax", "random")):
        directory = module.evaluate("random", opponents=opponents, opponent_depth=1,
                                    seeds=[7], games=3, output_root=tmp_path)
        metadata, _, _, _ = assessment(directory)
        results.append({(row["opponent"], row["seat"]):
                        tuple(row[key] for key in ("seed", "candidate_seed", "wins", "draws", "losses"))
                        for row in metadata["batches"]})
    assert results[0] == results[1]


def test_search_algorithms_and_deterministic_uncertainty(tmp_path):
    records = []
    for policy in ("minimax", "alpha_beta"):
        directory = module.evaluate(policy, depth=1, opponents=["alpha_beta"], opponent_depth=1,
                                    games=2, seeds=[1, 2], output_root=tmp_path)
        metadata, _, games, _ = assessment(directory)
        records.append(games)
        assert all(row["loss_rate_ci_reason"] == "deterministic_matchup" for row in metadata["summary"])
        assert all(row["loss_rate_ci_lower"] is None for row in metadata["summary"])
    assert records[0] == records[1]


def test_policy_depths_are_recorded_and_change_protocol_identity(tmp_path):
    identities = set()
    for depth, opponent_depth in ((1, 1), (2, 1), (1, 2)):
        directory = module.evaluate(depth=depth, opponents=["minimax"], opponent_depth=opponent_depth,
                                    games=1, seats=["x"], output_root=tmp_path)
        metadata = assessment(directory)[0]
        identities.add(metadata["protocol_id"])
        assert metadata["protocol"]["candidate"]["max_depth"] == depth
        assert metadata["protocol"]["opponents"]["minimax"]["max_depth"] == opponent_depth
    assert len(identities) == 3


def test_partial_batch_keeps_recorded_games_but_is_not_pooled(tmp_path):
    def stop():
        databases = list(tmp_path.glob("*/games.sqlite3"))
        if not databases:
            return False
        with closing(sqlite3.connect(databases[0])) as connection:
            return connection.execute("SELECT count(*) FROM games").fetchone()[0] >= 2

    directory = module.evaluate(depth=1, games=5, output_root=tmp_path, should_stop=stop)
    metadata, rows, games, runs = assessment(directory)
    assert metadata["status"] == rows[0]["status"] == runs[0][-1] == "interrupted"
    assert len(games) == 2
    assert rows[0]["loss_rate_ci_reason"] == "incomplete_batch"
    assert all(row["games"] == 0 for row in metadata["summary"])


def test_stop_before_first_batch_records_no_games(tmp_path):
    directory = module.evaluate(output_root=tmp_path, should_stop=lambda: True)
    metadata, rows, games, runs = assessment(directory)
    assert metadata["status"] == "interrupted"
    assert rows == games == runs == []


@pytest.mark.parametrize("error, status", [(RuntimeError("policy failed"), "failed"),
                                          (KeyboardInterrupt(), "interrupted")])
def test_failures_preserve_run_and_assessment_status(tmp_path, monkeypatch, error, status):
    def broken(game):
        raise error

    monkeypatch.setattr(module, "make_policy", lambda *args: broken)
    if status == "failed":
        with pytest.raises(RuntimeError, match="policy failed"):
            module.evaluate(output_root=tmp_path)
    else:
        module.evaluate(output_root=tmp_path)
    metadata, _, games, runs = assessment(next(tmp_path.iterdir()))
    assert metadata["status"] == runs[0][-1] == status
    assert games == []
    assert metadata["active_batch"]["seat"] == "x"


@pytest.mark.parametrize("kwargs", [
    {"games": 0}, {"games": True}, {"seeds": []}, {"seeds": [1, 1]}, {"seeds": [-1]},
    {"seeds": [2**32]}, {"seats": ["x", "x"]}, {"opponents": []},
    {"opponents": ["human"]}, {"policy": "human"}, {"depth": 0}, {"opponent_depth": 0},
])
def test_invalid_settings_create_no_output(tmp_path, kwargs):
    root = tmp_path / "assessments"
    with pytest.raises(ValueError):
        module.evaluate(output_root=root, **kwargs)
    assert not root.exists()


@pytest.mark.parametrize("args", [["--games", "0"], ["--depth", "0"],
                                  ["--opponent-depth", "0"], ["--seeds", "1", "1"]])
def test_cli_rejects_invalid_settings(args):
    with pytest.raises(SystemExit) as error:
        module.parse_args(args)
    assert error.value.code == 2


def test_module_entrypoint_writes_results_and_exits(tmp_path):
    process = subprocess.run([
        sys.executable, "-m", "evaluation.connect4.evaluate", "--policy", "random",
        "--opponents", "random", "--games", "2", "--seeds", "11", "22",
        "--output-root", str(tmp_path),
    ], cwd=PROJECT_ROOT, text=True, capture_output=True, timeout=60)
    assert process.returncode == 0, process.stderr
    assert "candidate X" in process.stdout and "candidate O" in process.stdout
    assert "2/2 complete seed batches" in process.stdout
    assert assessment(next(tmp_path.iterdir()))[0]["status"] == "completed"


def test_checkpoint_evaluation_records_hash_and_candidate_seat(tmp_path):
    import torch

    from evaluation.common.model_registry import checkpoint_hash
    from models.connect4_q_network import Connect4QNetwork
    from training.checkpoints import CHECKPOINT_VERSION

    checkpoint = tmp_path / "model.pt"
    torch.save({
        "checkpoint_version": CHECKPOINT_VERSION,
        "game": "connect4",
        "run_id": "test-run",
        "config": {"network": {}},
        "agent": {"online_network": Connect4QNetwork().state_dict()},
    }, checkpoint)
    directory = module.evaluate(checkpoint=checkpoint, games=2, output_root=tmp_path)
    metadata, _, games, runs = assessment(directory)
    digest = checkpoint_hash(checkpoint)
    assert metadata["protocol"]["candidate"]["checkpoint_sha256"] == digest
    assert metadata["checkpoint"]["run_id"] == "test-run"
    assert len(games) == 4
    assert runs[0][1:3] == (f"dqn:{digest}", "random")
    assert runs[1][1:3] == ("random", f"dqn:{digest}")
    with closing(sqlite3.connect(directory / "games.sqlite3")) as connection:
        assert connection.execute(
            "SELECT seat, checkpoint_hash FROM run_models ORDER BY run_id"
        ).fetchall() == [("x", digest), ("o", digest)]


def test_fixed_openings_reach_policies_in_both_seats(tmp_path, monkeypatch):
    moves = [[3], [2, 4]]
    opening_file = tmp_path / "openings.json"
    opening_file.write_text(json.dumps(moves))
    starts = []

    def make_policy(name, *_):
        def observe(game):
            count = sum(piece != 0 for piece in game.board)
            if count == 1 or (count == 2 and game.board[38] == 0):
                starts.append((name, game.current_player, count))
            return game.legal_actions()[0]
        return observe

    monkeypatch.setattr(module, "make_policy", make_policy)
    directory = module.evaluate(
        "minimax", opponents=["alpha_beta"], openings=opening_file, output_root=tmp_path
    )
    metadata, rows, games, _ = assessment(directory)
    assert metadata["protocol"]["openings"] == moves
    assert [row["opening_index"] for row in rows] == ["1", "2", "1", "2"]
    assert starts == [
        ("alpha_beta", -1, 1), ("minimax", 1, 2),
        ("minimax", -1, 1), ("alpha_beta", 1, 2),
    ]
    assert len(games) == 4
    assert all(row["completed_opening_batches"] == 2 for row in metadata["summary"])
    assert all(row["loss_rate_ci_lower"] is None for row in metadata["summary"])


@pytest.mark.parametrize("moves", [
    [], [[True]], [[7]], [[0, 1, 0, 1, 0, 1, 0]], [[0, 1, 2], [2, 1, 0]],
])
def test_invalid_fixed_openings_create_no_assessment(tmp_path, moves):
    opening_file = tmp_path / "openings.json"
    opening_file.write_text(json.dumps(moves))
    output = tmp_path / "results"
    with pytest.raises(ValueError):
        module.evaluate(opponents=["alpha_beta"], openings=opening_file, output_root=output)
    assert not output.exists()
