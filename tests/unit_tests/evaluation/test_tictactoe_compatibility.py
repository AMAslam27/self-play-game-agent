"""Compare reorganized evaluation against evidence captured before migration."""

import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from evaluation.common.database import PROJECT_ROOT
from evaluation.common.model_registry import DEFAULT_REGISTRY_PATH
from evaluation.common.recorder import ModelIdentity
from evaluation.tictactoe import offline_eval
from evaluation.tictactoe.matches import DEFAULT_DB_PATH


def test_tictactoe_assessment_matches_pre_migration_fixture(tmp_path, monkeypatch):
    class FirstLegal:
        device = "cpu"

        def __call__(self, game):
            return game.legal_actions()[0]

    monkeypatch.setattr(offline_eval, "_load_player", lambda *args: (
        FirstLegal(), ModelIdentity("fixture", "first-legal", "fixture.pt", "fixed-hash", "explicit"), {}
    ))
    directory = offline_eval.evaluate_checkpoint(
        "fixture.pt", seeds=[11, 22], games=4, output_root=tmp_path
    )
    metadata = json.loads((directory / "assessment.json").read_text())
    for field in ("assessment_id", "started_at", "finished_at", "runtime"):
        metadata.pop(field)
    for row in metadata["batches"]:
        row.pop("duration_seconds")
    with (directory / "evaluation.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    for row in csv_rows:
        row.pop("duration_seconds")
    with closing(sqlite3.connect(directory / "games.sqlite3")) as connection:
        tables = {
            "games": connection.execute("SELECT * FROM games ORDER BY run_id, game_number").fetchall(),
            "runs": connection.execute("SELECT id, policy_x, policy_o, requested_games, seed, status FROM runs ORDER BY id").fetchall(),
            "run_models": connection.execute("SELECT * FROM run_models ORDER BY run_id, seat").fetchall(),
        }
    actual = json.loads(json.dumps({"metadata": metadata, "csv": csv_rows, "tables": tables}))
    fixture = Path(__file__).parent / "fixtures/tictactoe_before_reorganization.json"
    assert actual == json.loads(fixture.read_text())


def test_historical_output_and_registry_paths_are_unchanged():
    assert PROJECT_ROOT == Path(__file__).resolve().parents[3]
    assert DEFAULT_DB_PATH == PROJECT_ROOT / "results/games.sqlite3"
    assert DEFAULT_REGISTRY_PATH == PROJECT_ROOT / "results/models.sqlite3"
    assert offline_eval.DEFAULT_OUTPUT_ROOT == PROJECT_ROOT / "results/tictactoe/evaluations"
