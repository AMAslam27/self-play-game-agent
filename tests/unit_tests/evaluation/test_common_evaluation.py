"""Shared CLI interruption and game-independent result queries."""

import signal
from contextlib import closing

import pytest

from evaluation.common.database import connect_database
from evaluation.common.queries import main as query_results
from evaluation.common.recorder import RunRecorder
from evaluation.common.reporting import stop_on_interrupt


def test_interrupt_handler_requests_stop_then_interrupts_and_restores_handler():
    original = signal.getsignal(signal.SIGINT)
    with stop_on_interrupt() as should_stop:
        handler = signal.getsignal(signal.SIGINT)
        assert not should_stop()
        handler(signal.SIGINT, None)
        assert should_stop()
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGINT, None)
    assert signal.getsignal(signal.SIGINT) == original


def test_query_command_reads_an_explicit_database_without_modifying_it(tmp_path, capsys):
    path = tmp_path / "games.sqlite3"
    with closing(connect_database(path)) as connection:
        recorder = RunRecorder(connection)
        recorder.start_run("alpha_beta", "random", 1, seed=42)
        recorder.record_game(1, 1)
        recorder.finish_run()
    before = path.read_bytes()
    query_results(["--db", str(path)])
    assert "alpha_beta" in capsys.readouterr().out
    assert before == path.read_bytes()


def test_query_command_rejects_missing_database(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(SystemExit):
        query_results(["--db", str(path)])
    assert not path.exists()
