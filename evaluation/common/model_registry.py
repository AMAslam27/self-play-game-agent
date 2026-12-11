"""Game-independent checkpoint storage, hashes and protocol identities."""

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY_PATH = (
    Path(__file__).resolve().parents[2] / "results" / "models.sqlite3"
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT NOT NULL,
    game TEXT NOT NULL,
    model_type TEXT NOT NULL,
    name TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status = 'completed'),
    PRIMARY KEY (run_id, game, model_type)
);
CREATE TABLE IF NOT EXISTS evaluation_protocols (
    protocol_id TEXT PRIMARY KEY,
    definition TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_checkpoints (
    checkpoint_hash TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    game TEXT NOT NULL,
    model_type TEXT NOT NULL,
    path TEXT NOT NULL,
    episode INTEGER NOT NULL CHECK (episode >= 0),
    updates INTEGER NOT NULL CHECK (updates >= 0),
    is_final INTEGER NOT NULL CHECK (is_final IN (0, 1)),
    protocol_id TEXT NOT NULL REFERENCES evaluation_protocols(protocol_id),
    FOREIGN KEY (run_id, game, model_type)
        REFERENCES model_runs(run_id, game, model_type)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_final_checkpoint
ON model_checkpoints(run_id, game, model_type) WHERE is_final = 1;
CREATE TABLE IF NOT EXISTS model_evaluations (
    checkpoint_hash TEXT NOT NULL REFERENCES model_checkpoints(checkpoint_hash),
    protocol_id TEXT NOT NULL REFERENCES evaluation_protocols(protocol_id),
    opponent TEXT NOT NULL,
    seat TEXT NOT NULL CHECK (seat IN ('x', 'o')),
    games INTEGER NOT NULL CHECK (games > 0),
    wins INTEGER NOT NULL CHECK (wins >= 0),
    draws INTEGER NOT NULL CHECK (draws >= 0),
    losses INTEGER NOT NULL CHECK (losses >= 0),
    CHECK (games = wins + draws + losses),
    PRIMARY KEY (checkpoint_hash, protocol_id, opponent, seat)
);
"""


def connect_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> sqlite3.Connection:
    """Open a registry, creating its schema when necessary."""
    database = Path(path)
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA)
    except Exception:
        connection.close()
        raise
    return connection


def checkpoint_hash(path: str | Path) -> str:
    """Hash the checkpoint bytes, including weights and experiment identity."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def protocol_identity(definition: Mapping[str, Any]) -> tuple[str, str]:
    """Return a stable fingerprint and canonical JSON protocol definition."""
    encoded = json.dumps(
        dict(definition), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode()).hexdigest(), encoded
