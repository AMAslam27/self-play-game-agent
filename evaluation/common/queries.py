"""Summarise an explicitly selected game's results database."""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    args = parser.parse_args(argv)
    if not args.db.is_file():
        parser.error("Database does not exist")
    with closing(
        sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True)
    ) as connection:
        connection.row_factory = sqlite3.Row
        queries = Path(__file__).with_suffix(".sql").read_text(encoding="utf-8")
        for query in queries.split(";"):
            if not query.strip():
                continue
            cursor = connection.execute(query)
            print("\n" + " | ".join(column[0] for column in cursor.description))
            for row in cursor:
                print(" | ".join(str(value) for value in row))


if __name__ == "__main__":
    main()
