# Repeatable Connect Four evaluation

Evaluate any of `random`, `minimax`, or `alpha_beta` against one or more of the
same policies. No training or checkpoint is required.

```sh
poetry run python -m evaluation.connect4.evaluate --policy alpha_beta --depth 4 --opponents random --seats x o --seeds 12345 23456 --games 50
```

Games are requested **per opponent, candidate seat, and base seed**. This example
runs 200 games. `--depth` controls the candidate; `--opponent-depth` independently
controls search opponents. Both count individual moves, including the selected
move. Human players are excluded from evaluation. Defaults are alpha-beta at
depth 4 against random, both seats, seed 12345, and 100 games per batch.

## Evaluate a DQN checkpoint

Use `--checkpoint` in place of `--policy` to load a Connect Four DQN
checkpoint. Evaluation uses greedy legal actions on CPU with no exploration.
The assessment records the checkpoint's SHA-256, and SQLite records its
identity and seat alongside each match batch.

```powershell
poetry run python -m evaluation.connect4.evaluate --checkpoint "<checkpoint>" --opponents random --seats x o --seeds 12345 23456 34567 --games 100
poetry run python -m evaluation.connect4.evaluate --checkpoint "<checkpoint>" --opponents alpha_beta --opponent-depth 4 --seats x o --games 1
```

To play the same fixed starting positions from both seats, add
`--openings <file.json>` with deterministic policies. The file contains an
array of nonempty move sequences using zero-based columns, for example
`[[3, 2, 4, 2], [3, 3, 4, 5, 6]]`. Positions must be legal, distinct, and
nonterminal. Each position is played once per seat and opponent, with the
next player determined by the opening moves. The assessment embeds the
sequences, and the fixed-opening CSV includes a one-based `opening_index`.
Use one seed and one game per opening in this mode. Report counts for these
deterministic matchups.

## Repeatability

Each batch creates separate local generators for candidate and opponent. Seeds
are derived from the canonical JSON encoding of `game`, `seed_rule`, `base_seed`,
`opponent`, `seat` (the candidate seat), and `role` (`candidate` or `opponent`).
The first 15 hexadecimal digits of the SHA-256 hash form a SQLite-safe integer.
The seed-rule identifier is `sha256-canonical-json-connect4-batch-v1-first-15-hex`.
Random sampling never consumes Python's global generator. Reordering or selecting
a subset of opponents, seats, or base seeds does not change individual batch
streams. Candidate algorithms share the same opponent stream for comparisons.

With the same implementation, runtime, and settings, repeated assessments have
the same per-game outcomes. IDs, timestamps, and durations naturally differ.
Plain and alpha-beta minimax with equal settings select the same moves.
The default is an empty starting board. Changing seeds alone does not vary the
starting position for deterministic policies.

## Saved evidence

Every command creates a unique directory under
`results/connect4/evaluations/`, configurable with `--output-root`:

- `assessment.json`: protocol identity, candidate/opponent settings, heuristic
  version, ordering, tie-breaking, runtime, batch results, and pooled summaries.
- `evaluation.csv`: one row per batch, including the base seed, opponent seed
  (`seed`), `candidate_seed`, seat, wins/draws/losses, average return, duration,
  status, uncertainty, and database run ID.
- `games.sqlite3`: the existing shared schema with one committed outcome per
  completed game. It is separate from Tic Tac Toe databases and prior assessments.

Results and average return are from the candidate's perspective for each seat.
Average return is `(wins - losses) / games`. Duration is the batch's elapsed
wall-clock time, rather than a per-move timing or search-node count.

Summaries pool completed batches by opponent and seat. Loss-rate Wilson intervals
use the shared 95% calculation when at least one participant is random, assuming
independent games with fixed policies and loss probability. Intervals are omitted
for deterministic matchups and incomplete batches. Partial batches remain in the
CSV/JSON and database but are excluded from pooled summaries.

## Interruptions and failures

The first Ctrl+C requests a stop after the current game; a second interrupts
immediately. Completed games remain committed. Graceful interruption writes an
interrupted assessment and exits with code 130. Policy errors mark the run and
assessment failed, preserve completed evidence, and exit with code 1. A successful
command exits with code 0. Interrupted assessments are evidence, not resumable runs.

Inspect a saved database with:

```sh
poetry run python -m evaluation.common.queries --db <assessment-directory>/games.sqlite3
```
