# Evaluation packages

`common/` contains game-independent batch execution, assessment persistence,
statistics, plotting, SQLite recording, and checkpoint storage. It imports no
game rules or game-specific policies. Callers supply their game loop, policies,
database path, and reporting settings.

`tictactoe/` owns Tic Tac Toe opponent construction, cached exact minimax,
saved-model loading, training-run imports, checkpoint ranking, exhaustive checks,
historical comparisons, and comparison reports. Its historical seed rule,
protocol identities, saved-result formats, and default output paths are preserved.

`connect4/` owns Connect Four policy configuration, independent random streams,
and the baseline evaluation command. Both game packages delegate batches and
assessment writing to the same common implementations.

## Commands

```sh
poetry run python -m evaluation.tictactoe.offline_eval --checkpoint <checkpoint.pt> --games 1000
poetry run python -m evaluation.tictactoe.model_registry training/tictactoe/runs/<run-id>
poetry run python -m evaluation.connect4.evaluate --policy alpha_beta --depth 4 --opponents random --seats x o --seeds 12345 23456 --games 50
poetry run python -m evaluation.common.queries --db <assessment-directory>/games.sqlite3
```

Module paths previously directly under `evaluation` have moved to the appropriate
package. Internal imports and documented commands use these new paths; saved
data requires no migration. The common registry module stores records, while
`tictactoe.model_registry` imports Tic Tac Toe runs into that registry.

See [Connect Four evaluation](../docs/connect4-evaluation.md) and
[Tic Tac Toe offline evaluation](../docs/offline-evaluation.md) for output details.
