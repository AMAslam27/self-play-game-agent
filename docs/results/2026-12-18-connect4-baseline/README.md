# Connect Four baseline

On 18 December 2026, depth-4 alpha-beta won all 600 games against an opponent that chose uniformly among legal moves. All six batches completed, with 100 games per seat for each of three seeds.

## Configuration

The evaluator recorded Python `3.14.6`, an empty starting board, the default Connect Four heuristic, and centre-first move ordering. The benchmark branch was checked at commit `9bf1a12f10f9f81581972e4ef4c6dd606d9d4a21`. The run artifacts do not record a Git commit.

```powershell
poetry run python -m evaluation.connect4.evaluate --policy alpha_beta --depth 4 --opponents random --seats x o --seeds 12345 23456 34567 --games 100
```

## Results

All outcomes are from alpha-beta’s perspective. Time by seat is the sum of its three batch durations.

| Alpha-beta seat | Wins | Draws | Losses | 95% Wilson interval for loss rate | Batch time |
|---|---:|---:|---:|---:|---:|
| X | 300 | 0 | 0 | 0.00%–1.26% | 187.3 s |
| O | 300 | 0 | 0 | 0.00%–1.26% | 274.4 s |

The full assessment took **7 min 42 s**. These results establish a baseline against uniform random play under this configuration.

## Verification

The four-game smoke test completed, and its outcomes matched the first two games per seat for seed `12345` in the full run. The separate 200-game repeat used the same derived seeds and matched the SQLite winner recorded for every game number on both seats. The database stores winners by game number, so the comparison verifies outcome reproducibility. JSON, CSV, and SQLite agreed across all three assessments. Branch test, lint, and type-check results were not verified.

The raw artifacts are local under `results/connect4/evaluations/`.

| Assessment | Directory |
|---|---|
| Smoke test | `2026-12-18_15-35-39_165997_UTC_2c8f813f` |
| Full benchmark | `2026-12-18_15-37-33_622597_UTC_4c92decd` |
| Repeat | `2026-12-18_15-46-56_100729_UTC_ef64340f` |
