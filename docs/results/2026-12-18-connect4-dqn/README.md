# First Connect Four DQN

On 18 December 2026, the final checkpoint won **537 of 600 games (89.5%)**
against uniform random play, up from **421 of 600 (70.2%)** at initialization.
Against depth-4 alpha-beta it won **one of 42 games**, as X from the fourth
fixed opening.

## Training

Run `20261218T190137147705Z_fdd7d735` trained for 20,000 games against uniform
random play, alternating seats with seed `42`. It completed 182,368 learner
decisions and 181,369 optimizer updates in 25 minutes on an NVIDIA GeForce
RTX 5060 Laptop GPU. The network had 42 inputs, two 128-unit ReLU layers,
and seven action values. Training used Adam at `0.001`, a replay capacity of
10,000, batch size 64, and discount `0.99`. Exploration decayed from
`1.0` to `0.05` over 50,000 learner decisions.

The training run used Python `3.14.6` and PyTorch `2.14.1+cu130`. The
metadata recorded base commit `0c11e857d1acbfce5930df3de52dab2fb7267852`
with a dirty working tree. Reproducing the training code requires the
Connect Four training changes in addition to that base commit. The evaluation
loaded the frozen checkpoints on CPU and chose the highest-valued legal
column with no exploration.

## Against uniform random

Each checkpoint played 100 games per seat for each of the seeds `12345`,
`23456`, and `34567` from empty boards. The opponent used the same
seed derivation, seeds, and game counts as the
[depth-4 alpha-beta baseline](../2026-12-18-connect4-baseline/README.md).

| Checkpoint | DQN seat | Wins | Draws | Losses | 95% Wilson interval for loss rate |
|---|---|---:|---:|---:|---:|
| Initial | X | 227 | 1 | 72 | 19.52%–29.14% |
| Final | X | 273 | 0 | 27 | 6.26%–12.78% |
| Initial | O | 194 | 0 | 106 | 30.14%–40.90% |
| Final | O | 264 | 0 | 36 | 8.80%–16.17% |

The final checkpoint gained 46 wins as X and 70 wins as O. The intervals
describe sampling uncertainty against random play for these frozen
checkpoints. The experiment used one training seed.

## Against depth-4 alpha-beta

The final checkpoint played once per seat from the empty board and once per
seat from each of the same [20 fixed openings](openings.json). The openings
were generated after training and frozen before evaluation. A local RNG with
seed `314159` sampled uniformly among legal columns for 10 unique positions
after four moves and 10 after five moves. Both policies are deterministic,
so these results are counts for the positions tested.

| Starting position | DQN seat | Wins | Draws | Losses |
|---|---|---:|---:|---:|
| Empty board | X | 0 | 0 | 1 |
| Empty board | O | 0 | 0 | 1 |
| Fixed openings | X | 1 | 0 | 19 |
| Fixed openings | O | 0 | 0 | 20 |

## Reproduce the evaluation

Run from the repository root with the local checkpoints for the training run.

```powershell
$checkpoints = "training/connect4/runs/20261218T190137147705Z_fdd7d735/checkpoints"
$initial = Join-Path $checkpoints "episode-00000000_updates-00000000_session-001.pt"
$final = Join-Path $checkpoints "episode-00020000_updates-00181369_session-001.pt"
$openings = "docs/results/2026-12-18-connect4-dqn/openings.json"

poetry run python -m evaluation.connect4.evaluate --checkpoint $initial --opponents random --seats x o --seeds 12345 23456 34567 --games 100
poetry run python -m evaluation.connect4.evaluate --checkpoint $final --opponents random --seats x o --seeds 12345 23456 34567 --games 100
poetry run python -m evaluation.connect4.evaluate --checkpoint $final --opponents alpha_beta --opponent-depth 4 --seats x o --games 1
poetry run python -m evaluation.connect4.evaluate --checkpoint $final --opponents alpha_beta --opponent-depth 4 --seats x o --openings $openings
```

| Checkpoint | SHA-256 |
|---|---|
| Initial | `71f1dffcccd29b21edd7dbd05e50c2b4ed8dfd5d2525cfeac7b7d0da86acd780` |
| Final | `0db5fe925b6b816aade074b0eb91d0963cfedfbebf9b7c09bf6df230e12acc96` |

JSON, CSV, and SQLite agreed on all 1,242 reported games. A second
fixed-opening run matched all 40 outcomes by opening index and seat.
Checkpoints and raw assessment artifacts are local. The assessment
directories are under `results/connect4/evaluations/`.

| Assessment | Local directory |
|---|---|
| Initial vs random | `2026-12-18_19-35-23_631320_UTC_c9e1d98e` |
| Final vs random | `2026-12-18_19-35-23_640930_UTC_12e2b18c` |
| Final vs alpha-beta, empty board | `2026-12-18_19-35-23_637996_UTC_c4209f2e` |
| Final vs alpha-beta, fixed openings | `2026-12-18_19-35-57_899823_UTC_10778bf4` |
| Fixed-opening repeat | `2026-12-18_19-35-23_643217_UTC_68974605` |
