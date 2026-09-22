# Binary random calibration

K=2 adaptation of `../scripts/prevalence_k5_parallel.py`, with E0-E5 plus MLE,
raw PPI and complete-case (`Labels`) estimation. The added estimators are imported
from the sibling `../multiclass-added-estimators/run_experiment.py` module.
Keep both folders in this repository.

## Design and saved run

Calibration and target samples are independent draws from the same population;
calibration class counts are random, not fixed quotas.

| Scenario | Positive prevalence | Symmetric classifier accuracy |
|---|---:|---:|
| R1 | 0.50 | 0.85 |
| R2 | 0.20 | 0.85 |
| R3 | 0.10 | 0.85 |
| R4 | 0.20 | 0.65 |

Four `(target N, actual calibration m)` settings: `(5000,1000)`, `(5000,500)`,
`(500,1000)`, `(500,500)`. The historical write-up index is `n=m/5`, even at K=2.
E2/E5 use row strength 20 and anchor `[[.95,.05],[.05,.95]]`.

`results/full_20260922T011446_433534Z/` contains the completed 2,000-replication
run: 32,000 datasets, 576,000 method/class records and 64,000 Bayesian fits.

- `simulated_counts.csv.gz`: every dataset's counts and seeds.
- `replicate_results.csv.gz`: every estimate and interval for all nine methods.
- `stan_diagnostics.csv.gz`: diagnostics for every Bayesian fit, including
  parameter-level R-hat/ESS and the original raw-draw retention indicator.
- `summary.csv`, `diagnostic_summary.csv`, `paired_mse_comparisons.csv`,
  `clipping_check.csv`: saved numerical summaries and follow-up checks.
- `run_config.json`, `random_calibration.stan`, `source_snapshot/`: immutable
  original-run configuration and exact original scientific code.
- `audit_results.json`: the original completed-run audit, including SQLite checks.
- `posterior-audit/*.tar.gz`: retained chain CSVs and parameter summaries for
  replications 0 and 1999 in every cell (64 fits / 256 chains). Archives preserve
  their original relative `attempts/...` paths; e.g. `tar -xzf FILE -C RUN_DIRECTORY`.
- `artifact_manifest.json`: compressed-file and uncompressed-export SHA-256 hashes.

CSV compression is lossless. Read directly with `pandas.read_csv("file.csv.gz")`.
The original configuration/diagnostics can contain historical local paths; these
are provenance, not runtime dependencies. Source hashes refer to the immutable
`source_snapshot` files, rather than the relocated runnable modules above.

The duplicate SQLite restart database, compiler binaries, virtual environment,
stdout logs, superseded pilots/smoke runs, manuscripts and report figures are not
included. Published exports support analysis/reproduction; start a new output
folder to rerun the simulation. Do not try to resume the published archive.

## Setup and execution

Recorded environment: Python 3.11.5, packages pinned in `requirements.txt`,
CmdStan 2.35.0. Run commands from the repository root on macOS/Linux (the
production checkpoint lock uses `fcntl`). A C++ toolchain is needed for Stan.

```sh
python3.11 -m venv binary-random-calibration/.venv
binary-random-calibration/.venv/bin/python -m pip install -r binary-random-calibration/requirements.txt
binary-random-calibration/.venv/bin/python -c 'import cmdstanpy; cmdstanpy.install_cmdstan(version="2.35.0")'
```

An existing installation can be selected through `CMDSTAN`; otherwise CmdStanPy's
default installation is used. The runner generates and compiles its Stan source
on the first run. It does not depend on a previously compiled local model.

```sh
# Configuration only: no sampling without --execute.
binary-random-calibration/.venv/bin/python binary-random-calibration/run_production.py --output binary-random-calibration/results/local-full
# Full 32,000-dataset run; use a new/empty output directory.
binary-random-calibration/.venv/bin/python binary-random-calibration/run_production.py --execute --output binary-random-calibration/results/local-full
# Small feasibility run with the same sampling budget.
binary-random-calibration/.venv/bin/python binary-random-calibration/run_pilot.py --execute-pilot --reps 2 --output binary-random-calibration/pilot-results/local
```

Defaults: two dataset workers; four chains per fit; 1,000 warmup and 3,000 retained
iterations per chain; adaptation target .9; E1/E2 use 1,500 bootstrap draws and E3
uses 4,000 component draws. No changes to the scientific likelihood or estimators
were made during relocation. `--resume` applies only to a new run's intact local
checkpoint directory and unchanged code/environment. Failed/flagged fits are saved,
not silently replaced.

## Checks and summaries

```sh
binary-random-calibration/.venv/bin/python -m unittest discover -s binary-random-calibration -p 'test_*.py'
binary-random-calibration/.venv/bin/python binary-random-calibration/audit_production.py
binary-random-calibration/.venv/bin/python binary-random-calibration/check_clipping.py
```

The audit verifies all artifact/source hashes, replays every count draw and
recomputes summaries. It writes `publication_audit.json` and
`verified_paired_mse_comparisons.csv`, leaving the original audit and summaries
intact. The original source/checkpoint audit is preserved separately. Optional
`--output PATH` selects another completed run. `production_report.py PATH` can
regenerate aggregate CSVs and a text summary from `.csv` or `.csv.gz` files.
