# Added multiclass estimators

MLE, raw PPI and complete-case (`Labels`) estimation for same-population random
calibration. The dimension-independent formulas in `run_experiment.py` are also
used by the sibling binary experiment. Existing E0-E3, count generation,
bootstrap policy and seed streams are reused directly from
`../scripts/prevalence_k5_parallel.py`; that existing repository file is unchanged.

## Files

- `run_experiment.py`: MLE/PPI formulas, plug-in covariance, Wald intervals,
  complete-case labels with Clopper-Pearson intervals, plus the original
  preliminary two-scenario runner (`N=1500`, `m=750`).
- `run_aggregated.py`: standalone four-setting runner for both balanced/good and
  skewed/good scenarios, and within-replication aggregate performance metrics.
- `test_estimators.py`: likelihood optimum, independent delta-method covariance,
  raw-PPI residual identity, empty-column behavior and random-count generation.
- `test_aggregation.py`: vector errors and dependence-aware coverage aggregation.
- `requirements.txt`: versions used by these estimators.

The four-setting runner uses class-prevalence vectors `(0.2,0.2,0.2,0.2,0.2)` and
`(0.5,0.2,0.15,0.1,0.05)`, with confusion-matrix diagonal .85 and off-diagonal
.0375. The calibration totals are 1,000 or 500 and target totals 5,000 or 500.
The historical index is `ncal=m/5`; calibration class counts are random.
E2's anchor has diagonal .95/off-diagonal .0125 and row strength 20.

The runner defaults to 2,000 replications per scenario/setting. All seven methods
share each dataset. E4/E5 are not refit in this added multiclass runner; their
original Stan workflow remains in the existing repository. No manuscript,
extracted tables, historical baseline numbers or previous local runs are needed.
Compared with the original local aggregate script, the packaged entry point
regenerates both scenarios directly instead of requiring an earlier balanced run.

## Run from the repository root

Use Python 3.11 and install `multiclass-added-estimators/requirements.txt` into a
virtual environment (the binary folder's environment also works).

```sh
python -m unittest discover -s multiclass-added-estimators -p 'test_*.py'
# A quick 16-dataset check (two replications in each of eight cells).
python multiclass-added-estimators/run_aggregated.py --reps 2 --output multiclass-added-estimators/results/local-check
# Full comparison: 16,000 datasets.
python multiclass-added-estimators/run_aggregated.py --output multiclass-added-estimators/results/local-full
```

Outputs include counts/seeds, all classwise estimates/intervals, run provenance,
and `aggregate_summary.csv`. Vector RMSE is `sqrt(mean(sum(error**2)))`; L1 is
`mean(sum(abs(error)))`. Coverage/width average over classes within each replicate,
and coverage Monte Carlo errors use those replicate-level averages. MLE and raw
PPI Wald intervals are untruncated. A calibration-empty predicted class with
positive target mass makes the MLE nonunique; it is returned as unavailable,
without smoothing or replacing the dataset.
