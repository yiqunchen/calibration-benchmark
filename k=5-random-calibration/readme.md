# K = 5: random-calibration simulations

Two standalone scripts compare nine prevalence-estimation methods with an
independent, randomly sampled calibration set. Both generate all inputs
internally and embed their Stan models; no notebook, external dataset, or other
project Python module is required.

| Script | Calibration design | Default replications per setting |
|---|---|---:|
| [`multi_matched.py`](multi_matched.py) | Calibration and target populations have the same prevalence, rho = pi | 1000 |
| [`multi_class_transfer.py`](multi_class_transfer.py) | Label shift: calibration prevalence rho differs from target prevalence pi; the class-conditional prediction matrix is shared | 1000 |

## Data-generating design

Let `M[i, j] = P(predicted class = j | true class = i)`. For each dataset,
the scripts independently draw:

```text
V ~ Multinomial(N, M.T @ pi)
vec(C) ~ Multinomial(m, vec(rho[:, None] * M))
```

`V` contains target predicted-label counts, and `C` is the calibration table
with true classes in rows and predicted classes in columns. Only the total
calibration size `m` is fixed. Calibration true-class counts are random, and
empty rows are not filled by additional sampling.

Both scripts use the five `(N, m)` settings:

```text
(5000, 1000), (5000, 500), (5000, 100), (500, 500), (500, 1000)
```

The target-prevalence vectors used by the matched script are:

| Name | pi |
|---|---|
| balanced | (0.20, 0.20, 0.20, 0.20, 0.20) |
| skewed | (0.50, 0.20, 0.15, 0.10, 0.05) |
| sparse | (0.80, 0.08, 0.05, 0.04, 0.03) |

The matched script includes seven scenarios: `balanced_good`, `skewed_good`,
`sparse_good`, `skewed_weak`, `sparse_weak`, `skewed_asymmetric`, and
`sparse_asymmetric`. It uses `rho = pi` in each scenario.

The transfer script uses target `pi = sparse` and calibration
`rho = (0.50, 0.20, 0.15, 0.10, 0.05)`. Its three scenarios are
`sparse_and_skewed_good`, `sparse_and_skewed_weak`, and
`sparse_and_skewed_asymmetric`.

For the `good` matrix, diagonal entries are `0.85` and off-diagonal entries
are `0.0375`. For `weak`, they are `0.45` and `0.1375`. The asymmetric matrix is:

```text
0.85  0.06  0.04  0.03  0.02
0.12  0.65  0.15  0.05  0.03
0.08  0.20  0.55  0.12  0.05
0.10  0.05  0.15  0.45  0.25
0.15  0.05  0.10  0.30  0.40
```

## Methods and acceptance rules

The CSV method names, in order, are `CC`, `CCC`, `Shrinkage-CCC`, `BMP`,
`Bayes`, `Shrinkage-Bayes`, `MLE`, `PPI`, and `Labels`.

- **CC:** target predicted-label proportions, with marginal Clopper-Pearson
  intervals. This baseline estimates predicted prevalence `q`.
- **CCC / Shrinkage-CCC:** simplex-constrained least-squares correction, with
  minimum-norm tie-breaking at the fitted prediction distribution. Empty
  empirical calibration rows are uniform. Shrinkage-CCC adds fixed
  pseudocounts once per fit: prior row strength 20, diagonal anchor 0.95,
  and off-diagonal anchor 0.0125.
- **BMP:** Dirichlet draws for the target predicted distribution and calibration
  matrix, followed by the same constrained correction. Point estimates are
  the mean of all successful corrected draws; intervals are their marginal
  2.5% and 97.5% quantiles.
- **Bayes / Shrinkage-Bayes:** posterior means and equal-tailed 95% intervals.
  Both use a uniform Dirichlet prior for target prevalence. Matrix priors are
  elementwise ones for Bayes and the fixed shrinkage pseudocounts above for
  Shrinkage-Bayes. The matched likelihood includes calibration row totals as
  information about `pi`; the transfer likelihood does not include that term.
- **MLE:** the matched script uses the closed-form pooled estimator, with
  uniform reverse-probability columns when a calibration prediction column
  is empty. The transfer script jointly fits `pi` and `M` under the label-shift
  likelihood and uses minimum-prevalence-norm tie-breaking. Its non-saturated
  multistart optimizer is a numerical procedure, not a proof of global
  optimality. Both use percentile-bootstrap intervals.
- **PPI:** the raw, unprojected estimate `V/N + calibration_truth -
  calibration_prediction`, with a plug-in Wald interval. The transfer script
  retains this baseline formula; it does not introduce a label-shift-specific
  PPI correction.
- **Labels:** calibration true-class proportions, with marginal
  Clopper-Pearson intervals. In transfer scenarios this estimates `rho`.

The following acceptance rules apply to both scripts:

| Component | Attempts | Acceptance and summary |
|---|---:|---|
| CCC / Shrinkage-CCC / MLE bootstrap | 1500 paired target/calibration resamples | Attempt all draws; accept the interval if **at least 1200** fits succeed, using **all** successful fits |
| BMP | 4000 component draws | Attempt all draws; accept only if **more than 3000** corrections succeed, using **all** successes |
| Bayes / Shrinkage-Bayes | 4 chains, each with 2000 warmup and 4000 retained draws | Every prevalence component must have rank-normalized R-hat **< 1.01** and bulk ESS **>= 400** |

Failed draws are neither replaced nor redrawn. An insufficient bootstrap count
retains the original CCC/S-CCC/MLE point estimate but makes its interval
unavailable. An insufficient BMP count makes both its point estimate and
interval unavailable. A failed Bayesian diagnostic makes the entire method
result unavailable; a failure in one method does not invalidate other methods.
Sampling warnings are printed separately.

`adapt_delta` is `0.9` for Bayes and `0.99` for Shrinkage-Bayes; maximum tree
depth is 10. Chains run sequentially within each dataset. The matched runner
uses 4 worker threads; the transfer runner defaults to 4 worker processes.

The transfer script requires interval endpoints to lie in `[0, 1]`; invalid
intervals are stored as missing, while raw point estimates are retained. The
matched script retains finite, ordered raw Wald intervals without truncation.

## Environment

The scripts were imported and checked in this local environment:

```text
Python 3.8.20
NumPy 1.22.4
SciPy 1.10.1
CmdStanPy 1.2.5
ArviZ 0.15.1
xarray 2023.1.0
pandas 2.0.3 (dependency of the analysis libraries)
```

For an existing Python environment, install the corresponding packages:

```bash
python -m pip install numpy==1.22.4 scipy==1.10.1 cmdstanpy==1.2.5 arviz==0.15.1 xarray==2023.1.0 pandas==2.0.3
```

A working CmdStan installation and C++ build toolchain are also required.
The scripts honor `CMDSTAN` and check the active environment's
`Library/bin/cmdstan` or `bin/cmdstan` location. With an already configured
toolchain, CmdStanPy can install CmdStan using:

```bash
python -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.35.0')"
```

This installation command was not executed as part of preparing this folder.

## Running

Run commands from this folder:

```bash
cd "k=5-random-calibration"
```

Matched simulation:

```bash
python multi_matched.py
```

`multi_matched.py` has no command-line options. Edit its top-level `N_REPS`
and `WORKERS` settings to change its budget. Its defaults run
`7 scenarios * 5 sample sizes * 1000 replications = 35000 datasets`.

Transfer simulation, full replication count:

```bash
python multi_class_transfer.py --reps 1000 --workers 4 --output results/transfer_run_001
```

This runs `3 scenarios * 5 sample sizes * 1000 replications = 15000 datasets`.
Running the transfer script without arguments uses **1000 replications** per
setting. It supports only `--reps`, `--rep-start`, `--workers`, and
`--output` in addition to `--help`.

To run one transfer replication per setting:

```bash
python multi_class_transfer.py --reps 1 --workers 1 --output results/transfer_check_001
```

This still runs all 15 scenario/sample-size cells with the full bootstrap and
MCMC budgets. For a reduced matched run, edit `N_REPS = 1` and optionally
`WORKERS = 1` before running; this still covers all 35 cells.

To partition a transfer run, use nonoverlapping global replication ranges and
a distinct output directory for each task, for example:

```bash
python multi_class_transfer.py --reps 10 --rep-start 0 --workers 4 --output results/transfer_task_000
python multi_class_transfer.py --reps 10 --rep-start 10 --workers 4 --output results/transfer_task_001
```

Both scripts use `SeedSequence([2026, N, m, rep]).spawn(5)` for separate data,
bootstrap, BMP, Bayes, and Shrinkage-Bayes streams. Worker scheduling does not
enter the seed. CCC, S-CCC, and MLE share the same paired bootstrap arrays.

## Outputs and validation scope

By default, each run writes a timestamped directory beneath
`results/multi_class/` for matched or `results/multi_class_transfer/` for
transfer, relative to this folder. Each scenario has its own CSV with columns:

```text
scenario,N,m_calibration,rep,method,class,p_true,estimate,ci_low,ci_high,interval_available,failure_reason
```

There are `9 methods * 5 classes = 45 rows` per dataset. Class labels are 1 to 5.
`p_true` is target prevalence. Missing numeric values are written as `nan`;
`interval_available` and `failure_reason` identify unavailable results.
Existing transfer result CSVs are protected from overwriting. Stan source,
executables, and sampling files are temporary and are not retained as output.

During preparation, focused checks covered the 1199/1200 bootstrap boundary,
the 3000/3001 BMP boundary, use of all successful draws, failure isolation,
random-stream preservation, and output fields. The packaged scripts match
the corresponding local source files byte for byte. These checks do not
establish convergence or runtime performance for a complete simulation.
No full production simulation or real Stan sampling was run for this upload.
