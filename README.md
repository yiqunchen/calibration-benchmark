# Calibration Benchmark

Reproducible simulation code for estimating binary prevalence from predicted
labels when classifier sensitivity and false-positive rate are estimated in a
separate calibration sample. All data are simulated.

## Repository contents

- `notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb`: canonical E0--E7
  simulation, structural checks, and E6/E7 collapsed independence
  Metropolis--Hastings (CIMH) diagnostics.
- `notebooks/e3_bootstrap_asymptotic_validation.ipynb`: separate validation of
  the E3 projected bootstrap interval against the projected
  asymptotic interval.
- `scripts/build_representative_cell_deliverables.py`: creates the
  cell-specific CSV summaries used for the main E0--E7 comparison.
- `results/prevalence_binary_e0_e7_cimh_v2/analysis_full/notebook_addition_full_results.py`:
  creates the four annotated representative-cell figures from the full-run
  replicate results.
- `results/`: committed run configurations, cell-level diagnostics, and small
  result summaries from full mode.
- `figures/`: committed PNG figures from full mode. Reproducible PDF duplicates
  remain local and are ignored by Git.
- `requirements.txt`: pinned Python package versions used for the reported
  runs.

Large replicate-level CSV files are reproducible from the notebooks and are
excluded from Git because one output exceeds GitHub's ordinary 100 MiB
single-file limit.

## Simulation design

The production seed is `2026`. The main full run contains 36 simulation cells:
four scenarios, three target-sample sizes, and three calibration-sample sizes.
Each cell contains 2,000 independent Monte Carlo replications.

| Scenario | True prevalence $\pi$ | False-positive rate $f$ | True-positive rate $t$ | Interpretation |
|---|---:|---:|---:|---|
| B1 | 0.20 | 0.10 | 0.70 | Baseline |
| B2 | 0.01 | 0.10 | 0.70 | Rare prevalence |
| B3 | 0.20 | 0.40 | 0.70 | Higher false-positive rate |
| B4 | 0.20 | 0.10 | 0.40 | Lower true-positive rate |

The full design uses

```text
N    = 500, 1500, 5000
ncal = 100, 150, 200
```

Complete settings are recorded in the first configuration cell of the
canonical notebook and in
`results/prevalence_binary_e0_e7_cimh_v2/run_config.json`.

## Methods

`E1/E2` is treated as one method throughout the code and reported results.

| Label | Method |
|---|---|
| E0 | Classify-and-count point estimator; no interval |
| E1/E2 | Raw corrected-count point estimator with Delta-method Wald interval |
| E3 | Projected corrected-count point estimator with projected parametric-bootstrap interval |
| E4 | Matched-shrinkage corrected-count method |
| E5 | Independent component beta-moment projection |
| E6 | Weak-prior full Bayesian likelihood posterior |
| E7 | Shrinkage full Bayesian likelihood posterior |

## Representative-cell reporting

Bias, RMSE, empirical coverage, and mean interval width are calculated from the
2,000 replications in each fixed `scenario x N x ncal x method` cell in the E0-E7 analysis.

Four pre-specified conditions are displayed in the main comparison:

| Condition | $N$ | $n_{\mathrm{cal}}$ | Role |
|---|---:|---:|---|
| Sufficient | 5000 | 200 | Large-sample reference |
| Calibration-limited | 5000 | 100 | Large target sample with limited calibration data |
| Target-limited | 500 | 200 | Limited target sample with relatively ample calibration data |
| Middle | 1500 | 150 | Intermediate values of both sample sizes |

The pointwise Monte Carlo reference band for nominal 95% coverage with 2,000
replications is `[0.9404, 0.9596]`. E0 is evaluated only for point estimation;
its missing interval is never interpreted as zero coverage.

## E6/E7 sampler diagnostics

E6 and E7 use one retained CIMH chain per Monte Carlo replication. The
pre-specified budgets are:

- B2: 13,000 iterations, 1,000 burn-in iterations, and 12,000 retained draws;
- B1, B3, and B4: 4,000 iterations, 1,000 burn-in iterations, and 3,000
  retained draws;
- `thin = 1` in every scenario.

The descriptive diagnostic screen requires finite diagnostics together with

```text
split_half_rhat < 1.01
ess_mean        > 400
ess_0_025       > 400
ess_0_975       > 400
```

Because each replication uses one chain, split-half Rhat is a descriptive
early-versus-late chain check rather than an independently initialized
multi-chain convergence diagnostic. Diagnostic flags are reported separately
and are not used to remove replications from the primary point- or
interval-performance results.

## Environment setup

The reported results were produced with Python 3.8.20. From PowerShell:

```powershell
git clone https://github.com/yiqunchen/calibration-benchmark.git
cd calibration-benchmark
conda create -n calibration-benchmark python=3.8.20 -y
conda activate calibration-benchmark
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force executed | Out-Null
```

## Quick smoke test

Quick mode checks installation, all four scenarios, every E0--E7 code path,
structural assertions, CSV writing, and figure generation. It uses reduced
Monte Carlo and sampler budgets and must not be used for scientific
interpretation or compared with the committed full-mode summaries.

Run both notebooks from the repository root:

```powershell
$env:CALIBRATION_BENCHMARK_MODE = "quick"
python -m jupyter nbconvert --to notebook --execute notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb --output-dir executed --ExecutePreprocessor.timeout=-1
python -m jupyter nbconvert --to notebook --execute notebooks/e3_bootstrap_asymptotic_validation.ipynb --output-dir executed --ExecutePreprocessor.timeout=-1
Remove-Item Env:CALIBRATION_BENCHMARK_MODE
```

Quick outputs are written to `results/quick/` and `figures/quick/`. These
directories and the executed notebook copies are intentionally ignored by Git.

## Full reproduction

Full mode is the default. It is set explicitly below to record the intended
mode unambiguously:

```powershell
$env:CALIBRATION_BENCHMARK_MODE = "full"
python -m jupyter nbconvert --to notebook --execute notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb --output-dir executed --ExecutePreprocessor.timeout=-1
python -m jupyter nbconvert --to notebook --execute notebooks/e3_bootstrap_asymptotic_validation.ipynb --output-dir executed --ExecutePreprocessor.timeout=-1
Remove-Item Env:CALIBRATION_BENCHMARK_MODE
```

In the recorded run, the main E0--E7 notebook took approximately 41.1 minutes
and the E3 validation notebook approximately 41.5 seconds. Runtime is
hardware-dependent. The main notebook writes large replicate-level outputs, so
ensure that at least 300 MB of free disk space is available.

After the main full run has created `replicate_results.csv`, generate the
representative-cell summaries and figures from the repository root:

```powershell
python scripts/build_representative_cell_deliverables.py
python results/prevalence_binary_e0_e7_cimh_v2/analysis_full/notebook_addition_full_results.py
```

## Output mapping

| Result or figure | Generated by | Output |
|---|---|---|
| E0--E7 replicate estimates | Main E0--E7 notebook | `results/prevalence_binary_e0_e7_cimh_v2/replicate_results.csv` (generated, not committed) |
| E6/E7 replicate diagnostics | Main E0--E7 notebook | `results/prevalence_binary_e0_e7_cimh_v2/cimh_replicate_diagnostics.csv` (generated, not committed) |
| E6/E7 cell diagnostics | Main E0--E7 notebook | `results/prevalence_binary_e0_e7_cimh_v2/cimh_cell_diagnostics.csv` |
| Full experiment settings | Main E0--E7 notebook | `results/prevalence_binary_e0_e7_cimh_v2/run_config.json` |
| Representative cell metrics | Representative deliverables script | `results/prevalence_binary_e0_e7_cimh_v2/analysis_full/representative_cell_metrics.csv` |
| Pre-specified method comparisons | Representative deliverables script | `results/prevalence_binary_e0_e7_cimh_v2/analysis_full/representative_pairwise_comparisons.csv` |
| Representative E6/E7 diagnostics | Representative deliverables script | `results/prevalence_binary_e0_e7_cimh_v2/analysis_full/representative_cimh_diagnostics.csv` |
| B1--B4 annotated metric figures | Representative plotting script | `figures/prevalence_binary_e0_e7_cimh_v2/representative_cell_metrics_B1.png` through `representative_cell_metrics_B4.png` |
| E3 comparison summary | E3 validation notebook | `results/e3_bootstrap_asymptotic_mc_summary.csv` |
| E3 paired differences | E3 validation notebook | `results/e3_bootstrap_asymptotic_mc_cell_differences.csv` |
| E3 coverage comparison | E3 validation notebook | `figures/e3_bootstrap_asymptotic_mc_coverage.png` |
| E3 mean interval width | E3 validation notebook | `figures/e3_bootstrap_asymptotic_mc_width.png` |

## Reproducibility notes

- Run notebooks and scripts from the repository root unless stated otherwise.
- The random seed and independent random streams are fixed in the notebooks.
- Full and quick outputs use separate directories, so a smoke test cannot
  overwrite committed full-mode reference results.
- The notebooks contain structural and numerical assertions that must pass
  before final outputs are saved.
- Interval width is calculated only when an interval is finite and valid.
- Replicate-level outputs, quick-test outputs, executed notebook copies, and
  reproducible PDF duplicates are intentionally excluded from ordinary Git.
