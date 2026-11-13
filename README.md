# Calibration Benchmark

Simulation code for comparing prevalence estimators when a classifier's error
rates must be estimated from a labeled calibration sample. The experiments
compare correction methods, uncertainty propagation, and full Bayesian
inference. All data are simulated.

The five-class experiment uses random calibration from the same population as
the target sample, with Stan sampling for its two full Bayesian methods. Binary
CIMH experiments and earlier validation studies are also included.

## Python package

The package estimates class prevalence from classifier predictions and a labeled calibration sample. It supports binary random or fixed-quota calibration and K-class estimation under matched sampling or label shift. [Installation and examples](calibration_benchmark_package/README.md)

Binary percentile bootstrap intervals require at least 80% of the requested draws to succeed. Multiclass PPI projects both the point estimate and each bootstrap draw onto the probability simplex. The K-class walkthrough fits PPI from counts, simulates a five-class study scenario, and plots performance across replications. [Binary interval study](calibration_benchmark_package/docs/validation.md#binary-bootstrap-interval-coverage) · [K-class walkthrough](calibration_benchmark_package/examples/multiclass_usage.ipynb)

## Entry points

| File | Purpose |
|---|---|
| [notebooks/prevalence_k5_random_calibration_stan.ipynb](notebooks/prevalence_k5_random_calibration_stan.ipynb) | Five-class random-calibration simulation: settings, model, resume preview, and execution |
| [scripts/prevalence_k5_parallel.py](scripts/prevalence_k5_parallel.py) | Required E0–E5 implementation, Stan model, parallel workers, and checkpoint handling |
| [notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb](notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb) | Binary CIMH experiment; the filename retains historical method numbering |
| [notebooks/e3_bootstrap_asymptotic_validation.ipynb](notebooks/e3_bootstrap_asymptotic_validation.ipynb) | Binary comparison of projected-bootstrap and asymptotic intervals, using historical E3 terminology |
| [notebooks/shrinkage_sensitivity_e4_e7.ipynb](notebooks/shrinkage_sensitivity_e4_e7.ipynb) | Earlier binary shrinkage study; requires matching historical E0–E7 simulation inputs |
| [requirements.txt](requirements.txt) | Pinned Python dependencies for the notebook workflows |

Keep the `notebooks/` and `scripts/` directory structure when downloading the
five-class experiment. Its notebook imports the worker module and cannot run
by itself. The Stan source is embedded in that module and is written to disk
when needed.

## Environment

The recorded five-class run used Python 3.8.20, NumPy 1.22.4, pandas 2.0.3,
SciPy 1.10.1, CmdStanPy 1.2.5, and CmdStan 2.35.0. These versions identify the
reference environment; compatibility with newer versions is not assumed.

The following commands are for PowerShell, with Conda already available:

```powershell
git clone https://github.com/yiqunchen/calibration-benchmark.git
cd calibration-benchmark
conda create -n calibration-benchmark -c conda-forge python=3.8.20 cmdstan=2.35.0 -y
conda activate calibration-benchmark
python -m pip install -r requirements.txt
python -m pip install cmdstanpy==1.2.5
python -m ipykernel install --user --name calibration-benchmark --display-name "Python (calibration-benchmark)"
```

CmdStanPy is installed explicitly above because the current `requirements.txt`
does not include it. Installing CmdStan from conda-forge also supplies the build
dependencies needed to compile Stan models. See the official
[CmdStan installation guide](https://mc-stan.org/docs/cmdstan-guide/installation.html)
and [CmdStanPy installation guide](https://mc-stan.org/cmdstanpy/installation.html).

Run Jupyter from the repository root and select the **Python
(calibration-benchmark)** kernel. If using an existing CmdStan installation,
the worker module honors `CMDSTAN`; otherwise it checks the active Conda
environment and CmdStanPy's default installation location.

## Five-class experiment

### Calibration design

The data-generating parameters are

$$
K=5,\qquad p=(0.2,0.2,0.2,0.2,0.2),\qquad
M_{ii}=0.85,\qquad M_{ij}=0.0375\quad(i\ne j).
$$

Here, `M[i, j]` is the probability of predicting class `j` for an individual
whose true class is `i`. Each row sums to one, and the predicted-class
probabilities are $q=M^{\mathsf T}p$.

The target sample contains `N` predicted labels, summarized by counts `V`.
The independent calibration sample contains `m` pairs of true and predicted
labels, summarized by the table `C`. Both samples share the same `p` and `M`.

The calibration budget is `m = 5 * ncal`. The total `m` is fixed, while the true
class counts `n[i] = sum(C[i, :])` are random. In this balanced scenario, `ncal`
is the expected count per true class, not a quota enforced during sampling.

The simulation draws

$$
\operatorname{vec}(C)\sim\operatorname{Multinomial}
\left(m,\operatorname{vec}\bigl((p_iM_{ij})_{i,j}\bigr)\right),
\qquad
V\sim\operatorname{Multinomial}(N,M^{\mathsf T}p),
$$

independently. Inference treats `p` and `M` as unknown; their generating values
are not supplied to Stan as fixed parameters or symmetry constraints.

### Methods

These labels refer to the five-class notebook. Earlier binary result files may
use different numbering.

| Method | Point estimate and interval |
|---|---|
| E0 | Predicted-class proportions `V / N`, with marginal Clopper–Pearson intervals for `q` |
| E1 | Simplex-constrained least-squares correction using empirical confusion-matrix rows; random-calibration percentile bootstrap intervals |
| E2 | The same correction after shrinking each confusion-matrix row toward a reference row; shrinkage is reapplied inside every bootstrap draw |
| E3 | Independent Dirichlet draws for `q` and the rows of `M`, followed by constrained correction; draw means and marginal equal-tailed intervals |
| E4 | Full Bayesian inference with independent `Dirichlet(1, ..., 1)` priors on `p` and each row of `M`; Stan posterior means and marginal equal-tailed intervals |
| E5 | The same full likelihood and prior on `p`, with `Dirichlet(lambda * H[i, :])` priors on the rows of `M` |

For E1 and E2, bootstrap calibration tables are drawn jointly with fixed total
`m` and cell probabilities `C / m`. Their row totals vary across bootstrap
draws. An empty empirical row can make E1 unavailable; incomplete draws are
reported rather than silently dropped from an interval calculation.

E2 and E5 use `lambda = 20` and a reference matrix with diagonal `0.95` and
off-diagonal `0.0125`. Each E5 row therefore has prior concentration `19` on its
diagonal entry and `0.25` on each off-diagonal entry. This reference differs
from the data-generating matrix, whose diagonal is `0.85`.

E4 and E5 use the joint likelihood

$$
L(p,M;V,C)\propto
\prod_j\left[(M^{\mathsf T}p)_j\right]^{V_j}
\prod_i p_i^{n_i}
\prod_{i,j}M_{ij}^{C_{ij}}.
$$

The factor involving `n` uses the random calibration labels as direct evidence
about `p`. E1–E3 use calibration counts to estimate `M` or its uncertainty, but
do not incorporate this factor into full joint inference. Comparisons reflect
both the inference procedure and how calibration information is used. E3 is a
component uncertainty-propagation method, not this full joint posterior.

In this balanced, symmetric scenario, `q = p`. E0's intervals still target `q`
by construction; this equality does not hold for arbitrary scenarios.

### Simulation budgets

| Setting | Full mode | Quick mode |
|---|---:|---:|
| Target sample size `N` | 500, 1500, 5000 | 500 |
| Nominal calibration level `ncal` | 100, 150, 200 | 100 |
| Total calibration sample size `m` | 500, 750, 1000 | 500 |
| Replications per design cell | 2000 | 8 |
| E1/E2 bootstrap draws | 1500 | 100 |
| E3 component draws | 4000 | 200 |
| Stan chains per method and dataset | 1 | 1 |
| Stan warmup iterations | 1000 | 100 |
| Retained Stan iterations | 3000 | 200 |
| Thinning | 1 | 1 |
| Nominal marginal interval level | 95% | 95% |
| Master seed | 2026 | 2026 |

Full mode has 9 design cells, 18,000 simulated datasets, 36,000 Stan fits,
and 540,000 result rows: one row per dataset, method, and class.
Quick mode has 8 datasets, 16 Stan fits, and 240 result rows. It is intended
only for checking that the workflow runs.

Stan uses NUTS with `adapt_delta = 0.8`, `max_treedepth = 10`, and a diagonal
metric. `WORKERS = 4` runs up to four independent datasets concurrently; it
does not create four chains for each fit. The model executable is cached
locally after compilation.

### Run a quick check

Start Jupyter from the repository root:

```powershell
$env:CALIBRATION_BENCHMARK_MODE = "quick"
python -m jupyter lab
```

Open the five-class notebook and select the kernel created above. Before
running the cells:

1. In the settings cell, set `RESUME_FROM = None` for a fresh run. Keep
   `WORKERS = 4`, or reduce it to suit the available CPU and memory.
2. In the final execution cell, change `RUN_SIMULATION = False` to
   `RUN_SIMULATION = True`.
3. Run the notebook from the top.

The checked-in notebook has `RUN_SIMULATION = False`; executing it unchanged
prints `Simulation skipped.` and does not generate simulation results. Its
resume-preview cell still requires a working CmdStan installation.

### Run the full experiment

Start a new Jupyter session with full mode selected, then follow the same
notebook steps in a fresh kernel:

```powershell
$env:CALIBRATION_BENCHMARK_MODE = "full"
python -m jupyter lab
```

Alternatively, after saving the notebook locally with `RUN_SIMULATION = True`
and the intended `RESUME_FROM` value, execute it from PowerShell:

```powershell
$env:CALIBRATION_BENCHMARK_MODE = "full"
New-Item -ItemType Directory -Force executed | Out-Null
python -m jupyter nbconvert --to notebook --execute notebooks/prevalence_k5_random_calibration_stan.ipynb --output-dir executed --ExecutePreprocessor.kernel_name=calibration-benchmark --ExecutePreprocessor.timeout=-1
```

Full mode is a substantial computation. Runtime depends on hardware, worker
count, and posterior sampling behavior. The commands above start the actual
experiment, not just a model compilation check.

### Resume a local run

Set `RESUME_FROM = "latest"` or provide a specific run-directory path in the
settings cell. With `"latest"`, the runner selects the latest local run in the
active full/quick output directory; with no prior run, it starts fresh.

The preview checks configuration compatibility and reports how many complete
datasets can be reused. New-format checkpoint pairs are verified against
SHA-256 manifests. Resuming writes a new run directory and leaves the source
directory intact. Wait for an interrupted run to finish saving before resuming;
a source still marked `running` is rejected.

Keep the local `checkpoints/` directory if you want to resume. The current
loader reads these files directly, even when consolidated CSV files also
exist. They are ignored by Git, not unnecessary to local recovery.

### Generated files

Full runs write to `results/prevalence_k5_random_calibration_stan/<run_id>/`.
Quick runs use `results/quick/prevalence_k5_random_calibration_stan/<run_id>/`.

| File or directory | Contents |
|---|---|
| `simulated_counts.csv` | One row per dataset: `V`, `C`, actual class counts, design settings, and seeds |
| `replicate_results.csv` | Point estimates, marginal interval endpoints, method labels, and computation status |
| `run_config.json` | Settings, priors, software versions, completion status, and resume provenance |
| `k5_random_calibration.stan` | Snapshot of the Stan model used for the run |
| `checkpoints/` | Intermediate counts, estimates, and manifests used for recovery |
| `stan_work/` | Temporary Stan fit directories; individual fit directories are normally removed after use |
| `stan_draws/` | Raw Stan fit files when `KEEP_STAN_DRAWS = True`; disabled by default |

The current five-class notebook produces simulation estimates and intervals.
It does not compute aggregate bias, RMSE, coverage, interval-width summaries,
or plots. Those analysis artifacts are not part of this publication.

`status = "complete"` means all required simulation datasets were saved.
It is not a posterior convergence certificate. The default run does not retain
raw Stan draws or a separate set of sampler diagnostics for later auditing.

## Binary workflows and historical results

The binary design uses four scenarios:

| Scenario | True prevalence | False-positive rate | True-positive rate |
|---|---:|---:|---:|
| B1 | 0.20 | 0.10 | 0.70 |
| B2 | 0.01 | 0.10 | 0.70 |
| B3 | 0.20 | 0.40 | 0.70 |
| B4 | 0.20 | 0.10 | 0.40 |

Full mode uses `N = 500, 1500, 5000`, `ncal = 100, 150, 200`, and 2000
replications per cell. Calibration is stratified by true class: each of the
two classes contributes exactly `ncal` samples, for a total of `2 * ncal`.
This differs from the fixed-total, random-class-count design in the five-class
experiment.

The binary CIMH methods use 1000 burn-in iterations followed by 12,000 retained
draws for B2 and 3000 retained draws for B1/B3/B4, with one chain and `thin = 1`.
Single-chain split-Rhat and ESS summaries are descriptive diagnostics, not
proof of convergence from independently initialized chains.

To execute a binary quick check from the repository root:

```powershell
$env:CALIBRATION_BENCHMARK_MODE = "quick"
New-Item -ItemType Directory -Force executed | Out-Null
python -m jupyter nbconvert --to notebook --execute notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb --output-dir executed --ExecutePreprocessor.kernel_name=calibration-benchmark --ExecutePreprocessor.timeout=-1
```

The standalone bootstrap/asymptotic comparison can be run in the same mode:

```powershell
python -m jupyter nbconvert --to notebook --execute notebooks/e3_bootstrap_asymptotic_validation.ipynb --output-dir executed --ExecutePreprocessor.kernel_name=calibration-benchmark --ExecutePreprocessor.timeout=-1
```

Binary method numbering has changed across revisions. Read `METHOD_LABELS`
and the configured output directory in the notebook revision being executed.
The historical `e0_e7` filename alone does not identify the current method set.
Archived summaries under `results/prevalence_binary_e0_e7_cimh_v2/` use the
earlier E0–E7 definitions and must not be relabeled as five-class results.

The historical shrinkage notebook compares `lambda = 5, 20, 50` and reads
`replicate_results.csv` and `run_config.json` from that older binary output
directory. Reproduce those inputs with the matching binary revision before
running the sensitivity notebook. A five-class run, or a revised binary run
that writes to an E0–E5 directory, does not supply those inputs.

## Repository contents versus local outputs

The five-class source consists of its notebook and worker module, together
with this README, the dependency instructions, and `.gitignore`. Existing small
binary summaries and figures retain their original experiment context.

Large replicate-level results, recovery checkpoints, Stan working files, Python
caches, executed notebook copies, and five-class analysis outputs are excluded
from ordinary Git tracking. Local generated files can be useful without being
part of the published source. In particular, preserve checkpoint files needed
for a future resume.

Seeds and sampling budgets are explicit in the code and saved run configuration.
Exact floating-point agreement across operating systems, compilers, and package
versions is not guaranteed. Compare results using the matching experiment,
method definitions, sampling design, and software environment.
