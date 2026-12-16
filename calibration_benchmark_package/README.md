# Calibration Benchmark

An installable Python package for binary prevalence estimation with random or stratified calibration sampling, and for K-class prevalence estimation under matched sampling or label shift. Both APIs use `estimate_prevalence()` to select a method. The method calculations are done in private helper functions.

For binary random calibration, the package assumes independent calibration and target samples from the same population, with a fixed classifier, common class prevalence, common class-conditional error rates, and error-free calibration labels. Calibration has a fixed total size and random class counts. The observed proportions may differ because of sampling variation. Stratified calibration conditions on fixed class counts and shares the classifier error rates with the target.

For K-class data, matched sampling assumes common class prevalence and a common confusion matrix. Under label shift, prevalence may differ between calibration and target populations while the class-conditional prediction probabilities stay the same.

## Install

Requires Python 3.10 or newer. From the repository root, create a virtual environment and install the package.

```bash
python -m venv .venv
source .venv/bin/activate             # macOS/Linux
cd calibration_benchmark_package
python -m pip install -e ".[dev]"
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead. All commands below run from `calibration_benchmark_package/`, unless stated otherwise. The Python import name is `calibration_benchmark` and the distribution name is `calibration-benchmark`.

For use without development tools, run `python -m pip install .`. For plots add `[plot]`, or for JupyterLab add `[notebook]`.

Bayesian fits use Stan by default for binary random calibration and for both K-class population settings. The package includes CmdStanPy. To install the CmdStan version used in validation, use a working C++ toolchain and run the following commands.

```bash
python -m cmdstanpy.install_cmdstan --version 2.35.0
python -c "import cmdstanpy; print(cmdstanpy.cmdstan_path())"
```

If CmdStan is already installed, you can point `CMDSTAN` to its installation directory.

## Estimate from counts

```python
from calibration_benchmark import estimate_prevalence

result = estimate_prevalence(
    target_counts=[700, 300],                 # predicted [negative, positive]
    calibration_counts=[[360, 50], [25, 65]], # [[TN, FP], [FN, TP]]
    method="mle",
)
print(result.estimate)                         # 0.20334650856389985
print(result.ci_lower, result.ci_upper)
print(result.status, result.diagnostics)
```

Every binary method returns a `BinaryResult` with a scalar estimate for class 1, interval endpoints, estimand, method, source label, confidence level, settings, status, and diagnostics. `result.to_dict()` returns an independent record. `interval=None` suppresses interval output. Failed calculations return explicit statuses and NaNs. Malformed input raises an exception. A flagged binary Bayesian result retains its estimates for inspection.

| `method` | Point estimate | Default interval |
|---|---|---|
| `classify_count` | Target predicted-positive fraction q | Clopper–Pearson for q |
| `corrected_count` | Raw misclassification correction | Untruncated delta-Wald |
| `constrained_bootstrap` (default) | Correction projected onto [0, 1] | Design-specific percentile bootstrap |
| `shrinkage_bootstrap` | Projected correction using pseudocount rows | Design-specific percentile bootstrap |
| `moment_propagation` | Mean of projected independent component draws | Component equal-tail interval |
| `bayes_weak` | Posterior mean under the selected calibration design | Equal-tail credible interval |
| `bayes_shrinkage` | Posterior mean with confusion-matrix shrinkage | Equal-tail credible interval |
| `mle` | Matched-prevalence maximum likelihood | Untruncated Wald |
| `ppi` | Raw prediction-powered estimate | Untruncated Wald |
| `labels` | Calibration true-class-1 fraction | Clopper–Pearson |

`labels` is the complete-case baseline `(FN + TP) / m`, where `m` is the total calibration size. It uses only calibration true labels. The binary methods `mle`, `ppi`, and `labels` require random calibration. All binary methods except `classify_count` target true prevalence pi. `classify_count` targets the classifier's predicted-positive fraction, which can differ from true prevalence.

```python
bootstrap = estimate_prevalence([700, 300], [[360, 50], [25, 65]],
                     method="constrained_bootstrap", n_bootstrap=1500, rng=2026)
bayes = estimate_prevalence([700, 300], [[360, 50], [25, 65]], method="bayes_weak",
                 iterations=4000, burn_in=1000, chains=4, rng=2026)
```

`iterations` includes burn-in. Binary random calibration defaults to four Stan chains with 3,000 retained draws each. Stratified calibration defaults to a one-chain CIMH sampler. Integer seeds make calls repeatable within a fixed software environment.

For binary percentile bootstrap intervals, at least 80% of the requested draws must be usable (1,200 of 1,500 by default). Below that threshold, the result retains the point estimate, returns NaN bounds, and reports `bootstrap_incomplete`. To reproduce the original rules, use `bootstrap_invalid="fail"` to require every draw or `"omit"` to use any finite draws. [Binary methods](docs/methods.md) · [Coverage study](docs/validation.md#binary-bootstrap-interval-coverage)

### K-class counts

Keep the same class order in the target vector and along both axes of the calibration table. As in the binary example, rows are true classes and columns are predicted classes.

```python
from calibration_benchmark.multiclass import estimate_prevalence as estimate_multiclass

fit = estimate_multiclass(
    target_counts=[49, 33, 18],
    calibration_counts=[[32, 3, 1], [4, 19, 2], [2, 2, 11]],
    population="matched", method="ppi", rng=2026,
)
for label, estimate, low, high in zip(fit.classes, fit.estimate, fit.ci_lower, fit.ci_upper):
    print(label, estimate, low, high)
print(fit.status)
```

A `MulticlassResult` holds one estimate and one marginal interval per class. The multiclass API infers the number of classes from the target vector. For `ppi`, it projects the corrected prevalence vector onto the probability simplex, so the estimates are nonnegative and sum to one. It repeats the projection for each paired bootstrap draw before taking classwise percentiles. Use `population="label_shift"` when prevalence can differ between calibration and target. In that setting, PPI is a comparison baseline. [K-class methods](docs/multiclass.md)

For two classes, supply `[negative, positive]` and `[[TN, FP], [FN, TP]]` in the same order as the binary example. Read `fit.estimate[1]` for the positive-class fraction. The [two-class walkthrough](examples/binary_with_multiclass.ipynb) compares point estimates and intervals from both APIs on the same counts.

For K=5 and K=20, CCC and shrinkage-CCC each attempt all 1,500 bootstrap fits by default. With at least 1,200 successes, all successful fits contribute to the percentiles. Otherwise the method retains a valid point estimate and marks the interval unavailable.

Matched MLE uses a closed-form solution at every class count. Under label shift, MLE first checks for an exact fit and otherwise uses multistart SLSQP by default. For K=20 label shift, set `mle_solver="newton"` explicitly to use Newton for the point estimate and bootstrap refits. If Newton cannot certify a solution, the package warns and tries SLSQP on the same counts. [MLE solver policy](docs/multiclass.md#mle-solver-policy)

## Stratified calibration and Stan backend

```python
stratified = estimate_prevalence(
    [700, 300], [[90, 10], [30, 70]],
    calibration_design="stratified", method="constrained_bootstrap", rng=2026,
)
# Each calibration row total is fixed during stratified resampling.

# To retain the Stan chain files for a binary random-calibration fit:
# stan = estimate_prevalence(
#     [700, 300], [[360, 50], [25, 65]], method="bayes_weak",
#     bayes_backend="stan", stan_directory="output/stan", rng=2026,
# )
```

For binary fits, the default `bayes_backend="auto"` selects Stan for random calibration and CIMH for stratified calibration. Use `bayes_backend="gibbs"` to select the Gibbs sampler for random calibration. By default, Stan caches the compiled model and uses temporary files for sampling. Pass `stan_directory` to keep the chain CSVs.

Inspect `status` and `diagnostics` when using Bayesian results. For K-class Stan fits, each prevalence component must pass the R-hat and bulk effective sample size checks for the fit to report estimates and intervals. [Stan validation](docs/validation.md)

## Simulate, evaluate, and plot

```python
from calibration_benchmark.simulation import run_binary_benchmark
from calibration_benchmark.evaluation import summarize_performance
from calibration_benchmark.plotting import plot_coverage_width

study = run_binary_benchmark(
    scenarios={"example": {"pi": .2, "f": .15, "t": .85}},
    n_target=500, n_calibration=200, n_reps=20, seed=2026,
    methods=("mle", "ppi", "labels", "constrained_bootstrap"),
    method_options={"constrained_bootstrap": {"n_bootstrap": 200}},
)
summary = summarize_performance(study.replicates)
fig = plot_coverage_width(summary)
```

The binary simulation above generates random-calibration data. Stratified estimation accepts supplied fixed-quota counts.

Twenty replicates and 200 bootstrap draws illustrate the API. The summaries report numeric availability, diagnostic flags, and both conditional and unconditional coverage. They evaluate each result against its declared estimand. Plot helpers return Matplotlib figures. Save them explicitly with `fig.savefig(...)`. `save_benchmark()` exports new benchmark results and metadata.

The binary walkthrough covers estimation, diagnostics, simulation, evaluation, plots, export, and stratified counts. The original CI example compares bootstrap and asymptotic intervals. [Binary walkthrough](examples/binary_usage.ipynb) · [Bootstrap versus asymptotic CI example](examples/bootstrap_vs_asymptotic.ipynb)

The K=5 simulation module includes seven matched scenarios, three label-shift scenarios, and five sample-size pairs from the study. Each method sees the same simulated counts. The performance plot shows L1 error, marginal coverage, and mean interval width using the same replications as the summary.

```python
from calibration_benchmark.multiclass_simulation import (
    k5_reference_scenarios, run_multiclass_benchmark, summarize_multiclass,
)
from calibration_benchmark.multiclass_plotting import plot_multiclass_performance

study = run_multiclass_benchmark(
    **k5_reference_scenarios()["skewed_good"],
    n_target=500, n_calibration=500, n_reps=20, seed=2026,
    methods=["labels", "ppi"], method_options={"ppi": {"n_bootstrap": 200}},
)
summary = summarize_multiclass(study)
fig = plot_multiclass_performance(study)
```

For one fitted dataset, `plot_multiclass_estimate(fit)` in the same plotting module shows the estimate and available interval for each class. [K-class walkthrough](examples/multiclass_usage.ipynb) · [Simulation and plotting guide](docs/multiclass.md#simulation)

The K=20 presets use the bundled confusion matrix and supply matched and label-shift scenarios. The preset leaves the MLE solver choice to the caller. This example uses eight bootstrap draws for a short demonstration.

```python
from calibration_benchmark.multiclass_simulation import k20_reference_scenarios

shifted = run_multiclass_benchmark(
    **k20_reference_scenarios()["label_shift"],
    n_target=20000, n_calibration=1000, n_reps=1, seed=2026,
    methods=["mle"],
    method_options={"mle": {"mle_solver": "newton", "n_bootstrap": 8}},
)
print(summarize_multiclass(shifted))
```

The [K=20 walkthrough](examples/k20_usage.ipynb) covers both sampling designs. The [K=20 guide](docs/k20.md) lists the full study settings and numerical checks. The [study comparison](docs/multiclass.md#study-comparison) explains how to compare K=5 and K=20 results.

To reproduce an archived result, use `calibration_benchmark.reproduction` to verify files, execute the source notebook, and compare tables by row key. The binary walkthrough uses the full research checkout. The CI walkthrough uses the bundled reference files. [Reproduce the binary example](examples/reproduce_binary.ipynb) · [Reproduce the CI example](examples/reproduce_bootstrap_ci.ipynb) · [Reproduction guide](docs/reproduction.md)

## Layout

```text
src/calibration_benchmark/
    __init__.py               public binary estimate_prevalence(), result classes, version
    binary.py                 binary dispatcher and private method calculations
    _bayes.py                 matched-likelihood Gibbs sampler and diagnostics
    _stan.py                  binary random-calibration Stan backend and diagnostics
    _cimh.py                  stratified Bayesian sampler and diagnostics
    _historical_binary.py     historical stratified calculations
    historical.py             original binary notebook runners and summaries
    multiclass.py             K-class estimate_prevalence() for matched and label-shift fits
    _multiclass_numerics.py   K-class corrections, likelihood and interval calculations
    _multiclass_shift.py      label-shift likelihood fitting and constrained optimization
    _multiclass_newton.py     Newton solver for 20-class label-shift MLE
    _multiclass_stan.py       K-class Stan models and diagnostics
    multiclass_simulation.py  K=5 and K=20 scenarios, K-class benchmark runner and summaries
    data/k20/                 confusion matrix and simulation settings
    multiclass_plotting.py    class estimates and simulation performance figures
    _result.py                BinaryResult, MulticlassResult, BenchmarkResult
    _utils.py                 shared validation and numeric helpers
    simulation.py             binary random sampling, benchmark runner and exports
    evaluation.py             binary performance and paired comparisons
    plotting.py               figure-returning helpers
    _repository_plots.py      figures from the original binary studies
    reproduction.py           file checks, notebook execution and table comparisons
examples/
    binary_usage.ipynb
    multiclass_usage.ipynb
    binary_with_multiclass.ipynb
    k20_usage.ipynb
    bootstrap_vs_asymptotic.ipynb
    bootstrap_vs_asymptotic/reference/
    reproduce_binary.ipynb
    reproduce_bootstrap_ci.ipynb
docs/                         methods, reproduction and validation guides
tests/
validation/                   K=5 and K=20 comparison scripts
ci/package.yml                package test and build workflow
requirements-reproduction.txt pinned dependencies for archived runs
MANIFEST.in
pyproject.toml
README.md
```
