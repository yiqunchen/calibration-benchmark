# Calibration Benchmark

An installable Python package for binary prevalence estimation with random or stratified calibration sampling. Use one public function, `estimate_prevalence()`, to select a method; the method calculations are done in private helper functions. Version 0.1 is a first implementation for review and testing.


For random calibration, this release assumes independent calibration and target samples from the same population, with a fixed classifier, common class prevalence, common class-conditional error rates, and error-free calibration labels. Calibration has a fixed total size and random class counts. The observed proportions may differ because of sampling variation. Stratified calibration conditions on fixed class counts and shares the classifier error rates with the target. Classifier training, distribution shift, and multiclass estimation are not implemented.


## Install

Requires Python 3.10 or newer. From the directory containing this folder:

```bash
cd calibration_benchmark_package
python -m venv .venv
source .venv/bin/activate             # macOS/Linux
python -m pip install -e ".[dev]"
```

In Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead. All commands below run from `calibration_benchmark_package/`, unless stated otherwise. The folder name does not change the Python import name, `calibration_benchmark`, or the distribution name, `calibration-benchmark`.

For use without development tools: `python -m pip install .`.
For plots add `[plot]`; for JupyterLab add `[notebook]`. The default Gibbs (random) and CIMH (stratified) Bayesian backends use NumPy/SciPy without a compiler. The optional `[stan]` extra enables the random-calibration Stan backend; CmdStan must be installed separately.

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

Every method returns a `BinaryResult`: a scalar estimate for class 1, interval endpoints, estimand, method, source label, confidence level, settings, status, and diagnostics. `result.to_dict()` returns an independent record. `interval=None` suppresses interval output. Failed scientific you calculations return explicit statuses and NaNs; malformed input raises an exception. A flagged Bayesian result retains its estimates for inspection.

| `method` | Point estimate | Default interval |
|---|---|---|
| `classify_count` | Target predicted-positive fraction q | Clopper–Pearson for q |
| `corrected_count` | Raw misclassification correction | Untruncated delta-Wald |
| `constrained_bootstrap` (default) | Correction projected onto [0, 1] | Design-specific percentile bootstrap |
| `shrinkage_bootstrap` | Projected correction using pseudocount rows | Design-specific percentile bootstrap |
| `moment_propagation` | Mean of projected independent component draws | Component equal-tail interval |
| `bayes_weak` | Matched-likelihood posterior mean | Equal-tail credible interval |
| `bayes_shrinkage` | Posterior mean with confusion-matrix shrinkage | Equal-tail credible interval |
| `mle` | Matched-prevalence maximum likelihood | Untruncated Wald |
| `ppi` | Raw prediction-powered estimate | Untruncated Wald |
| `labels` | Calibration true-class-1 fraction | Clopper–Pearson |

`labels` is the complete-case baseline `(FN + TP) / m`, where `m` is the total calibration size: it uses only calibration true labels, ignoring predictions. The methods `mle`, `ppi`, and `labels` require random calibration; they are rejected for stratified samples. All methods except `classify_count` target true prevalence pi. `classify_count` targets the classifier's predicted-positive fraction, which can differ from true prevalence.

```python
bootstrap = estimate_prevalence([700, 300], [[360, 50], [25, 65]],
                     method="constrained_bootstrap", n_bootstrap=1500, rng=2026)
bayes = estimate_prevalence([700, 300], [[360, 50], [25, 65]], method="bayes_weak",
                 iterations=4000, burn_in=1000, chains=4, rng=2026)
```

`iterations` includes burn-in. Random calibration defaults to four Gibbs chains with 3,000 retained draws each. Stratified calibration defaults to a one-chain CIMH sampler. Passing a different method never changes a previously generated dataset. Integer seeds make calls repeatable within a fixed software environment.

## Stratified calibration and optional Stan backend

```python
stratified = estimate_prevalence(
    [700, 300], [[90, 10], [30, 70]],
    calibration_design="stratified", method="constrained_bootstrap", rng=2026,
)
# Each calibration row total is fixed during stratified resampling.

# Optional: requires pip install '.[stan]' and a configured CmdStan installation.
# stan = estimate_prevalence(
#     [700, 300], [[360, 50], [25, 65]], method="bayes_weak",
#     bayes_backend="stan", stan_directory="output/stan", rng=2026,
# )
```

The default `bayes_backend="auto"` selects the likelihood-appropriate backend: Gibbs for random calibration and CIMH for stratified calibration. Stan is available only for random calibration and writes compilation/sampling files in the explicitly requested directory. Its tests exercise backend validation, model construction, and result handling with a simulated backend; a real CmdStan compilation and sampling run remains a separate optional check.

Inspect `status` and `diagnostics` when using Bayesian results.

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

The simulation functions generate random-calibration data only. Stratified estimation accepts supplied fixed-quota counts, as above. 

Twenty replicates and 200 bootstrap draws is to illustrate the API. The summaries report numeric availability, diagnostic flags, and both conditional and unconditional coverage. They evaluate each result against its declared estimand. Plot helpers return Matplotlib figures; save them explicitly with `fig.savefig(...)`. `save_benchmark()` exports new benchmark results and metadata.

The [walkthrough notebook](examples/binary_usage.ipynb) covers estimation, diagnostics, simulation, evaluation, plots, export, and stratified counts.


## Layout

```text
src/calibration_benchmark/
    __init__.py       public estimate_prevalence(), result classes, version
    binary.py         single dispatcher, private method calculations
    _bayes.py         matched-likelihood Gibbs sampler and diagnostics
    _stan.py          optional original matched-likelihood Stan backend
    _cimh.py          stratified Bayesian sampler and diagnostics
    _historical_binary.py  planned: private stratified calculations and CIMH
    historical.py     planned: original notebook runners and summaries
    reproduction.py   planned: archive verification, numeric replay, figure export
    _result.py        BinaryResult, separate MulticlassResult, BenchmarkResult
    _utils.py         shared validation and numeric helpers
    simulation.py    random sampling, benchmark runner, explicit exports
    evaluation.py    performance and paired comparisons
    plotting.py      figure-returning helpers
    multiclass.py    planned: reserved extension point; no estimators yet
examples/binary_usage.ipynb
tests/
pyproject.toml
README.md
```
