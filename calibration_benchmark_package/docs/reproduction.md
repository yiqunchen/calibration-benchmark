# Reproduce an archived result

The shared module handles five tasks that recur across archives. Each walkthrough supplies the source file, hashes, experiment settings, calculation and row keys for its own study.

| Function in `calibration_benchmark.reproduction` | What it does |
| --- | --- |
| `verify_files(directory, checksums)` | Checks relative files against SHA-256 digests. Use `decompress_gzip=True` when the manifest specifies hashes of decompressed content. |
| `run_notebook(source, workdir=...)` | Runs a trusted source notebook in a fresh kernel in the specified directory and returns its executed copy. Accepts environment overrides, a kernel name, a per-cell timeout and an optional cell limit. |
| `read_table(path, **csv_options)` | Reads CSV or gzip-compressed CSV with round-trip float precision. Accepts pandas options such as `usecols` and `chunksize`. |
| `compare_tables(actual, reference, keys, atol=...)` | Aligns rows by unique keys, checks reference values and reports missing or extra rows, columns, text or numeric mismatches and the largest numeric difference. Extra actual columns are allowed and listed. Returns per-metric numeric differences and a summary containing `all_match`. |
| `assert_tables_match(actual, expected, keys, atol=..., rtol=...)` | Requires identical row keys and columns, checks values and raises on disagreement. Returns the row count and largest finite numeric difference on success. |

For example, if an archive identifies each output row by site and year, compare in those coordinates even if the files were saved in different orders.

```python
from calibration_benchmark import reproduction as repro

saved = repro.read_table("reference/site_totals.csv")
rerun = repro.read_table("output/site_totals.csv")
details, check = repro.compare_tables(rerun, saved, keys=["site", "year"])
assert check["all_match"], check
```

## Walkthroughs

Install the notebook extra with `python -m pip install -e '.[notebook]'` from the package folder. Open either walkthrough and run all cells in order. Both default to quick mode and write to fresh subdirectories of `output/`. Set `CALIBRATION_REPRO_OUTPUT` to choose another output parent.

- The binary walkthrough starts with the worked MLE and eight archived method/class rows from one random-calibration dataset. It runs the stratified B1–B4 source in a fresh kernel and compares the package replicate table and two diagnostic tables. Quick mode skips the original's final, full-only plotting cell. The optional appendix contains the archive-specific numerical conventions and checks for the larger binary archive. This walkthrough requires the full research checkout. [Binary walkthrough](../examples/reproduce_binary.ipynb)
- The CI walkthrough verifies its five bundled references, runs the complete original notebook independently and recomputes bootstrap and asymptotic intervals with the package. Its report covers replicate results, cell summaries and paired differences. Set `mode = "full"` to also compare both new sets of aggregate tables to the published CSVs. This walkthrough runs from the standalone package checkout. [CI walkthrough](../examples/reproduce_bootstrap_ci.ipynb)

The original examples are available separately. [Binary usage](../examples/binary_usage.ipynb) · [Bootstrap versus asymptotic intervals](../examples/bootstrap_vs_asymptotic.ipynb)

### Walkthrough checks

In the binary quick run, the 224 replicate results, 64 replicate diagnostic rows and eight cell diagnostic rows matched the independently run original exactly. The four methods checked on the archived random-calibration dataset also matched for both classes.

In the full CI run, the package and the independently run original each matched all 72 published summary rows and all 36 published bootstrap-minus-asymptotic comparisons exactly. The largest absolute difference across the 144,000 replicate-method rows was `1.67e-16`. Each walkthrough writes its own `comparison_report.json` with the measured differences.

## Numerical environment

Exact stochastic reproduction requires the original random-number implementation.
The random-calibration archive records Python 3.11.5, NumPy 1.26.4, SciPy 1.10.1,
pandas 2.2.2, CmdStanPy 1.2.5, ArviZ 0.20.0, and CmdStan 2.35.0.

NumPy 2.4.6 generates different bootstrap trajectories for some archived datasets
with the same seed. Both the original source and refactored code exhibit the same
change under NumPy 2.4.6. This changes some Monte Carlo interval endpoints, not
just last-bit rounding. Run the following commands from `calibration_benchmark_package/` and use a separate Python 3.11 environment for source replay:

```bash
python3.11 -m venv .venv-reproduction
source .venv-reproduction/bin/activate
python -m pip install -r requirements-reproduction.txt
python -m pip install -e '.[notebook]'
```

The modern API remains usable with supported newer dependencies. Its seeded
calls are reproducible within a given environment. The walkthroughs compare package calculations with the original source in the
active environment and with saved results where available. See `docs/numpy_replay_diagnostic.json` for
an observed version comparison.

## Saved results, full non-Bayesian replay, and figures

In the binary walkthrough, set `VERIFY_FULL_ARCHIVE = True` in the final cell.
Set `REFIT_ALL_NON_BAYES = True` there to also replay each non-Bayesian fit.
The notebook locates the parent research repository and writes results in the
new run's `archive-audit/` folder.

The output directory must be absent or empty. Originals are preserved. The JSON
report records measured agreement and generated filenames. Figure paths are
relative to the output directory and use forward slashes on Windows, macOS,
and Linux. Verification checks:

- Every recorded integrity hash, including decompressed hashes where supplied.
- All 32,000 random-calibration count datasets and source seeds.
- Aggregates from 576,000 method/class records, paired MSE/MCSE comparisons,
  clipping checks, diagnostic counts, and historical table contrasts.
- Posterior means and equal-tail intervals for all 64 retained Bayesian fits,
  reading four chains per fit from 32 tar archives without extraction.
- With `replay_fits=True`, seven non-Bayesian methods on every dataset: 224,000
  positive-class fits, or 448,000 class records. Numeric tolerance is 2e-12.

The 17 figure products include six supplied PNGs, four notebook-only definitions,
and seven additions (random bias, RMSE, coverage, width, point/interval failures,
and absolute shrinkage performance). Each can be saved in PNG, PDF, or SVG.
Four representative heatmap generators were missing from the input; their
numeric content and layout were reconstructed from saved CSVs and images.
Pixel identity across rendering libraries or with those original PNGs is not
claimed. The archived historical CSVs also have finite export precision.

Leave `REFIT_ALL_NON_BAYES = False` to analyze and render saved fits without refitting them.
A successful saved-fit verification does not imply a new MCMC run occurred.

## Refit original random Bayesian calculations

Install/configure CmdStan 2.35.0 in the reproduction environment first. The
package does not install a compiler automatically. Select one known saved dataset
before launching a full experiment:

```python
# Run this after the binary walkthrough's optional appendix definitions.
fits = replay_repository_fits(
    repository, sample_ids=["R1_N5000_m1000_r0000"],
    methods=("E4", "E5"), stan_directory=output / "stan-replay",
)
```

Omitting `sample_ids` selects all 32,000 datasets, creating 64,000 Bayesian fits
for these two methods. Source model, prior orientation, seed, four chains, warmup,
retained draws, `adapt_delta`, tree-depth, initialization, precision and diagonal
metric settings are preserved. Exact Stan draws additionally depend on compiler,
platform and dependency versions. The explicit Gibbs backend targets the same
matched posterior but is not a way to recover the original Stan trajectories.

Two real CmdStan fits were checked against independent small-data posterior values before selecting Stan as the random-calibration default. See [the validation record](validation.md) for the results.

## Fresh historical stratified runs

```python
from calibration_benchmark.historical import (
    run_historical_benchmark, run_historical_interval_comparison,
    run_historical_shrinkage_sensitivity, summarize_historical_performance,
)
from calibration_benchmark.simulation import save_benchmark
from calibration_benchmark.plotting import render_repository_figures

main = run_historical_benchmark(mode="full")
e3 = run_historical_interval_comparison(mode="full")
sensitivity = run_historical_shrinkage_sensitivity(main)
save_benchmark(main, "output/historical-main")
save_benchmark(e3, "output/historical-e3")
save_benchmark(sensitivity, "output/historical-sensitivity")

tables = {}
for study in (main, e3, sensitivity):
    tables.update(summarize_historical_performance(study))
figure_inputs = {key: tables[key] for key in (
    "representative_metrics", "representative_pairs", "e3_summary",
    "shrinkage_cells", "shrinkage_deltas",
)}
figures = render_repository_figures(figure_inputs)
# Returns figures without writing files. Save/close them explicitly as needed.
```

Full main defaults reproduce B1–B4 × N=(500,1500,5000) × ncal=(100,150,200),
2,000 replicates per cell, 1,500 bootstrap attempts and 4,000 component draws.
Here **ncal is per true class** and total calibration size is 2*ncal. CIMH uses
13,000 iterations for B2 and 4,000 otherwise, with 1,000 burn-in and thin=1.
Sensitivity uses lambda 5,20,50, shared observed datasets and shared bootstrap
resamples, with the original strength-specific child streams.

`mode="quick"` gives small demonstration budgets. Budget overrides are accepted.
Historical trajectories depend on original batch sizes and cell ordering;
reducing `n_reps` does not generate a prefix of a full run. The modern random
benchmark runner has a different stable identity-based seed scheme.

Historical results retain their E labels and legacy `ci_low`/`ci_high` columns.
Use `summarize_historical_performance`; the modern `summarize_performance` expects
the modern result schema. Representative figure layouts require all four source
scenarios and their selected coordinates. E3 plots work with smaller grids if
all four source scenarios are present. For arbitrary custom scenarios, use
ordinary Matplotlib on returned summary tables.

Original historical raw replicate tables are absent from the supplied archive.
Their saved summary figures can be reconstructed directly; a fresh full run is
needed for new replicate-level distributions. No unavailable old latent draws
are claimed to have been recovered.

## Scientific differences retained explicitly

The binary API defaults to an 80% minimum for percentile intervals. Random-calibration archive replay requires every bootstrap draw to be finite. The stratified CI replay explicitly selects `bootstrap_invalid="omit"` and the historical stratified runners use finite-draw quantiles. For direct binary fits, select `"fail"` or `"omit"` to apply the corresponding rule.
Fresh binary benchmark exports record the resolved policy in `method_options`. To rerun a benchmark configuration saved before the switch, use `"fail"` on percentile methods when the older configuration omitted the setting.
Archival random replay preserves the source singular solver's tie-breaking;
main API reports nonidentifiability. Modern evaluation respects E0's predicted
prevalence estimand; original historical reports compare E0 with true prevalence.
CIMH split-half diagnostics are descriptive one-chain checks, not independent
chain convergence evidence. The current statistical contract is documented in
[methods.md](methods.md); [validation.md](validation.md) records the checks and
remaining research validation.
