# Source inventory and reproducibility audit

The binary sections map estimators to the original research notebooks and scripts. The [multiclass guide](multiclass.md#study-comparison) compares the matched and label-shift programs for K=5 and K=20. See the [K-class validation](multiclass.md#validation-scope) for numerical checks and the [two-class walkthrough](../examples/binary_with_multiclass.ipynb) for a comparison of the APIs on the same counts.

Original source and archive paths in this document are relative to the parent
repository root, outside `calibration_benchmark_package/`. Those source files are preserved.

## Distinct calculations and source mapping

| Calculation | Binary notebook label | Binary random-calibration label | Package counterpart at audit time |
|---|---|---|---|
| Predicted-label proportion | E0, no interval | E0, marginal Clopper–Pearson interval for predicted prevalence | `classify_count`; `interval=None` matches the old point-only convention |
| Raw inverse correction and delta Wald variance | E1/E2 | Raw inverse recorded as an intermediate | `corrected_count`; random case uses observed calibration row totals |
| Constrained correction and percentile bootstrap | E3 | E1 | `constrained_bootstrap` |
| Projected raw delta-Wald endpoints | E3 asymptotic CI in validation notebook | Not separately named | `constrained_bootstrap`, `interval="asymptotic"` |
| Row-pseudocount shrinkage plus constrained bootstrap | E4 | E2 | `shrinkage_bootstrap` |
| Independent component posterior draws followed by constrained correction | E5 | E3 | `moment_propagation` |
| Full weak-prior posterior | E6, stratified likelihood, CIMH | E4, matched random-calibration likelihood, Stan | `bayes_weak`; Gibbs/Stan for random calibration; original CIMH for stratified calibration |
| Full shrinkage-prior posterior | E7, stratified likelihood, CIMH | E5, matched random-calibration likelihood, Stan | `bayes_shrinkage`; same design/backend distinction |
| Saturated matched-population maximum likelihood plus plug-in Wald covariance | Absent | MLE | `mle` |
| Raw prediction-powered residual correction plus plug-in Wald covariance | Absent | PPI | `ppi` |
| Calibration true-label proportion plus Clopper–Pearson interval | Absent | Labels | `labels` |

All ten named binary methods have corresponding executable repository code.
MLE/PPI/Labels are implemented in `multiclass-added-estimators/run_experiment.py`
and reused by `binary-random-calibration/binary_core.py`; their presence in the
LaTeX is not the sole justification for including them.

Exact implementation locations:

- `binary-random-calibration/results/full_20260922T011446_433534Z/source_snapshot/prevalence_k5_parallel.py`: `generate_counts`,
  `calibration_matrix`, `clopper_pearson`, `simplex_least_squares_single`,
  `constrained_correction`, `raw_corrected_count`, `draw_interval`,
  `estimate_e0_e3`, `STAN_CODE`, `fit_stan_method`, and `replicate_seeds`.
- `binary-random-calibration/binary_core.py`: `binary_correction`, `configure`,
  `non_bayesian`, and `sample_bayes` adapt these to K=2.
- `multiclass-added-estimators/run_experiment.py`: `mle_estimate`,
  `ppi_estimate`, `wald_result`, and the Labels block inside `run_one`.
  `binary_core.non_bayesian` has the equivalent binary Labels block.
- `notebooks/prevalence_binary_e0_e7_cimh_v2.ipynb`: cell 4 contains raw
  correction, delta variance and quantile helpers; cell 8 contains
  `_collapsed_beta_interval_terms`, `_draw_cimh_conditional_pi`, and
  `full_bayes_cimh_binary`; cell 10 `simulate_setting` assembles E0–E7.
- `notebooks/e3_bootstrap_asymptotic_validation.ipynb`: cells 1–2 contain
  `e3_delta_variance` and `simulate_one_cell`, including projected Wald bounds.
- `notebooks/shrinkage_sensitivity_e4_e7.ipynb`: cell 10 repeats CIMH; cell 12
  `simulate_sensitivity_setting` applies E4/E7 at each shrinkage strength.

The package covers every binary estimator family above. Historical stratified
CIMH, quota-based bootstrap, component propagation, interval comparison, and
shrinkage sensitivity are implemented in `_cimh.py`, `_historical_binary.py`, and
`historical.py`. These binary estimation routines run from the installed package. The separate CI reproduction workflow executes the original notebook to check its results.

`Labels` means complete-case estimation from the true calibration labels:
`(FN + TP) / (TN + FP + FN + TP)`. It ignores target predictions and calibration
predictions. Its interval is the binomial Clopper–Pearson interval. It estimates
target prevalence because calibration is a random sample of the same population.
It is not appropriate to interpret the row fraction from quota sampling as a
population prevalence estimate.

## Important implementation distinctions

- The historical binary notebooks fix both calibration row totals at `ncal`.
  Their conditional likelihood omits the random-label factor involving prevalence.
  Their exact CIMH algorithm cannot be substituted into the matched random
  likelihood unchanged. The random source uses Stan/NUTS; package Gibbs has the
  same matched posterior target but different Monte Carlo trajectories. The
  default random-calibration backend uses the source-compatible Stan model;
  consult the API documentation for its runtime dependencies and verification.
- The stratified CIMH wrapper also accepts unequal observed row totals, while
  historical reproduction runners retain the original equal quotas. It enforces
  the uniform prevalence prior required by the original analytic collapse.
- Historical stratified bootstrap uses three independent binomial count arrays;
  random calibration uses target multinomial followed by one multinomial draw
  of all four calibration cells. Row totals vary in the latter.
- Historical notebook `row_quantiles` uses `nanquantile` and component means use
  `nanmean`. The newer random source rejects incomplete bootstrap intervals;
  source replay must retain the policy belonging to the experiment.
- Generic constrained correction enumerates simplex supports and returns a
  feasible solution even for singular finite matrices. Binary fast path uses
  clipping when regular and falls back to that generic solver otherwise.
  The main API returns `nonidentifiable` at `t=f`; archival random replay
  preserves the source solver's tie-break in the binary reproduction walkthrough.
- The random source shares bootstrap counts between E1 and E2. Source replay
  needs the same bootstrap seed for both, not independently allocated streams.
- Full Bayesian priors are uniform on prevalence; weak calibration rows are
  uniform; shrinkage is `[[19,1],[1,19]]` for binary at strength 20 and epsilon .05.
- No estimator calculations beyond the table above were found in the four
  notebooks, main script, binary adapter, or added-estimator modules. The K-class implementation is documented separately in the [multiclass guide](multiclass.md).

## Included binary random-calibration archive

Directory: `binary-random-calibration/results/full_20260922T011446_433534Z/`.

| File | Rows | Key contents |
|---|---:|---|
| `simulated_counts.csv.gz` | 32,000 | `sample_id`, `scenario`, `condition`, `N`, `m_calibration`, `n_writeup`, `rep`, `V_0,V_1`, `C_0_0,C_0_1,C_1_0,C_1_1`, `n_0,n_1`, five `seed_*` fields |
| `replicate_results.csv.gz` | 576,000 | Two classes × nine methods per dataset; `class_label` 0/1, `class_id` 1/2, `estimate`, `ci_low,ci_high`, `p_true,q_true`, status, interval target/method, draw counts |
| `stan_diagnostics.csv.gz` | 64,000 | Two Bayesian fits per dataset; status/flags, rank Rhat, ESS, divergences, tree-depth, BFMI, per-parameter JSON diagnostics |
| `summary.csv` | 144 | 4 scenarios × 4 conditions × 9 methods; positive-class bias, MAE, RMSE, vector errors, coverage, interval width, failure rates |
| `diagnostic_summary.csv` | 8 | Scenario/method fit, failure and flag counts |
| `paired_mse_comparisons.csv` | 112 | Within-replication MLE comparisons and paired MCSE |
| `clipping_check.csv` | 32 | MLE/PPI original versus clipped estimates/endpoints |

The directory also contains configuration, exact Stan source, original source
snapshots, integrity manifests, audit records, and retained posterior audit
archives for replicate 0 and 1999 in each scenario/condition (64 fits total).

Settings: R1 `(pi=.50,accuracy=.85)`, R2 `(.20,.85)`, R3 `(.10,.85)`,
R4 `(.20,.65)`. Accuracy is symmetric: `f=1-accuracy`, `t=accuracy`.
Conditions are Sufficient `(N=5000,m=1000)`, Cal.-limited `(5000,500)`,
Target-limited `(500,1000)`, Limited `(500,500)`. `n_writeup=m/5` is a
historical budget index, **not** a fixed binary row size.

There are 2,000 replicates per cell. Source seeds are generated by
`SeedSequence([2026,N,m,rep]).spawn(5)`, in data/bootstrap/E3/E4/E5 order,
each child converted to its saved integer seed. The same recipe is used across
scenarios. Count generation draws target `V` first, then joint calibration `C`.
There are 1,500 bootstrap and 4,000 component draws. Each Stan fit uses four
chains, 1,000 warmup, 3,000 retained iterations per chain, `adapt_delta=.9`,
`max_treedepth=10`, `diag_e`, initialization radius 2, and 18 significant digits.

Recorded environment: Python 3.11.5, NumPy 1.26.4, SciPy 1.10.1,
pandas 2.2.2, ArviZ .20.0, CmdStanPy 1.2.5, CmdStan 2.35.0.
Archive summaries can be recomputed without posterior sampling. The random
data and non-Bayesian estimators can be replayed from included counts/seeds.
Exact Stan trajectories require matching source and environment; Gibbs cannot
produce the original Stan draws solely by using the same numerical seed.

## Historical figure inventory: ten products

The six existing PNG files and four additional notebook-defined products can
all be plotted from included summary CSVs, without simulating stratified data.
They must retain their historical stratified-calibration labels.

| Figure product | Included? | Data and mapping |
|---|---|---|
| `representative_cell_metrics_B1.png` through B4 | Four PNG files | `results/prevalence_binary_e0_e7_cimh_v2/analysis_full/representative_cell_metrics.csv`; filter scenario; rows E0,E1/E2,E3,E4,E5,E6,E7; columns Sufficient, Calibration-limited, Target-limited, Middle; panels `bias`, `rmse`, `coverage`, `mean_width` |
| `e3_bootstrap_asymptotic_mc_coverage.png` | PNG and inline output | `results/e3_bootstrap_asymptotic_mc_summary.csv`; 4 scenario rows × 3 ncal columns; x=N; y=`coverage`; two `method` curves |
| `e3_bootstrap_asymptotic_mc_width.png` | PNG and inline output | Same summary and layout; y=`mean_width` |
| `coverage_width_tradeoff_N5000_ncal200.png` | Inline only in binary notebook cell 19 output 0 | Select Sufficient from representative metrics; four scenarios; x=`coverage`, y=`mean_width`; six interval methods |
| `pairwise_rmse_difference_N5000_ncal200.png` | Inline only in binary notebook cell 19 output 1 | Select Sufficient; use representative metrics or `representative_pairwise_comparisons.csv`; right-minus-left RMSE for six comparisons × four scenarios |
| `representative_cell_rmse_coverage_contrasts.png` | Definition in shrinkage notebook only | `results/prevalence_binary_shrinkage_sensitivity/cell_deltas_vs_lambda20.csv`; select four representative conditions and lambda 5/50; panels `delta_rmse_vs_lambda20`, `delta_coverage_vs_lambda20` |
| `representative_cell_bias_width_contrasts.png` | Definition in shrinkage notebook only | Same table/selection; panels `delta_abs_bias_vs_lambda20`, `delta_mean_width_vs_lambda20` |

Representative conditions are Sufficient `(5000,200)`, Calibration-limited
`(5000,100)`, Target-limited `(500,200)`, Middle `(1500,150)`, where the
second coordinate is the fixed **per-class** calibration count.

The representative metrics table contains 112 rows (16 cells × 7 methods).
E0 coverage/width is missing by design: that notebook reports no E0 interval.
The representative pairwise table contains 96 rows, with comparisons E1/E2 vs
E3, E3 vs E4, E4 vs E7, E6 vs E7, E5 vs E6, E3 vs E6.
The supplied representative CSV values were rounded relative to raw results.
The plotting source for the four existing representative heatmaps was **not**
included; their visual layout can be reconstructed from the image and their
plotted values recovered from the table, but pixel identity is not guaranteed.

The E3 summary has 72 rows (36 cells × 2 methods); the differences CSV has
36 rows. Plot coverage band is `.95 +/- 1.95996398454*sqrt(.95*.05/2000)`.
The binary cell-19 scatter uses the hard-coded `.9404,.9596` band.
The representative source image appears to classify `.960` as "in"; do not
silently replace historical annotations with a new threshold convention.

The shrinkage tables each contain 216 rows (36 cells × 2 methods × 3 lambdas).
For each heatmap, rows are B1–B4 crossed with the four representative conditions;
columns are `(E4,5),(E7,5),(E4,50),(E7,50)`. Contrasts are always within-cell
relative to lambda=20, not averages over conditions. TwoSlopeNorm uses a
symmetric bound separately for each panel. Original `cell_metrics.csv` also
allows independently recalculating all deltas from saved metrics.

## Missing raw historical outputs and generation contracts

- Main historical binary `replicate_results.csv` and
  `cimh_replicate_diagnostics.csv` are absent. Included summaries cover the four
  representative conditions for estimator metrics and all 36 cells for CIMH
  diagnostics. Arbitrary replicate plots or full-grid metrics cannot be recovered
  from these summaries alone.
- E3 validation `e3_bootstrap_asymptotic_mc_rows.csv` is absent. Its complete
  summary/difference tables are included, so its two published plot data are
  available, but replicate-level distributions are not.
- Shrinkage replicate results, replicate diagnostics, diagnostic summary tables,
  and run configuration are absent. Its two cell metric/delta tables suffice
  for both defined figures and all metric contrasts.
- The K=5 tables contain classwise estimates and interval bounds. The saved
  tables omit the sampled target and calibration counts. Use the
  [archive checks](multiclass.md#repeat-the-k5-checks) to compare summaries
  and the paired checks to compare estimates on identical simulated counts.

These missing binary raw outputs can now be regenerated by the public historical
runners. Missing original files do not prevent a fresh simulation; they only
limit comparisons against archived replicate-level values. The supplied source,
small exact trajectory comparisons, archived summaries and independent posterior
integration checks provide separate verification paths.

Main historical binary source: B1 `(pi=.20,f=.10,t=.70)`, B2 `(.01,.10,.70)`,
B3 `(.20,.40,.70)`, B4 `(.20,.10,.40)`; N=500,1500,5000;
ncal=100,150,200; 2,000 replicates. Seeds use
`SeedSequence([2026,setting_index]).spawn(5)` where iteration order is scenario,
N, ncal and streams are data/bootstrap/components/weak CIMH/shrinkage CIMH.
Data binomial arrays are drawn in V1, FP, TP order. E3/E4 share bootstrap arrays.
Budgets: 1,500 bootstrap; 4,000 component; one CIMH chain; B2 13,000 iterations
including 1,000 burn-in, others 4,000 including 1,000 burn-in. Thin=1.

E3 validation uses the same cell-order/data/bootstrap seed construction and
simulation budgets. Shrinkage uses the main historical E0 count rows, lambdas
5/20/50 and `SeedSequence([20260823,setting_index]).spawn(4)` for shared
bootstrap and one E7 stream per lambda. CIMH budgets match the main study.

The K=5 study includes seven matched and three label-shift scenarios.
`k5_reference_scenarios()` supplies each target prevalence and confusion
matrix, with a distinct calibration prevalence under label shift.
The skewed prevalence example uses `(.50,.20,.15,.10,.05)` with
diagonal .85 and off-diagonal .0375 for a good classifier.
`multi_matched.py` and `multi_class_transfer.py` define the sampling and
estimation procedures. `plot_paper.py` defines the replication summaries.

For K=20, `k20_matched.py` and `k20_transfer.py` define the corresponding
designs. `k20_reference_scenarios()` uses the bundled classifier matrix
`va_k20_ml.csv` and the class order in `data/k20/manifest.json`.
The [K=20 workflow](k20.md) gives the input checks, simulation settings and
comparison of numerical solvers.

## Additional useful plots supported by saved data

Binary random-calibration method comparison heatmaps, coverage–width trade-offs,
paired MSE/MCSE comparisons, empirical estimate distributions, failure-rate
panels, and Stan diagnostic distributions are supported by the complete archive.
Historical CIMH pass-rate/Rhat/ESS heatmaps are supported by the 72-row saved
diagnostic table. Full shrinkage strength curves are supported by saved metrics.
Such figures add analysis; they should not be presented as prior published plots.

## Refactored historical simulation and plotting pipeline

- `run_historical_benchmark(mode="quick"|"full", ...)` reproduces E0–E7,
  preserving the batched data/bootstrap/component/CIMH random streams.
- `run_historical_interval_comparison(mode="quick"|"full", ...)` reproduces
  the E3 bootstrap/asymptotic notebook, including projected raw-Wald endpoints.
- `run_historical_shrinkage_sensitivity(source, ...)` refits E4/E7 on the exact
  source datasets and preserves one shared bootstrap stream plus the independent
  lambda-specific CIMH streams.
- `summarize_historical_performance(result)` derives all-cell metrics,
  representative metrics/pairs, interval comparisons, sensitivity contrasts,
  and CIMH diagnostic summaries. Its relevant table keys feed the repository
  figure renderer. The full sample-size grid is required for the original four
  representative conditions; quick runs intentionally contain only a subset.

Each runner returns a `BenchmarkResult` containing legacy-native tables.
`save_benchmark(result, directory)` exports those tables explicitly. Legacy
column names (`ci_low`, `ci_high`, E labels, fixed per-class `ncal`) are retained
so that source results remain comparable. Modern evaluation functions use a
different schema; use `summarize_historical_performance` for these experiments.
Run configuration records Python, NumPy, SciPy, and pandas versions. All derived
summary DataFrames carry the confidence level in `attrs`; archived figure
layouts must not silently apply their 95% reference lines to custom intervals.
Legacy diagnostic/count column names referring to .025/.975/.95 are preserved;
configuration and metadata identify actual levels for nondefault runs.

Sensitivity inherits each source scenario's sampling settings independently.
Overriding only iterations, burn-in, or thinning preserves the other source
options. Bare DataFrames have no such metadata and therefore use full defaults
unless sampling options are explicitly supplied.

Full defaults preserve the original sampling budgets. Callers may override
`n_reps`, `bootstrap_draws`, `component_draws`, `iterations`, and `burn_in`.
Changing batch sizes changes RNG trajectories and does not preserve a prefix of
the original full run. Running the full grid with small budgets verifies the
whole output/plotting path but does not reproduce the 2,000-replicate results.

The retained historical policies are explicit: E0 has no interval; singular
bootstrap draws are omitted by `nanquantile`; interval failures count as
uncovered in historical coverage denominators; finite errors and widths are
averaged; diagnostic flags do not filter estimates; one-chain split-half
statistics are descriptive and are not independent-chain convergence evidence.
Those policies differ from the newer random-calibration code where noted above.

The original audit compared every main method and diagnostic
with isolated original source functions. It also checked the sensitivity trajectories, E3 interval calculations and summaries, and the stratified posterior against an independent numerical integral with unequal calibration quotas.
