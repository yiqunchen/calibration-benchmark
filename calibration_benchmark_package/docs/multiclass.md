# K-class prevalence estimation

Use the K-class estimator when the quantity of interest is a vector of class fractions. Import it from `calibration_benchmark.multiclass`. The [package README](../README.md) shows both binary and K-class calls.

For two classes, the [binary and multiclass walkthrough](../examples/binary_with_multiclass.ipynb) compares methods on the same data. The [K=5 walkthrough](../examples/multiclass_usage.ipynb) covers projection, simulation and solver choice. The [K=20 walkthrough](../examples/k20_usage.ipynb) adds batched Newton fits and full study settings.

```python
from calibration_benchmark.multiclass import estimate_prevalence

fit = estimate_prevalence([49, 33, 18], [[32, 3, 1], [4, 19, 2], [2, 2, 11]],
                          method="ppi", population="matched", rng=2026)
print(fit.classes, fit.estimate, fit.ci_lower, fit.ci_upper, fit.status)
```

Each column of the calibration matrix and each entry of the target vector refers to the same predicted class. Rows of calibration refer to true classes. Results use zero-based class indices in input order. Supply independent samples and a fixed classifier. Under matched sampling, calibration and target share prevalence and the confusion matrix. Use `population="label_shift"` for distinct prevalences with the same class-conditional prediction probabilities. Site-specific changes in these probabilities violate both models.

| Method | Paper identifier | Estimate and marginal interval |
|---|---|---|
| classify_count | CC | Target prediction fractions with Clopper–Pearson bounds for predicted fractions. Calibration is optional. |
| labels | Labels | Observed calibration label fractions with Clopper–Pearson bounds. Under shift these describe the calibration population. |
| ppi | PPI | Add calibration true-class proportions minus calibration predicted-class proportions to the target prediction proportions. Project the result onto the probability simplex. Take classwise percentiles of the projected bootstrap fits. Under label shift, PPI is a comparison baseline. |
| constrained_bootstrap | CCC | Generalized adjusted count (GAC) solves simplex least squares with a minimum-norm tie-break. Percentile bootstrap. Empty calibration rows use uniform probabilities. |
| shrinkage_bootstrap | Shrinkage-CCC | GAC after adding row pseudocounts. Default row strength is 20 and anchor diagonal is 0.95. |
| moment_propagation | BMP | Propagate independent Dirichlet draws of the target predictive distribution and confusion rows through GAC. Report their mean and equal-tail quantiles. |
| mle | MLE | Matched MLE uses pooled predicted frequencies and reverse probabilities, completing empty calibration columns uniformly. Label-shift MLE jointly fits target prevalence and confusion rows. Percentile bootstrap for both. |
| bayes_weak | Bayes | Stan joint model with uniform Dirichlet priors, posterior mean and equal-tail credible intervals. |
| bayes_shrinkage | Shrinkage-Bayes | Same Stan likelihood with the row-shrinkage prior for the confusion matrix. |

The matched Bayesian likelihood includes the calibration true-class totals as prevalence observations. The transfer model omits that factor. Stan defaults are four chains, 2,000 warmup and 4,000 retained draws per chain, with target acceptance 0.9 or 0.99 for shrinkage. Each prevalence component must have finite rank R-hat below 1.01 and bulk ESS at least 400. If any component fails either check, the fit reports `sampler_diagnostic_flag` and returns unavailable estimates and bounds for all classes. Divergences and tree-depth hits are reported separately. CmdStan setup follows the package README. `stan_directory` keeps chain CSVs in independent fit folders. Otherwise only the compiled model is cached.

The dispatcher accepts the descriptive names and the paper identifiers. `interval=None` returns point estimates alone. Intervals are marginal for each class. `fit.interval_available` and `fit.failure_reason` follow the input class order. A finite point can still be used when its interval is unavailable. For matched fits, the package keeps the returned endpoints of an invalid interval and sets its availability flag to false. For label shift, it sets both invalid endpoints to NaN. It accepts finite, ordered bounds outside [0, 1] in both designs. The K=20 label-shift study script has a stricter range check.

Bootstrap intervals use all successful draws when at least 80% of the requested draws succeed (1,200 of 1,500 by default). For K=5 and K=20, CCC and shrinkage-CCC attempt all 1,500 fits at the default budget, even after 1,200 successes. Below the cutoff, the original point estimate is retained with unavailable bounds. Each label-shift MLE bootstrap fit must return a prevalence vector on the simplex within the study's numerical tolerance. If some fits fail but enough succeed, the method issues a warning and uses all successful fits. BMP requires strictly more than 75% successful component draws (3,001 of 4,000 by default) to report either the mean or the interval. Neither method replaces a failed draw.

Methods with the same bootstrap budget share their resamples in each simulated dataset. If resampling fails, each affected method retains its original point and reports the shared failure. An error projecting the original PPI estimate propagates to the caller. An error projecting its bootstrap draws leaves the original estimate available. Stan sampling and diagnostic failures are recorded for the affected method. The runner reports divergences and tree-depth hits as warnings, and continues to other fits. Invalid arguments, model setup failures, and user interrupts propagate.

The GAC solver accepts a feasible direct correction when available. Otherwise it uses simplex-face search through five classes and active-set constrained least squares with an SLSQP fallback for larger vectors, followed by a minimum-norm tie-break at the fixed fit when solutions are nonunique. Feasibility and optimality checks validate the returned weights.

## MLE solver policy

The sampling design determines the likelihood. For `method="mle"` the following choices apply to the original dataset and the paired bootstrap fits.

| Population | Class count | Package default | Available options |
|---|---|---|---|
| `matched` | Any K ≥ 2 | Closed-form estimate using pooled predictions and reverse probabilities | None |
| `label_shift` | Any K except 20, including 2 and 5 | Multistart SLSQP | Optional alternating starting values with `mle_alternating=True` |
| `label_shift` | K=20 | Multistart SLSQP | Optional alternating starts with SLSQP or batched Newton with `mle_solver="newton"` |

Both label-shift paths first check whether a saturated fit can reproduce the empirical proportions exactly. If so, no iterative likelihood search is needed. Otherwise, both optimize the same joint likelihood for target prevalence and confusion probabilities. They use minimum-norm selection for tied optima. SLSQP includes interior starts and uses the original point fit as an additional starting value for bootstrap refits. Set `mle_alternating=True` for optional alternating updates before polishing the original fit. A nonsaturated fit can be expensive and may fail. Newton uses 22 deterministic starts per dataset and cannot be combined with alternating starts.

**K=20 uses SLSQP by default under label shift.** The preset sets the simulation inputs and random streams. Select Newton explicitly to reproduce the K=20 label-shift study. For a direct call, pass `population="label_shift", method="mle", mle_solver="newton"`. In `run_multiclass_benchmark`, include `"mle"` in `methods` and set `method_options={"mle": {"mle_solver": "newton"}}`. The [K=20 walkthrough](../examples/k20_usage.ipynb) makes both choices explicit.

If Newton cannot certify an iterative solution, the package issues a warning and tries multistart SLSQP on the same counts. A failed refit is never replaced. For direct label-shift fits, `fit.settings["mle_solver"]` records the requested solver. Check warnings for fallback and `fit.diagnostics` for the number of usable draws.

## Simulation

```python
from calibration_benchmark.multiclass_simulation import (
    k5_reference_scenarios, run_multiclass_benchmark, summarize_multiclass,
)
from calibration_benchmark.multiclass_plotting import plot_multiclass_performance

study = run_multiclass_benchmark(
    **k5_reference_scenarios()["sparse_and_skewed_good"],
    n_target=500, n_calibration=500, n_reps=20, seed=2026,
    methods=["classify_count", "labels", "ppi"],
    method_options={"ppi": {"n_bootstrap": 200}},
)
summary = summarize_multiclass(study)
figure = plot_multiclass_performance(study)
```

The example uses sparse target prevalence `[.80, .08, .05, .04, .03]` and skewed calibration prevalence `[.50, .20, .15, .10, .05]`. Both samples use the same confusion matrix. The preset collection also includes seven matched designs. For a custom scenario, pass your own `prevalence` and `confusion` and optionally a distinct `calibration_prevalence`. The module's `K5_SAMPLE_SIZE_SETTINGS` gives the five study pairs in (target size, total calibration size) order. The runner records counts and seeds and shares each dataset and paired bootstrap stream across methods. Use `simulation.save_benchmark` for CSV/JSON export.

`multiclass_replication_metrics(study)` returns one row per method and replication. The summary and performance figure both use these rows. L1 error and vector RMSE use complete point estimates. Coverage and width require finite, ordered intervals for every class and, where recorded, a true availability flag for each interval. Coverage is the fraction of classes covered within a replication, averaged over replications. The summary includes the two availability counts and the Monte Carlo standard error of coverage. By default all methods are compared with target prevalence. Pass `truth="estimand"` to score CC against predicted prevalence and shift Labels against calibration prevalence.

The performance figure shows the replication distributions of L1 error and width, with 5th and 95th percentile whiskers. Diamonds show means. The coverage panel shows the observed mean and the requested confidence level. For individual fits, `plot_multiclass_estimate(fit)` shows classwise point estimates and intervals. Both helpers return Matplotlib figures that can be saved with `figure.savefig(...)`. [Runnable notebook](../examples/multiclass_usage.ipynb)

The K=5 presets cover seven matched and three label-shift scenarios. The methods and scenarios follow `multi_matched.py` and `multi_class_transfer.py`. The replication metrics and figure summaries follow `plot_paper.py`. All package calculations run independently of the original study scripts.

## K=20 benchmark inputs

`k20_reference_scenarios()` provides `matched` and `label_shift` presets with the classifier matrix bundled in the package. Use either dictionary with `run_multiclass_benchmark` and the same summary, plotting, and export functions. `K20_SAMPLE_SIZE_SETTINGS` is `((20000, 1000),)`. Recorded benchmark settings and ordered class labels are available through `k20_reference_metadata()` and are retained in the exported configuration. They do not automatically change inference settings.

K=20 presets use `[seed, K, N, m, rep]` for random streams. Generic runs and K=5 presets use `[seed, N, m, rep]`. The configuration records this choice in `seed_includes_k`. The [K=20 guide](k20.md) describes the solver, benchmark settings, and validation limits. The [K=20 walkthrough](../examples/k20_usage.ipynb) defaults to a small demonstration and contains optional all-method full-study settings.

## Study comparison

The package and study scripts target the same nine estimators. The [solver policy](#mle-solver-policy) applies to direct calls and benchmarks. In particular, K=20 label shift needs explicit solver and sampling options to reproduce the study configuration.

| Topic | Study scripts | Package |
|---|---|---|
| Matched MLE | Closed form at K=5 and K=20 | Same formula, including uniform completion for empty prediction columns |
| K=5 label-shift MLE | Multistart SLSQP | Same default and optional alternating starts |
| K=20 label-shift MLE | Newton with accelerated EM and SLSQP fallback | SLSQP by default. Explicit Newton falls back to multistart SLSQP |
| K=20 label-shift Stan | Four chains run in parallel, 3,000 warmup and 6,000 retained per chain, tree depth 12 | Four chains run serially. Set `burn_in=3000, iterations=9000, stan_max_treedepth=12`. Defaults are 2,000 warmup, 4,000 retained and depth 10 |
| Singular K=20 corrections | Select the minimum-norm solution using a constrained optimizer in the null space | Use an active-set method and an independent optimality check. The two procedures can accept different fits |
| Interval range | K=20 label shift rejects bounds outside [0, 1]. Both K=5 designs and K=20 matched accept finite ordered bounds | All designs accept finite ordered bounds. Invalid intervals retain an availability flag |
| PPI point failure | K=20 records an unavailable result and continues. K=5 propagates the exception | Propagates the point exception at every K. Bootstrap failures preserve a valid point |
| Execution and reporting | Parallel replication jobs, fixed method order, classes 1 through K | One cell at a time, methods in caller order, `class_id` from 0 through K−1. Use `rep_start` for independent jobs |

The study CSVs use `ci_low` and `ci_high`. The package uses `ci_lower` and `ci_upper` and includes counts, seeds, diagnostics and settings in separate tables. Match by scenario, sample sizes, replication, `source_label` and `class_id + 1`. The K=5 plotting script multiplies coverage and its Monte Carlo standard error by 100. The package reports fractions and the number of valid vectors. It does not reproduce every study-specific figure, classwise summary or L1 Monte Carlo standard error in `summarize_multiclass`.

### Settings for direct comparisons

Use root seed `2026`, 1,500 paired bootstrap draws and 4,000 BMP draws. Both CCC methods attempt every fit and use all successful vectors with at least 1,200 successes. BMP requires at least 3,001. K=5 uses 1,000 replications per scenario and sample-size pair. The K=20 designs use 1,000 matched and 500 shifted replications. The examples run smaller demonstrations unless a full configuration is explicitly enabled.

## Validation scope

On a fixed five-class count table, all seven non-Stan methods agreed with the matched and label-shift reference programs to within `2e-15` for every point estimate and endpoint (12 paired bootstrap draws, 16 component draws). For replication 0 in all ten K=5 scenarios, the generated counts matched the study programs exactly. Projected PPI points and both endpoints agreed within `1e-14` using N=500, m=100, seed 2026 and 25 paired bootstrap draws. Package tests also cover empty calibration rows and columns, minimum-norm fitting for a singular matrix, and cases in which projection puts a class on the simplex boundary. A K=5 validation compared CmdStan 2.35.0 posterior means and endpoints for both priors in both populations with the study implementations (absolute tolerance `2e-10`, four chains, 600 warmup and 1,000 retained draws per chain, seed 777).

**K=5 on identical inputs.** The [paired checks](k5_reference_validation.json) compare replication zero in all 50 scenario and sample-size combinations. All 350 non-Bayesian method comparisons matched on availability, points and endpoints within `4.5e-16` using eight bootstrap and twelve BMP draws. One matched and one shifted cell also agreed at the full resampling budgets. Matching the compiled model, data, seeds and four-chain settings gave identical posterior means and interval endpoints for both priors in one cell per design. These are numerical checks on selected fits.

**K=5 saved results.** The summary check reads all 2,250,000 class rows from the ten compressed tables. It reproduces all 450 combinations of scenario, sample size and method. Availability counts match exactly. The maximum absolute difference across L1 error, vector RMSE, coverage, mean width and coverage Monte Carlo standard error is below `3e-16` after converting percentages to fractions.

Generating fresh samples from seeds is a separate check. The [paired input checks](k5_reference_validation.json) matched all 50,000 target vectors, all 50,000 calibration tables and all 250,000 seed values between the package and study scripts in the same numerical environment. The saved files contain estimates and intervals, without the underlying sample tables. The table counts newly simulated point vectors differing from their saved values by more than `1e-8` in at least one class.

| Method | Datasets checked | [NumPy 2.4.6](k5_archive_validation.json) | [NumPy 1.26.4](k5_archive_numpy126.json) |
|---|---:|---:|---:|
| CC | 50,000 | 2,153 | 3,339 |
| Labels | 50,000 | 174 | 61 |
| PPI | 50,000 | 2,261 | 3,339 |
| Matched MLE | 35,000 | 2,811 | 2,648 |

CC depends only on the target prediction counts. Differences in CC therefore establish that some reconstructed targets differ from the saved samples before optimization or interval estimation. The largest cluster of differences was the balanced, good-classifier scenario. Even a change from 0.2 to 0.20000000000000004 in a class probability can change the multinomial draw for a given seed. This sensitivity does not establish the exact cause of each saved discrepancy. Matching the integer seed alone cannot ensure exact replay. Use the saved tables to recover reported summaries. For new studies, retain the generated count tables and seed settings alongside estimates.

The two reports also compare all seven non-Bayesian methods on replication zero at N=m=500 for `balanced_good` and `sparse_and_skewed_good`. In each environment, nine of the 14 comparisons agreed within `1e-8` for both point estimates and endpoints. With NumPy 1.26.4, all seven shifted methods and the matched MLE and Labels agreed. The largest endpoint gap was 0.00925 for matched CCC. With NumPy 2.4.6, six matched methods and three shifted methods agreed. The largest endpoint gaps were 0.00368 for matched MLE and 0.00105 for shifted PPI. Neither environment reproduced both cells in full.

**K=20.** The [K=20 guide](k20.md#validation-and-interpretation) separates the full simulation input checks, selected full-budget method comparisons, and [two CCC interval discrepancies](k20_interval_validation.json). These checks do not rerun every posterior or establish repeated-sampling coverage.

### Repeat the K=5 checks

Use a local directory containing `multi_matched.py` and `multi_class_transfer.py`. The archive check also requires `plot_paper.py`, `data_manifest.json` and the compressed tables in `data/matched` and `data/label_shift`. The validation scripts check input file integrity and write reports to the selected output directory.

```bash
python validation/check_k5_reference.py \
  --reference-dir /path/to/k5-inputs --full-resampling --all-counts \
  --stan-directory output/k5-validation/stan \
  --output output/k5-validation/reference.json

python validation/check_k5_archive.py \
  --reference-dir /path/to/k5-inputs --points --refit \
  --output output/k5-validation/archive.json
```

Omit `--stan-directory` to skip posterior sampling. Omit `--full-resampling` and `--all-counts` for a quick check of one replication per cell. Omit `--points` and `--refit` to check only aggregation of the saved tables. The archive validator reports replay differences separately from summary agreement.
