# K-class prevalence estimation

Use the K-class estimator when the quantity of interest is a vector of class fractions. Import it from `calibration_benchmark.multiclass`. The [package README](../README.md) shows both binary and K-class calls.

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

The dispatcher accepts the descriptive names and the paper identifiers. `interval=None` returns point estimates alone. Intervals are marginal for each class. `fit.interval_available` and `fit.failure_reason` follow the input class order. A finite point can still be used when its interval is unavailable. In the matched study, a failed class interval retains its returned endpoints and a false availability flag. The label-shift study sets both failed endpoints to NaN. Both accept finite, ordered bounds outside [0, 1].

Bootstrap intervals use all successful draws when at least 80% of the requested draws succeed (1,200 of 1,500 by default). Below the cutoff, the original point estimate is retained with unavailable bounds. Each label-shift MLE bootstrap fit must return a prevalence vector on the simplex within the study's numerical tolerance. If some fits fail but enough succeed, the method issues a warning and uses all successful fits. BMP requires strictly more than 75% successful component draws (3,001 of 4,000 by default) to report either the mean or the interval. Neither method replaces a failed draw.

Methods with the same bootstrap budget share their resamples in each simulated dataset. If resampling fails, each affected method retains its original point and reports the shared failure. An error projecting the original PPI estimate propagates to the caller. An error projecting its bootstrap draws leaves the original estimate available. Stan sampling and diagnostic failures are recorded for the affected method. The runner reports divergences and tree-depth hits as warnings, and continues to other fits. Invalid arguments, model setup failures, and user interrupts propagate.

The GAC solver uses the study's simplex-face search through five classes. For larger vectors it solves the same constrained least-squares problem numerically, with a minimum-norm tie-break for nonunique solutions. The label-shift MLE includes interior starts and uses the original fit as an additional start for bootstrap refits. Set `mle_alternating=True` for optional alternating updates before polishing the original fit. The transfer MLE’s nonsaturated multistart optimization can be expensive and may fail.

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

The methods and scenarios follow `multi_matched.py` and `multi_class_transfer.py` at revision `45b853e`. The replication metrics and figure summaries follow `plot_paper.py` from the same directory. All package calculations run independently of a group checkout. [K=5 study sources](https://github.com/yiqunchen/calibration-benchmark/tree/45b853ecc5260b5fc46ba6d2373782cdc3438d90/k%3D5-random-calibration)

## Validation scope

On a fixed five-class count table, all seven non-Stan methods agreed with the matched and label-shift reference programs to within `2e-15` for every point estimate and endpoint (12 paired bootstrap draws, 16 component draws). For replication 0 in all ten K=5 scenarios, the generated counts matched the pinned study programs exactly. Projected PPI points and both endpoints agreed within `1e-14` using N=500, m=100, seed 2026 and 25 paired bootstrap draws. Package tests also cover empty calibration rows and columns, minimum-norm fitting for a singular matrix, and cases in which projection puts a class on the simplex boundary. An earlier K=5 validation compared CmdStan 2.35.0 posterior means and endpoints for both priors in both populations with the group implementations (absolute tolerance `2e-10`, four chains, 600 warmup and 1,000 retained draws per chain, seed 777).

The saved paper tables and the current scripts are distinct references. For replicate 0 at N=m=500, current-code replay matched the tested non-Stan fits in the balanced/good matched and sparse/skewed good transfer cells to floating-point precision (all seven matched methods and six transfer methods, excluding transfer MLE in this archive spot check). Against the saved CSVs, the largest absolute difference among these estimates and endpoints was 0.00368 for matched MLE and 0.00105 for transfer PPI. Transfer GAC and shrinkage-GAC endpoints also differed. No full archive replay or population-wide coverage study was run.
