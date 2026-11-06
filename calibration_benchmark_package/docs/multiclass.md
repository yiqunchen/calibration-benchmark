# K-class prevalence estimation

Use the K-class estimator when the quantity of interest is a vector of class fractions. Import it from `calibration_benchmark.multiclass`. The [package README](../README.md) shows both binary and K-class calls.

```python
from calibration_benchmark.multiclass import estimate_prevalence

fit = estimate_prevalence([49, 33, 18], [[32, 3, 1], [4, 19, 2], [2, 2, 11]],
                          method="mle", population="matched", rng=2026)
print(fit.classes, fit.estimate, fit.ci_lower, fit.ci_upper, fit.status)
```

Each column of the calibration matrix and each entry of the target vector refers to the same predicted class. Rows of calibration refer to true classes. Results use zero-based class indices in input order. Supply independent samples and a fixed classifier. Under matched sampling, calibration and target share prevalence and the confusion matrix. Use `population="label_shift"` for distinct prevalences with the same class-conditional prediction probabilities. Site-specific changes in these probabilities violate both models.

| Method | Paper identifier | Estimate and marginal interval |
|---|---|---|
| classify_count | CC | Target prediction fractions with Clopper–Pearson bounds for predicted fractions. Calibration is optional. |
| labels | Labels | Observed calibration label fractions with Clopper–Pearson bounds. Under shift these describe the calibration population. |
| ppi | PPI | Target predictions plus the average source label-minus-prediction residual. Paper protocol projects the point and bootstrap fits onto the simplex. K20 uses raw estimates and untruncated Wald bounds. Under shift this is a comparison baseline. |
| constrained_bootstrap | CCC | Generalized adjusted count (GAC) solves simplex least squares with a minimum-norm tie-break. Percentile bootstrap. Empty calibration rows use uniform probabilities. |
| shrinkage_bootstrap | Shrinkage-CCC | GAC after adding row pseudocounts. Default row strength is 20 and anchor diagonal is 0.95. |
| moment_propagation | BMP | Propagate independent Dirichlet draws of the target predictive distribution and confusion rows through GAC. Report their mean and equal-tail quantiles. |
| mle | MLE | Matched MLE uses pooled predicted frequencies and reverse probabilities, completing empty calibration columns uniformly. Label-shift MLE jointly fits target prevalence and confusion rows. Percentile bootstrap for both. |
| bayes_weak | Bayes | Stan joint model with uniform Dirichlet priors, posterior mean and equal-tail credible intervals. |
| bayes_shrinkage | Shrinkage-Bayes | Same Stan likelihood with the row-shrinkage prior for the confusion matrix. |

The matched Bayesian likelihood includes the calibration true-class totals as prevalence observations. The transfer model omits that factor. Stan defaults are four chains, 2,000 warmup and 4,000 retained draws per chain, with target acceptance 0.9 or 0.99 for shrinkage. Each prevalence component must have finite rank R-hat below 1.01 and bulk ESS at least 400. If any component fails either check, the fit reports `sampler_diagnostic_flag` and returns unavailable estimates and bounds for all classes. Divergences and tree-depth hits are reported separately. CmdStan setup follows the package README. `stan_directory` keeps chain CSVs in independent fit folders. Otherwise only the compiled model is cached.

The dispatcher accepts the descriptive names and the paper identifiers. `interval=None` returns point estimates alone. Bootstrap intervals ordinarily require at least 80% of all requested attempts (1,200 of 1,500 by default). BMP requires strictly more than 75% (over 3,000 of 4,000). Numerical failures remain in diagnostics. Bounds are componentwise and need not form simultaneous intervals or sum to one.

`protocol="auto"` uses the K=5 paper rules for dimensions other than 20 and the K=20 implementation at 20. Choose `"paper"` or `"k20"` explicitly to hold the method definition fixed when comparing across dimensions. K20 transfer GAC requires every bootstrap fit to succeed, and its transfer MLE uses the original multistarts without the K=5 interior or original-fit bootstrap starts. The scalable K20 active-set solver handles all dimensions. For the paper transfer MLE, set `mle_alternating=True` for optional alternating updates before polishing the original-data fit. The transfer MLE’s nonsaturated multistart optimization is numerical and may fail or be expensive.

The implementation is adapted from group revision `8eb3c4db5dfbbd4137ff4d5bd466876645b593e9`, in `k=5-random-calibration/multi_matched.py`, `k=5-random-calibration/multi_class_transfer.py`, `k20/k20_matched.py`, and `k20/k20_transfer.py`. All package calculations run independently of a group checkout.

## Validation scope

On test counts at K=5 and K=20, all seven non-Stan methods agreed with the programs from that revision under matched and label-shift sampling (absolute tolerance 2e-10). For the K=20 bootstrapped methods, the comparison replays the same 12 paired target and calibration resamples, since NumPy versions can produce different multinomial samples with the same integer seed. Method checks cover a nonsaturated transfer MLE, empty calibration rows and columns, and minimum-norm fitting for a singular matrix. At K=5, real CmdStan 2.35.0 runs for weak and shrinkage priors in both populations agreed with the group sampler’s means and interval endpoints to the same tolerance (four chains, 600 warmup and 1,000 retained draws per chain, seed 777).

For replicate 0 at N=m=500, replay of the scripts at that revision matched the tested non-Stan fits in the balanced/good matched and sparse/skewed good transfer cells to floating-point precision (all seven matched methods and six transfer methods, excluding transfer MLE in this archive spot check). Against the saved CSVs, the largest absolute difference among these estimates and endpoints was 0.00368 for matched MLE and 0.00105 for transfer PPI. Transfer GAC and shrinkage-GAC endpoints also differed. No full archive replay or population-wide coverage study was run.
