# Validation record

## Binary bootstrap interval coverage

We compared the strict (`fail`), 80% (`min_80pct`), and finite-draw (`omit`) rules before choosing the 80% default. Each policy used the same data and the same 1,500 bootstrap resamples. Each of the 54 settings had 2,000 independently generated datasets, for 108,000 datasets total. We tested both constrained and shrinkage bootstrap (strength 20, anchor error 0.05) with nominal 95% intervals and seed 20261105. The random-calibration grid comprised 16 R1–R4 settings. The stratified grid comprised all 36 B1–B4 settings in the original CI notebook. The two additional random-calibration stress settings used 500 target cases each. These were fresh simulations using NumPy 2.4.6.

The table shows the **constrained bootstrap**. Conditional coverage and mean width use returned intervals. Coverage over all requests counts a missing interval as a miss. Width is measured on the prevalence scale from 0 to 1.

| Setting | Policy | Intervals returned / requested | Conditional coverage | Coverage over all requests | Mean width |
|---|---|---:|---:|---:|---:|
| Random paper grid | Strict | 31,999 / 32,000 | 94.74% | 94.74% | 0.1631 |
| Random paper grid | 80% | 32,000 / 32,000 | 94.74% | 94.74% | 0.1631 |
| Fixed-quota paper grid | Strict | 70,938 / 72,000 | 94.48% | 93.09% | 0.2345 |
| Fixed-quota paper grid | 80% | 72,000 / 72,000 | 94.46% | 94.46% | 0.2380 |
| Rare class (5% prevalence, 100 calibration cases, f=0.10, t=0.80) | Strict | 275 / 2,000 | 96.73% | 13.30% | 0.1687 |
| Rare class | 80% | 1,923 / 2,000 | 95.58% | 91.90% | 0.2129 |
| Weak classifier (30% prevalence, 30 calibration cases, f=0.45, t=0.55) | Strict | 19 / 2,000 | 84.21% | 0.80% | 0.4959 |
| Weak classifier | 80% | 1,919 / 2,000 | 99.01% | 95.00% | 0.9674 |

The 80% rule restored 1,062 fixed-quota intervals. Of those newly available intervals, 983 covered the true prevalence (92.56%). The fixed-quota average width increased from 23.45 to 23.80 percentage points. In the weak-classifier stress case the mean width reached 96.74 points, so the high conditional coverage came with little precision. In the rare-class case `omit` returned 61 additional intervals beyond the 80% rule, of which 52 covered. The 80% cutoff follows the K-class convention and puts a minimum on how many successful draws can determine the quantiles. This study compared three policies and did not optimize the cutoff.

For **shrinkage bootstrap**, the 80% rule returned two more intervals across the 52 paper settings. Conditional coverage was 94.66% across the random grid and 91.56% across the fixed-quota grid. The lowest fixed-quota result was B3 (higher false-positive rate) with 5,000 targets and 100 calibration cases per class. Coverage there was 79.39% under the strict rule and 79.40% under the 80% rule. This undercoverage persisted under all three policies and merits separate study of the shrinkage estimator.

The CSV includes the three policies, both methods, all denominators and per-cell Monte Carlo standard errors. At 95% coverage with 2,000 returned intervals, one Monte Carlo standard error is about 0.49 percentage points. [Cell-level results](binary_bootstrap_coverage.csv)

## Binary and K-class package checks

We compared the multiclass estimator with the matched and label-shift K=5 study programs. In 118 non-Stan comparisons, point estimates and interval endpoints agreed within `2e-14`, including which values were unavailable. Classwise availability flags, failure reasons, and all 14 warnings matched. The comparisons included solver and resampling errors, malformed draws, and the cutoffs of at least 1,200 of 1,500 bootstrap draws and strictly more than 3,000 of 4,000 component draws.

In 36 controlled Stan comparisons, the package and reference runners received the same simulated backend outcomes. Estimates, bounds, warnings, and failure reasons matched for both priors in both populations. Checks with real Stan sampling compared posterior means and intervals for both priors and populations. The simulation counts and projected PPI points and bounds were also checked against the study programs across all ten K=5 scenarios. [K-class validation](multiclass.md#validation-scope)

For K=5 and K=20, tests inject solver failures into matched and label-shift fits for CCC and shrinkage-CCC. They verify that both methods attempt all 1,500 fits, use every successful vector at or above 1,200 successes, and withhold interval bounds at 1,199. BMP requires at least 3,001 successful draws out of 4,000.

- The [two-class walkthrough](../examples/binary_with_multiclass.ipynb) checks class order, paired CCC intervals, projected PPI, label shift and minimum-norm selection for ties.
- The [K=5 checks](multiclass.md#validation-scope) compare estimators on identical counts and separately verify summaries of the saved results.
- The [K=20 checks](k20.md#validation-and-interpretation) cover all 1,000 matched and 500 shifted input datasets. Selected fits test the active-set correction solver and the opt-in Newton method for label-shift MLE. The [solver policy](multiclass.md#mle-solver-policy) describes the settings for direct calls and benchmarks.

## Stan default validation

Both random-calibration priors were sampled with CmdStan 2.35.0, CmdStanPy 1.3.2, ArviZ 0.23.4, seed 612, four chains and 3,000 retained draws per chain. Counts were `[7, 3]` and `[[8, 2], [1, 4]]`. The exact reference integrates the classifier rates and enumerates the latent target counts.

| Prior | Stan mean (exact) | Stan 95% interval (exact) | Max R-hat | Min bulk / tail ESS | Min BFMI |
|---|---|---|---:|---:|---:|
| Weak | 0.33595 (0.33417) | 0.14662–0.56410 (0.14687–0.55565) | 1.00049 | 8,467 / 6,264 | 0.974 |
| Shrinkage | 0.32391 (0.32409) | 0.15368–0.52346 (0.15291–0.52174) | 1.00033 | 9,473 / 5,853 | 0.970 |

Both fits passed the prespecified absolute tolerances of 0.006 for the mean and 0.015 for either endpoint, with zero divergences and zero maximum-tree-depth hits. The test suite repeats these checks through the default dispatcher when CmdStan is installed.

## Earlier binary archive checks

The values below were recorded in the earlier archive audit. The binary and CI walkthroughs explain how to repeat the comparisons.

- All **49 archive manifest files** verified, including available decompressed hashes.
- All **32,000 random count datasets** regenerated exactly from their source seeds.
- All **224,000 non-Bayesian positive-class fits** replayed under NumPy 1.26.4;
  comparing both classes gives **448,000 records**, with maximum absolute numeric
  difference **4.885e-14** from the saved results (tolerance 2e-12).
- Random summary tables recomputed from **576,000 stored result rows**; all 144
  aggregate rows match exactly in the tested replay environment. Paired MSE,
  clipping and diagnostic summaries also match within floating-point tolerance.
- All **64 retained Bayesian fit means/intervals**, spanning four chains per fit
  in 32 archives, independently recomputed with maximum difference **0**.
- Full historical E3 interval comparison rerun: **36 cells × 2,000 datasets**,
  or 72,000 datasets and 144,000 method rows. All **72 summary rows** match the
  saved study; maximum absolute difference **5.551e-17**.
- All **17 figure products** generated in both PNG and PDF. Original six products,
  four notebook-only products, and seven additions have checked data sources.
  Representative heatmap generators were missing and reconstructed from saved
  data/images; pixel identity is not claimed. Sample renders were visually reviewed.

The full non-Bayesian replay used Python 3.11.4, isolated NumPy 1.26.4,
SciPy 1.17.1, pandas 3.0.6, and Matplotlib 3.11.2. This controlled NumPy downgrade
did not replace the development environment. The full E3 rerun used the development
environment listed above. `docs/reproduction_validation.json` records archive
comparison metrics, and `docs/numpy_replay_diagnostic.json` records the RNG audit.

Under NumPy 2.4.6, some calibration multinomial bootstrap draws differ from the
original NumPy 1.26.4 run. The unchanged original source exhibits exactly the same
change, confirming an environment issue rather than a refactor discrepancy.

## Run the package checks

Run these commands from `calibration_benchmark_package/` after installing `.[dev]`.

```bash
python -m pytest
python -m ruff check src tests
python -m build
```

The Linux Python 3.12 CI job installs CmdStan and runs the method tests with real sampling. It reports statement and branch coverage for the full package, then enforces 90% on estimation, results, evaluation, and binary simulation. That second calculation excludes historical study runners, plotting, and reproduction helpers. CI also executes both reproduction walkthroughs and checks their numerical comparisons.

## Research validation still needed

The non-Bayesian portion of the full 32,000-dataset random production experiment
was replayed; the 64,000 Bayesian fits were not resampled. Full main historical
CIMH and shrinkage-sensitivity studies were not rerun; the package supplies runnable full configurations. No performance
ranking, coverage guarantee, or publication-ready Monte Carlo budget is claimed.
The Gibbs sampler was checked against exact small-data posteriors, but has not
been compared across the full archived Stan grid. Long-run mixing under very
weak calibration remains a research check. The raw corrected delta interval is
an asymptotic comparison; boundary/small-sample accuracy needs empirical study.

For the diagnostic definitions, see the [Stan posterior-analysis reference](https://mc-stan.org/docs/reference-manual/analysis.html)
and [Vehtari et al.'s rank-normalization and folding paper](https://arxiv.org/abs/1903.08008).
The implementation conservatively caps ESS at the number of retained draws.

See [methods.md](methods.md) for the scientific assumptions and numerical
failure policies, and [source_inventory.md](source_inventory.md) for source
conflicts and the separate random/stratified calculation contracts. The K-class API also supports label shift under a shared confusion matrix. [K-class guide](multiclass.md)
