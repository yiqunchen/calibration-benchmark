# K=5 paper code and saved results

This folder contains the current implementations of all nine methods, the
replication-level outputs used in the paper, and the script for its two main
figures and appendix figures. It is independent of the manuscript directory.

## Contents

- `multi_matched.py`: data generation and all nine methods under matched prevalences.
- `multi_class_transfer.py`: data generation and all nine methods under label shift.
- `data/matched/*.csv.gz`: seven matched scenarios, one copy of each output.
- `data/label_shift/*.csv.gz`: three label-shift scenarios.
- `plot_paper.py`: reads the raw outputs and regenerates all paper figures and summaries.
- `data_manifest.json`: checksums, dimensions and saved-output provenance.
- `requirements.txt`: dependencies; simulations additionally need an installed CmdStan toolchain.

Duplicate aliases, derived CSV summaries, generated figures, old plotting
scripts, notebooks, checkpoints and audit files are omitted. Generated files
are ignored by Git.

## Reproduce the paper figures

Use Python 3.10 or later. From this folder:

```bash
python -m pip install -r requirements.txt
python plot_paper.py
```

Plotting requires only NumPy, pandas, Matplotlib and Pillow; it does not import
Stan, rerun bootstrap fits or refit any estimator. It writes ten PDFs to
`figures/` and three summary CSVs plus a figure manifest to `derived/`.
Add `--previews` for PNGs and a contact sheet. Use `--output-dir PATH` and
`--summary-dir PATH` to choose other output locations.

The main figures retain all nine methods and show replication-level boxplots.
L1 error uses a logarithmic axis; coverage and interval width use linear axes.
The matched appendix figures have separate good, weak and asymmetric
classifier parts, all with numeric cell annotations. Appendix color scales
are shared across parts and with the label-shift results.

Point summaries require five finite estimates. Interval summaries require
all five availability flags and finite, ordered endpoints; endpoints outside
[0,1] are retained. Point and interval failures are excluded separately.
Coverage is the mean percentage of classes covered, and vector RMSE takes
the square root after summing squared errors over classes and averaging over
replications. All summaries and boxplot quantiles are recomputed from raw data.

## Methods

CSV identifiers are retained for compatibility; plots use the paper names.

| CSV identifier | Paper method | Interval |
|---|---|---|
| CC | Classify-and-count | Clopper–Pearson |
| Labels | Calibration proportions | Clopper–Pearson |
| PPI | Projected PPI | Projected percentile bootstrap |
| CCC | GAC | Percentile bootstrap |
| Shrinkage-CCC | GAC with shrinkage | Percentile bootstrap |
| MLE | MLE | Percentile bootstrap |
| Bayes | Bayesian quantification | Equal-tail posterior |
| Shrinkage-Bayes | Bayesian quantification with shrinkage | Equal-tail posterior |
| BMP | GAC with posterior propagation | Transformed-draw quantiles |

Both implementations use uniform completion for empty GAC rows. Matched MLE
uses uniform reverse-probability columns when a calibration prediction column
is empty. Label-shift MLE fits prevalence and the confusion matrix jointly;
empty rows remain free. Its strengthened optimizer retains seven original
starts, adds seven interior starts, and includes the original fit in bootstrap
refits. `mle_estimate(V, C, alternating=True)` also performs alternating block
optimization before joint polishing. Multistart and alternating optimization
do not guarantee a global maximum; numerical tie-breaking can still fail.

Shrinkage uses row strength 20 and a 0.95 diagonal anchor. Bootstrap intervals
use 1500 independent target/calibration resample pairs of the original sample
sizes, with replacement; at least 1200 fits must succeed. Posterior propagation
attempts 4000 draws and requires more than 3000 successful corrections. Both
joint Bayesian methods use four chains with 2000 warm-up and 4000 retained
draws per chain; each prevalence component requires rank R-hat < 1.01 and
bulk ESS >= 400. All successful accepted draws are summarized; failures are
not redrawn.

To run fresh simulations after installing CmdStan:

```bash
python multi_matched.py
python multi_class_transfer.py
```

These run the full default simulation and write timestamped directories under
`results/`; they do not replace the bundled paper outputs. The label-shift
runner also supports `--reps`, `--rep-start`, `--workers` and `--output`.

## Saved-output scope and provenance

Each scenario has five sample-size settings and 1000 replications, with nine
methods and five class rows per replication: 225,000 rows per file, 2,250,000
rows overall, representing 50,000 datasets. The 12 columns are:

```text
scenario,N,m_calibration,rep,method,class,p_true,estimate,ci_low,ci_high,interval_available,failure_reason
```

The matched scenarios cover balanced/good, skewed/good, sparse/good,
skewed/weak, sparse/weak, skewed/asymmetric and sparse/asymmetric classifiers.
Label-shift scenarios use sparse target and skewed calibration prevalences
with the good, weak and asymmetric classifiers. The sample-size pairs are
(N,m) = (5000,1000), (5000,500), (5000,100), (500,1000), (500,500).

Compression is lossless: the manifest records each original CSV checksum,
and the plotting script verifies it. PPI outputs include the projected point
and projected-bootstrap interval update. Other saved methods, including the
Bayesian fits, were retained. **The saved paper outputs have not been rerun
with the latest strengthened label-shift MLE optimizer.** The implementation
is updated for future runs; plotting deliberately reproduces the saved results.
Full posterior draws and simulation input counts are not bundled.
