"""Preliminary random-calibration comparison; reuse repository E0-E3 unchanged."""
from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import prevalence_k5_parallel as original

SCENARIOS = {
    "balanced_good": [0.20, 0.20, 0.20, 0.20, 0.20],
    "skewed_good": [0.50, 0.20, 0.15, 0.10, 0.05],
}
N, M_CAL, NCAL = 1500, 750, 150
BOOTSTRAP_DRAWS, COMPONENT_DRAWS, SEED = 1500, 4000, 2026
METHODS = ["E0", "E1", "E2", "E3", "MLE", "PPI", "Labels"]
Z = norm.ppf(0.975)


def configure_original(scenario):
    """Settings match the five-class notebook; no Stan model is initialized."""
    original.K = 5
    original.P_TRUE = np.array(SCENARIOS[scenario])
    original.M_TRUE = np.full((5, 5), 0.0375)
    np.fill_diagonal(original.M_TRUE, 0.85)
    original.Q_TRUE = original.M_TRUE.T @ original.P_TRUE
    original.SEED = SEED
    original.ALPHA = 0.05
    original.INTERVAL_PROBS = (0.025, 0.975)
    original.BOOTSTRAP_DRAWS = BOOTSTRAP_DRAWS
    original.E3_COMPONENT_DRAWS = COMPONENT_DRAWS
    original.ALPHA_COMPONENT = np.ones(5)
    anchor = np.full((5, 5), 0.0125)
    np.fill_diagonal(anchor, 0.95)
    original.ETA_SHRINK = 20 * anchor
    original.SOLVER_TOL = 1e-10
    original.RAW_RANK_TOL = 1e-12


def mle_estimate(V, C):
    """Write-up §§1.8: saturated joint MLE and plug-in asymptotic covariance.

    A calibration-empty column with positive target mass makes prevalence
    nonunique: return unavailable, without smoothing or regenerating the data.
    Columns absent in both samples contribute zero and can be ignored.
    """
    V, C = np.asarray(V, float), np.asarray(C, float)
    N, m, k = V.sum(), C.sum(), len(V)
    columns = C.sum(axis=0)
    if np.any((columns == 0) & (V > 0)):
        return np.full(k, np.nan), np.full((k, k), np.nan), "nonunique_empty_column"
    B = np.divide(C, columns, out=np.zeros_like(C), where=columns > 0)
    pooled = (V + columns) / (N + m)
    p = B @ pooled
    A = (B * pooled) @ B.T
    covariance = (A - np.outer(p, p)) / (N + m) + (np.diag(p) - A) / m
    return p, covariance, "ok"


def ppi_estimate(V, C):
    """Write-up §§1.9: raw, unprojected PPI and its plug-in covariance."""
    V, C = np.asarray(V, float), np.asarray(C, float)
    N, m = V.sum(), C.sum()
    qt, pc, qc, J = V / N, C.sum(1) / m, C.sum(0) / m, C / m
    correction = pc - qc
    omega_t = np.diag(qt) - np.outer(qt, qt)
    omega_c = (np.diag(pc) + np.diag(qc) - J - J.T
               - np.outer(correction, correction))
    return qt + correction, omega_t / N + omega_c / m, "ok"


def wald_result(result):
    estimate, covariance, status = result
    diagonal = np.diag(covariance)
    if np.any(diagonal < -1e-12):
        raise ArithmeticError("Negative estimated variance beyond roundoff.")
    se = np.sqrt(np.maximum(diagonal, 0))
    return dict(estimate=estimate, ci_low=estimate - Z * se,
                ci_high=estimate + Z * se, status=status,
                interval_target="p", interval_method="untruncated plug-in Wald",
                draws_requested=0, draws_usable=0)


def run_one(task):
    scenario, rep = task
    configure_original(scenario)
    seeds = original.replicate_seeds(N, M_CAL, rep)
    V, C = original.generate_counts(N, M_CAL, np.random.default_rng(seeds["data"]))
    estimates = original.estimate_e0_e3(
        V, C, np.random.default_rng(seeds["bootstrap"]),
        np.random.default_rng(seeds["E3"]))
    estimates["MLE"] = wald_result(mle_estimate(V, C))
    estimates["PPI"] = wald_result(ppi_estimate(V, C))
    lo, hi = original.clopper_pearson(C.sum(1), M_CAL)
    estimates["Labels"] = dict(estimate=C.sum(1) / M_CAL, ci_low=lo, ci_high=hi,
                               status="ok", interval_target="p",
                               interval_method="marginal Clopper-Pearson",
                               draws_requested=0, draws_usable=0)
    sample_id = f"{scenario}_N{N}_m{M_CAL}_r{rep:04d}"
    count = dict(sample_id=sample_id, scenario=scenario, rep=rep, N=N,
                 m_calibration=M_CAL, ncal=NCAL)
    count.update({"seed_" + key: seed for key, seed in seeds.items()})
    for i in range(5):
        count[f"V_{i+1}"] = int(V[i])
        count[f"n_{i+1}"] = int(C[i].sum())
        for j in range(5):
            count[f"C_{i+1}_{j+1}"] = int(C[i, j])
    rows = []
    for method in METHODS:
        r = estimates[method]
        for i in range(5):
            rows.append(dict(
                sample_id=sample_id, scenario=scenario, rep=rep, N=N,
                m_calibration=M_CAL, ncal=NCAL, method=method, class_id=i+1,
                p_true=original.P_TRUE[i], q_true=original.Q_TRUE[i],
                estimate=float(r["estimate"][i]), ci_low=float(r["ci_low"][i]),
                ci_high=float(r["ci_high"][i]), status=r["status"],
                interval_target=r["interval_target"], interval_method=r["interval_method"],
                draws_requested=r["draws_requested"], draws_usable=r["draws_usable"]))
    return count, rows


def summarize(results):
    rows = []
    for (scenario, method, cls), g in results.groupby(["scenario", "method", "class_id"]):
        valid_point = np.isfinite(g.estimate)
        valid_ci = np.isfinite(g.ci_low) & np.isfinite(g.ci_high) & (g.ci_low <= g.ci_high)
        e = (g.estimate - g.p_true)[valid_point].to_numpy()
        covered = ((g.ci_low <= g.p_true) & (g.p_true <= g.ci_high))[valid_ci]
        coverage = covered.mean() if valid_ci.any() else np.nan
        rows.append(dict(scenario=scenario, method=method, class_id=cls,
                         p_true=g.p_true.iloc[0], replications=len(g),
                         valid_points=int(valid_point.sum()), valid_intervals=int(valid_ci.sum()),
                         bias=np.mean(e) if len(e) else np.nan,
                         bias_mcse=np.std(e, ddof=1)/np.sqrt(len(e)) if len(e)>1 else np.nan,
                         rmse=np.sqrt(np.mean(e**2)) if len(e) else np.nan,
                         coverage=coverage,
                         coverage_mcse=np.sqrt(coverage*(1-coverage)/valid_ci.sum()) if valid_ci.any() else np.nan,
                         mean_width=(g.ci_high-g.ci_low)[valid_ci].mean(),
                         point_failure_rate=1-valid_point.mean(), interval_failure_rate=1-valid_ci.mean(),
                         outside_rate=((g.estimate < 0) | (g.estimate > 1))[valid_point].mean()))
    return pd.DataFrame(rows)


def paired_comparisons(results):
    rows = []
    for (scenario, cls), g in results.groupby(["scenario", "class_id"]):
        estimates = g.pivot(index="rep", columns="method", values="estimate")
        squared = (estimates-g.p_true.iloc[0])**2
        for comparator in ["E0", "E1", "E2", "E3", "PPI", "Labels"]:
            differences = (squared.MLE-squared[comparator]).dropna()
            rows.append(dict(scenario=scenario, class_id=cls, comparison="MLE minus " + comparator,
                             paired_reps=len(differences), mse_difference=differences.mean(),
                             mse_difference_mcse=differences.std(ddof=1)/np.sqrt(len(differences))))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.reps < 2 or args.workers < 1:
        parser.error("Require reps >= 2 and workers >= 1.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Output directory must be empty; choose a new --output path.")
    config = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                  scenarios=SCENARIOS, N=N, m_calibration=M_CAL, ncal=NCAL,
                  M_diagonal=0.85, M_off_diagonal=0.0375,
                  replications_per_scenario=args.reps, seed=SEED, workers=args.workers,
                  bootstrap_draws=BOOTSTRAP_DRAWS, component_draws=COMPONENT_DRAWS,
                  lambda_shrinkage=20, anchor_diagonal=0.95, anchor_off_diagonal=0.0125,
                  confidence_level=0.95, methods=METHODS,
                  sampling="independent same-population random calibration; fixed total m",
                  seed_scheme="Repository SeedSequence([2026,N,m,rep]).spawn(5); same recipe for each scenario",
                  mle_empty_column_policy="unavailable when calibration column empty and target count positive",
                  wald_policy="write-up plug-in covariance; no point or interval truncation",
                  existing_methods="Direct calls to scripts/prevalence_k5_parallel.py, E0-E3 unchanged",
                  omitted_methods="E4/E5: require Stan installation and posterior fits",
                  software=dict(python=platform.python_version(), numpy=np.__version__,
                                scipy=scipy.__version__, pandas=pd.__version__),
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__), ROOT / "scripts/prevalence_k5_parallel.py",
                                           ROOT / "notebooks/prevalence_k5_random_calibration_stan.ipynb"]})
    def save_config():
        (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_config()
    tasks = [(scenario, rep) for scenario in SCENARIOS for rep in range(args.reps)]
    started = time.monotonic()
    counts, results = [], []
    completed = 0
    def flush():
        if counts:
            for records, name in [(counts, "simulated_counts.csv"), (results, "replicate_results.csv")]:
                dest = output / name
                pd.DataFrame(records).to_csv(dest, mode="a", header=not dest.exists(), index=False)
            counts.clear(); results.clear()
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count, rows in pool.map(run_one, tasks, chunksize=1):
                counts.append(count); results.extend(rows); completed += 1
                if completed % 50 == 0 or completed == len(tasks):
                    flush()
                    config.update(completed_datasets=completed, elapsed_seconds=time.monotonic()-started)
                    save_config()
                    print(f"{completed}/{len(tasks)} datasets saved; {config['elapsed_seconds']:.1f}s", flush=True)
        frame = pd.read_csv(output / "replicate_results.csv")
        assert len(frame) == len(tasks)*len(METHODS)*5
        assert not frame.duplicated(["sample_id", "method", "class_id"]).any()
        summarize(frame).to_csv(output / "summary.csv", index=False)
        paired_comparisons(frame).to_csv(output / "paired_comparisons.csv", index=False)
        config["status"] = "complete"
    except BaseException:
        flush()
        config["status"] = "failed_or_interrupted"
        raise
    finally:
        config.update(completed_datasets=completed, elapsed_seconds=time.monotonic()-started)
        save_config()


if __name__ == "__main__":
    main()
