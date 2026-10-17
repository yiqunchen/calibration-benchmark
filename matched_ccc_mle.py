"""Run 1,000 matched simulations per scenario and sample-size setting.

Each scenario produces a CSV of class-specific CCC/MLE estimates and intervals.
Failure reasons:
  empty_calibration_class: a true-class calibration row has n_i = 0.
  nonunique_empty_column: a calibration column is empty but target V_j > 0.
  bootstrap_insufficient_usable: fewer than 1,000 usable CCC bootstrap draws.
  wald_out_of_range: a matched-MLE Wald endpoint is outside [0, 1].
A blank failure_reason means both the point estimate and that class's interval
are available. Interval failure leaves the point estimate unchanged.
"""

import csv
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm

# Matched DGP and CCC/MLE settings.
SEED = 2026
K = 5
P_SCENARIOS = {
    "balanced": np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=float),
    "skewed": np.array([0.50, 0.20, 0.15, 0.10, 0.05], dtype=float),
    "sparse": np.array([0.80, 0.08, 0.05, 0.04, 0.03], dtype=float),
}
M_GOOD = np.full((K, K), 0.0375, dtype=float)
np.fill_diagonal(M_GOOD, 0.85)
M_WEAK = np.full((K, K), 0.1375, dtype=float)
np.fill_diagonal(M_WEAK, 0.45)
M_ASYMMETRIC = np.array(
    [
        [0.85, 0.06, 0.04, 0.03, 0.02],
        [0.12, 0.65, 0.15, 0.05, 0.03],
        [0.08, 0.20, 0.55, 0.12, 0.05],
        [0.10, 0.05, 0.15, 0.45, 0.25],
        [0.15, 0.05, 0.10, 0.30, 0.40],
    ],
    dtype=float,
)
M_SCENARIOS = {
    "good": M_GOOD,
    "weak": M_WEAK,
    "asymmetric": M_ASYMMETRIC,
}
SCENARIOS = {
    "balanced_good": ("balanced", "good"),
    "skewed_good": ("skewed", "good"),
    "sparse_good": ("sparse", "good"),
    "skewed_weak": ("skewed", "weak"),
    "sparse_weak": ("sparse", "weak"),
    "skewed_asymmetric": ("skewed", "asymmetric"),
    "sparse_asymmetric": ("sparse", "asymmetric"),
}
SAMPLE_SIZE_SETTINGS = (
    (5000, 1000),
    (5000, 500),
    (5000, 100),
    (500, 500),
    (500, 1000),
)
N_REPS = 5
BOOTSTRAP_DRAWS = 1500
CCC_BOOTSTRAP_MIN_USABLE = 1000
CONFIDENCE_LEVEL = 0.95
ALPHA = 1.0 - CONFIDENCE_LEVEL
INTERVAL_PROBS = (ALPHA / 2.0, 1.0 - ALPHA / 2.0)
Z = norm.ppf(1.0 - ALPHA / 2.0)
SOLVER_TOL = 1e-10
SEED_NAMES = ("data", "bootstrap")

OUTPUT_BASE = Path(__file__).resolve().parent / "results" / 'matched_ccc_mle'
METHODS = ("CCC", "MLE")

def generate_counts(
    n_target: int,
    m_calibration: int,
    prevalence,
    matrix,
    rng: np.random.Generator,
):
    """Generate independent target and same-population calibration counts."""
    target_prediction = matrix.T @ prevalence
    target = rng.multinomial(n_target, target_prediction)
    calibration = rng.multinomial(
        m_calibration, (prevalence[:, None] * matrix).ravel()
    ).reshape(K, K)
    return target, calibration


def simplex_least_squares_single(q, matrix):
    """Minimize residual on the simplex, breaking ties by minimum parameter norm."""
    design_matrix = np.asarray(matrix, dtype=float).T
    q = np.asarray(q, dtype=float)
    best = np.zeros(K)
    best[0] = 1.0
    best_loss = float(np.sum((design_matrix @ best - q) ** 2))
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            indices = np.asarray(support, dtype=int)
            block = design_matrix[:, indices]
            if size == 1:
                weights = np.ones(1)
            else:
                affine_design = block[:, :-1] - block[:, [-1]]
                free = np.linalg.lstsq(
                    affine_design, q - block[:, -1], rcond=None
                )[0]
                weights = np.r_[free, 1.0 - free.sum()]
            if weights.min() < -SOLVER_TOL:
                continue
            weights = np.maximum(weights, 0.0)
            weights /= weights.sum()
            candidate = np.zeros(K)
            candidate[indices] = weights
            loss = float(np.sum((design_matrix @ candidate - q) ** 2))
            if loss < best_loss:
                best, best_loss = candidate, loss
    # Full rank gives a unique residual minimizer; rank is not a failure gate.
    if np.linalg.matrix_rank(design_matrix) == K:
        return best

    fitted = design_matrix @ best
    equality_matrix = np.vstack((design_matrix, np.ones((1, K))))
    equality_target = np.r_[fitted, 1.0]
    minimum_norm = None
    minimum_norm_squared = np.inf
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            indices = np.asarray(support, dtype=int)
            weights = np.linalg.lstsq(
                equality_matrix[:, indices], equality_target, rcond=None
            )[0]
            if (weights.min() < -SOLVER_TOL
                    or not np.allclose(
                        equality_matrix[:, indices] @ weights,
                        equality_target,
                        atol=SOLVER_TOL,
                        rtol=SOLVER_TOL,
                    )):
                continue
            weights = np.maximum(weights, 0.0)
            weights /= weights.sum()
            candidate = np.zeros(K)
            candidate[indices] = weights
            norm_squared = float(candidate @ candidate)
            if norm_squared < minimum_norm_squared:
                minimum_norm = candidate
                minimum_norm_squared = norm_squared
    if minimum_norm is None:
        raise RuntimeError("No feasible minimum-norm simplex fit was found.")
    return minimum_norm



def constrained_correction(q, matrix):
    """Use the inverse solution when feasible, otherwise constrained least squares."""
    try:
        raw = np.linalg.solve(matrix.T, q)
    except np.linalg.LinAlgError:
        return simplex_least_squares_single(q, matrix)
    if np.all(raw >= -SOLVER_TOL) and abs(raw.sum() - 1.0) <= SOLVER_TOL:
        clean = np.maximum(raw, 0.0)
        return clean / clean.sum()
    return simplex_least_squares_single(q, matrix)


def mle_estimate(target, calibration):
    """Compute the matched MLE and its plug-in marginal variances."""
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    n_target = target.sum()
    m_calibration = calibration.sum()
    predicted_totals = calibration.sum(axis=0)
    if np.any((predicted_totals == 0) & (target > 0)):
        return np.full(K, np.nan), np.full(K, np.nan), "nonunique_empty_column"
    reverse_probabilities = np.divide(
        calibration, predicted_totals, out=np.zeros_like(calibration),
        where=predicted_totals > 0,
    )
    pooled_prediction = (target + predicted_totals) / (n_target + m_calibration)
    estimate = reverse_probabilities @ pooled_prediction
    variance = (
        ((reverse_probabilities - estimate[:, None]) ** 2) @ pooled_prediction
        / (n_target + m_calibration)
        + (reverse_probabilities * (1.0 - reverse_probabilities)) @ pooled_prediction
        / m_calibration
    )
    return estimate, variance, "ok"


def estimate_mle(target, calibration):
    """Keep untruncated Wald intervals only for components within [0, 1]."""
    estimate, variance, point_status = mle_estimate(target, calibration)
    standard_error = np.sqrt(variance)
    ci_low = estimate - Z * standard_error
    ci_high = estimate + Z * standard_error
    in_range = (ci_low >= 0.0) & (ci_high <= 1.0)
    interval_status = np.where(in_range, "ok", "wald_out_of_range").astype(object)
    if point_status != "ok":
        interval_status[:] = "not_available_point_failure"
    return dict(
        estimate=estimate, ci_low=np.where(in_range, ci_low, np.nan),
        ci_high=np.where(in_range, ci_high, np.nan), point_status=point_status,
        interval_status=interval_status,
    )


def estimate_ccc(target, calibration, bootstrap_rng):
    """CCC with two-sample percentile bootstrap intervals and a usable-draw threshold."""
    n_target = int(target.sum())
    m_calibration = int(calibration.sum())
    qhat = target / n_target
    label_counts = calibration.sum(axis=1)
    point_status = "empty_calibration_class" if np.any(label_counts == 0) else "ok"
    estimate = (np.full(K, np.nan) if point_status != "ok" else
                constrained_correction(qhat, calibration / label_counts[:, None]))

    # Preserve the original order and number of random draws.
    target_bootstrap = bootstrap_rng.multinomial(n_target, qhat, size=BOOTSTRAP_DRAWS)
    calibration_bootstrap = bootstrap_rng.multinomial(
        m_calibration, (calibration / m_calibration).ravel(), size=BOOTSTRAP_DRAWS,
    ).reshape(-1, K, K)
    row_totals = calibration_bootstrap.sum(axis=2)
    usable = np.all(row_totals > 0, axis=1)
    used = int(usable.sum())
    if point_status != "ok":
        interval_status = "not_available_point_failure"
    elif used < CCC_BOOTSTRAP_MIN_USABLE:
        interval_status = "bootstrap_insufficient_usable"
    else:
        interval_status = "ok"

    ci_low, ci_high = np.full(K, np.nan), np.full(K, np.nan)
    if interval_status == "ok":
        draws = np.array([
            constrained_correction(t / n_target, c / totals[:, None])
            for t, c, totals in zip(target_bootstrap[usable],
                                    calibration_bootstrap[usable], row_totals[usable])
        ])
        ci_low, ci_high = np.quantile(draws, INTERVAL_PROBS, axis=0)
    return dict(
        estimate=estimate, ci_low=ci_low, ci_high=ci_high, point_status=point_status,
        interval_status=np.full(K, interval_status),
        draws_usable=used,
    )


def seed_map(n_target, m_calibration, rep):
    streams = np.random.SeedSequence([SEED, n_target, m_calibration, rep]).spawn(len(SEED_NAMES))
    return {name: int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
            for name, stream in zip(SEED_NAMES, streams)}


RESULT_COLUMNS = (
    "scenario", "setting", "N", "m_calibration", "rep", "method", "class", "p_true",
    "pi_hat", "lower", "upper", "B_usable", "failure_reason",
)


def run_replicate(scenario, setting, n_target, m_calibration, rep):
    p_name, matrix_name = SCENARIOS[scenario]
    p, matrix = P_SCENARIOS[p_name], M_SCENARIOS[matrix_name]
    seeds = seed_map(n_target, m_calibration, rep)
    target, calibration = generate_counts(
        n_target, m_calibration, p, matrix, np.random.default_rng(seeds["data"])
    )
    rows = []
    for method in METHODS:
        result = (estimate_ccc(target, calibration, np.random.default_rng(seeds["bootstrap"]))
                  if method == "CCC" else estimate_mle(target, calibration))
        for j in range(K):
            status = (result["point_status"] if result["point_status"] != "ok"
                      else result["interval_status"][j])
            rows.append(dict(
                scenario=scenario, setting=setting, N=n_target, m_calibration=m_calibration,
                rep=rep, method=method, **{"class": j + 1}, p_true=p[j],
                pi_hat=result["estimate"][j], lower=result["ci_low"][j],
                upper=result["ci_high"][j],
                B_usable=result["draws_usable"] if method == "CCC" else "",
                failure_reason="" if status == "ok" else status,
            ))
    return rows


def run_simulation():
    output = OUTPUT_BASE / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True)
    total = len(SCENARIOS) * len(SAMPLE_SIZE_SETTINGS) * N_REPS
    print(f"Running {total} datasets ({N_REPS} per scenario/setting). Output: {output}", flush=True)
    for scenario in SCENARIOS:
        with (output / f"{scenario}.csv").open("w", newline="", encoding="utf-8", buffering=1) as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            for index, (n_target, m_calibration) in enumerate(SAMPLE_SIZE_SETTINGS, start=1):
                print(f"{scenario} C{index}: 0/{N_REPS}", flush=True)
                for rep in range(N_REPS):
                    writer.writerows(run_replicate(
                        scenario, f"C{index}", n_target, m_calibration, rep
                    ))
                    if (rep + 1) % 50 == 0 or rep + 1 == N_REPS:
                        print(f"{scenario} C{index}: {rep + 1}/{N_REPS}", flush=True)
    print(f"Completed {total} datasets: {output}", flush=True)
    return output


if __name__ == "__main__":
    run_simulation()
