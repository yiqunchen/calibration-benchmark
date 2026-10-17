import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import LinearConstraint, minimize

SEED = 2026
K = 5
N_REPS = 5
PROGRESS_EVERY = 50
Z = 1.959963984540054
# Only roundoff is allowed for the analytic inverse solution.
INVERSE_SIMPLEX_TOL = 32 * K * np.finfo(float).eps
# Feasibility tolerance for numerical SLSQP candidates, not a probability floor.
OPT_CONSTRAINT_TOL = 1e-8

P_SCENARIOS = {
    "sparse": np.array([0.80, 0.08, 0.05, 0.04, 0.03], dtype=float),
}
RHO = np.array([0.50, 0.20, 0.15, 0.10, 0.05], dtype=float)
M_GOOD = np.full((K, K), 0.0375, dtype=float)
np.fill_diagonal(M_GOOD, 0.85)
M_WEAK = np.full((K, K), 0.1375, dtype=float)
np.fill_diagonal(M_WEAK, 0.45)
M_ASYMMETRIC = np.array([
    [0.85, 0.06, 0.04, 0.03, 0.02],
    [0.12, 0.65, 0.15, 0.05, 0.03],
    [0.08, 0.20, 0.55, 0.12, 0.05],
    [0.10, 0.05, 0.15, 0.45, 0.25],
    [0.15, 0.05, 0.10, 0.30, 0.40],
], dtype=float)
M_SCENARIOS = {
    "good": M_GOOD,
    "weak": M_WEAK,
    "asymmetric": M_ASYMMETRIC,
}
SCENARIOS = {
    "sparse_and_skewed_good": ("sparse", "good"),
    "sparse_and_skewed_weak": ("sparse", "weak"),
    "sparse_and_skewed_asymmetric": ("sparse", "asymmetric"),
}
SAMPLE_SIZE_SETTINGS = (
    (5000, 1000),
    (5000, 500),
    (5000, 100),
    (500, 500),
    (500, 1000),
)
# Preserve the original five seed slots even though only data is now used.
SEED_NAMES = ("data", "bootstrap", "BMP", "Bayes", "Shrinkage-Bayes")
OUTPUT_BASE = Path(__file__).resolve().parent / "results" / "label_shift_mle_wald"


def seed_map(n_target, m_calibration, rep):
    streams = np.random.SeedSequence([SEED, n_target, m_calibration, rep]).spawn(len(SEED_NAMES))
    return {name: int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
            for name, stream in zip(SEED_NAMES, streams)}


def generate_counts(n_target, m_calibration, prevalence,
                    calibration_prevalence, matrix, rng):
    # Keep the original draw order: target first, then calibration.
    target = rng.multinomial(n_target, matrix.T @ prevalence)
    calibration = rng.multinomial(
        m_calibration, (calibration_prevalence[:, None] * matrix).ravel()
    ).reshape(K, K)
    return target, calibration


def log_likelihood(pi, matrix, target, calibration):
    """Original-count likelihood, omitting parameter-independent constants."""
    q = matrix.T @ pi
    positive_c = calibration > 0
    positive_v = target > 0
    if (np.any(matrix < 0) or np.any(q < 0)
            or not np.isfinite(matrix).all() or not np.isfinite(q).all()
            or np.any(matrix[positive_c] <= 0)
            or np.any(q[positive_v] <= 0)):
        return -np.inf
    # Omitting zero-count terms implements 0*log(0) = 0 exactly.
    return float(
        np.sum(calibration[positive_c] * np.log(matrix[positive_c]))
        + np.sum(target[positive_v] * np.log(q[positive_v]))
    )


def feasible_simplex(value, tolerance):
    """Validate simplex rows and remove only accepted numerical constraint error."""
    value = np.asarray(value, dtype=float)
    totals = value.sum(axis=-1, keepdims=True)
    if (not np.isfinite(value).all() or np.any(value < -tolerance)
            or np.any(value > 1 + tolerance)
            or np.any(np.abs(totals - 1) > tolerance)):
        return None
    clean = np.clip(value, 0.0, 1.0)
    return clean / clean.sum(axis=-1, keepdims=True)


def joint_mle(target, calibration):
    """Return the full fitted (pi, M), or optimization_failed and solver messages."""
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    n = calibration.sum(axis=1)
    total = target.sum() + calibration.sum()

    if np.all(n > 0):
        empirical = calibration / n[:, None]
        if np.linalg.matrix_rank(empirical) == K:
            try:
                raw = np.linalg.solve(empirical.T, target / target.sum())
            except np.linalg.LinAlgError:
                pass
            else:
                pi = feasible_simplex(raw, INVERSE_SIMPLEX_TOL)
                if pi is not None:
                    return pi, empirical, "", ""

    def unpack(x):
        return x[:K], x[K:].reshape(K, K)

    def objective(x):
        pi, matrix = unpack(x)
        return -log_likelihood(pi, matrix, target, calibration) / total

    def gradient(x):
        pi, matrix = unpack(x)
        q = matrix.T @ pi
        # No positive lower bound and no pseudocount in the fitting objective.
        # At a positive-count zero probability the objective is +inf;
        # the finite-domain analytic gradient is used by SLSQP.
        with np.errstate(divide="ignore", invalid="ignore"):
            target_ratio = np.divide(target, q, out=np.zeros(K), where=target > 0)
            calibration_ratio = np.divide(
                calibration, matrix, out=np.zeros((K, K)), where=calibration > 0)
            grad_pi = -(matrix @ target_ratio) / total
            grad_matrix = -(calibration_ratio + pi[:, None] * target_ratio) / total
        return np.r_[grad_pi, grad_matrix.ravel()]

    constraint_matrix = np.zeros((K + 1, K + K * K))
    constraint_matrix[0, :K] = 1.0
    for i in range(K):
        constraint_matrix[i + 1, K + i * K:K + (i + 1) * K] = 1.0
    # Scalar bounds broadcast to all K+1 equality constraints.
    constraints = LinearConstraint(constraint_matrix, 1.0, 1.0)
    bounds = [(0.0, 1.0)] * (K + K * K)

    # Add-one smoothing is used ONLY for the initial matrix.
    initial_matrix = (calibration + 1.0) / (n[:, None] + K)
    starts = [np.full(K, 1.0 / K)]
    for i in range(K):
        initial_pi = np.full(K, 0.1 / K)
        initial_pi[i] += 0.9
        starts.append(initial_pi)

    best = None
    best_loglik = -np.inf
    messages = []
    for index, initial_pi in enumerate(starts):
        x0 = np.r_[initial_pi, initial_matrix.ravel()]
        try:
            fit = minimize(
                objective, x0, jac=gradient, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"maxiter": 10000, "ftol": 1e-10, "disp": False},
            )
        except Exception as exc:
            messages.append(f"start={index}: {type(exc).__name__}: {exc}")
            continue

        message = f"start={index}, status={fit.status}, success={fit.success}: {fit.message}"
        if not fit.success:
            messages.append(message)
            continue
        pi_raw, matrix_raw = unpack(fit.x)
        pi = feasible_simplex(pi_raw, OPT_CONSTRAINT_TOL)
        matrix = feasible_simplex(matrix_raw, OPT_CONSTRAINT_TOL)
        if pi is None or matrix is None:
            messages.append(message + "; rejected: simplex constraints violated")
            continue
        ll = log_likelihood(pi, matrix, target, calibration)
        if not np.isfinite(ll):
            messages.append(message + "; rejected: nonfinite original log likelihood")
            continue
        # Strict improvement preserves the first start on equal likelihood.
        if ll > best_loglik:
            best_loglik = ll
            best = (pi.copy(), matrix.copy())

    if best is None:
        return None, None, "optimization_failed", " | ".join(messages)
    return best[0], best[1], "", ""


def wald_intervals(pi, matrix, target, calibration):
    n = calibration.sum(axis=1)
    low, high = np.full(K, np.nan), np.full(K, np.nan)
    if np.any(n == 0):
        return low, high, np.full(K, "empty_calibration_class", dtype=object)
    if np.linalg.matrix_rank(matrix) < K:
        return low, high, np.full(K, "singular_fitted_M", dtype=object)

    q = matrix.T @ pi
    identity = np.eye(K)
    # diag(p)-p p.T = sum_j p_j (e_j-p)(e_j-p).T.
    # Solving for these centered columns gives exactly the diagonal of
    # M^{-T} [target covariance/N + calibration covariance terms] M^{-1}.
    # Squared-column sums avoid cancellation into negative marginal variances.
    try:
        target_columns = np.linalg.solve(matrix.T, identity - q[:, None])
        variance = (target_columns ** 2) @ (q / target.sum())
        for i in range(K):
            calibration_columns = np.linalg.solve(
                matrix.T, identity - matrix[i, :, None])
            variance += (pi[i] ** 2 / n[i]) * (
                (calibration_columns ** 2) @ matrix[i])
    except np.linalg.LinAlgError:
        return low, high, np.full(K, "singular_fitted_M", dtype=object)

    standard_error = np.sqrt(variance)
    low = pi - Z * standard_error
    high = pi + Z * standard_error
    out_of_range = (low < 0.0) | (high > 1.0)
    reasons = np.full(K, "", dtype=object)
    reasons[out_of_range] = "wald_out_of_range"
    low[out_of_range] = np.nan
    high[out_of_range] = np.nan
    return low, high, reasons


RESULT_COLUMNS: Tuple[str, ...] = (
    "scenario", "setting", "N", "m_calibration", "rep", "method", "class",
    "p_true", "pi_hat", "lower", "upper", "failure_reason", "solver_message",
)


def run_replicate(scenario, setting, n_target, m_calibration, rep):
    p_name, matrix_name = SCENARIOS[scenario]
    truth, matrix = P_SCENARIOS[p_name], M_SCENARIOS[matrix_name]
    seeds = seed_map(n_target, m_calibration, rep)
    target, calibration = generate_counts(
        n_target, m_calibration, truth, RHO, matrix,
        np.random.default_rng(seeds["data"]),
    )
    pi, fitted_matrix, failure, solver_message = joint_mle(target, calibration)
    if failure:
        pi, low, high = (np.full(K, np.nan) for _ in range(3))
        reasons = np.full(K, failure, dtype=object)
    else:
        assert pi is not None and fitted_matrix is not None
        low, high, reasons = wald_intervals(pi, fitted_matrix, target, calibration)
    return [dict(
        scenario=scenario, setting=setting, N=n_target, m_calibration=m_calibration,
        rep=rep, method="MLE", **{"class": i + 1}, p_true=truth[i],
        pi_hat=pi[i], lower=low[i], upper=high[i],
        failure_reason=reasons[i], solver_message=solver_message,
    ) for i in range(K)]


def run_simulation():
    output = OUTPUT_BASE / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents=True, exist_ok=False)
    total = len(SCENARIOS) * len(SAMPLE_SIZE_SETTINGS) * N_REPS
    print(f"Running {total} datasets serially. Output: {output}", flush=True)
    for scenario in SCENARIOS:
        with (output / f"{scenario}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS)
            writer.writeheader()
            handle.flush()
            for index, (n_target, m_calibration) in enumerate(SAMPLE_SIZE_SETTINGS, 1):
                setting = f"C{index}"
                print(f"{scenario} {setting}: 0/{N_REPS}", flush=True)
                for rep in range(N_REPS):
                    rows = run_replicate(scenario, setting, n_target, m_calibration, rep)
                    for row in rows:
                        for key in ("pi_hat", "lower", "upper"):
                            if np.isnan(row[key]):
                                row[key] = "NaN"
                    writer.writerows(rows)
                    handle.flush()
                    if (rep + 1) % PROGRESS_EVERY == 0 or rep + 1 == N_REPS:
                        print(f"{scenario} {setting}: {rep + 1}/{N_REPS}", flush=True)
    print(f"Completed {total} datasets. Output: {output}", flush=True)
    return output


if __name__ == "__main__":
    run_simulation()
