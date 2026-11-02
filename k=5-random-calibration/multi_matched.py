"""Matched K=5 simulation: 1000 replications per setting, with CSV results only.

Run this file directly. Each result row contains a point estimate, interval,
and failure reason when needed. MLE intervals use the same paired nonparametric
bootstrap resamples as CCC/S-CCC. Stan warnings are printed once per fit.
Bootstrap intervals use all successful fits when at least 1200 of 1500 succeed.
Both Bayes methods require four chains and all p components to pass diagnostics.
BMP attempts all 4000 component draws and is available only with more than
3000 successful corrections; summaries use every successful draw.
"""

import os
for _key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_key] = "1"

import csv
import logging
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from threading import local
from typing import Union, cast

import numpy as np
import arviz as az
from cmdstanpy import CmdStanModel, set_cmdstan_path
from cmdstanpy.utils import get_logger as get_cmdstan_logger
from scipy.special import betaincinv
from scipy.stats import norm
from xarray import Dataset


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_BASE = PROJECT_ROOT / "results" / "multi_class"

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
RESULT_FILES = {name: f"{name}.csv" for name in SCENARIOS}
N_REPS = 1000
BOOTSTRAP_DRAWS = 1500
BOOTSTRAP_MIN_USABLE = 1200
BMP_COMPONENT_DRAWS = 4000
BMP_SUCCESS_THRESHOLD = 3000  # Accept only when successes are strictly greater.
WORKERS = 4
PROGRESS_EVERY = 50

CONFIDENCE_LEVEL = 0.95
ALPHA = 1.0 - CONFIDENCE_LEVEL
INTERVAL_PROBS = (ALPHA / 2.0, 1.0 - ALPHA / 2.0)
Z = norm.ppf(1.0 - ALPHA / 2.0)
ANCHOR_EPSILON = 0.05
ANCHOR_STRENGTH = 20.0
H_ANCHOR = np.full((K, K), ANCHOR_EPSILON / (K - 1), dtype=float)
np.fill_diagonal(H_ANCHOR, 1.0 - ANCHOR_EPSILON)
ALPHA_P = np.ones(K)
ALPHA_COMPONENT = np.ones(K)
ETA_WEAK = np.ones((K, K))
ETA_SHRINK = ANCHOR_STRENGTH * H_ANCHOR

STAN_CHAINS = 4
STAN_RHAT_MAX = 1.01
STAN_BULK_ESS_MIN = 400
STAN_WARMUP = 2000
STAN_SAMPLING = 4000
STAN_ADAPT_DELTA = {
    "Bayes": 0.9,
    "Shrinkage-Bayes": 0.99,
}
STAN_MAX_TREEDEPTH = 10
STAN_METRIC = "diag_e"
STAN_INIT_RADIUS = 2.0
STAN_SIG_FIGS = 10
STAN_REFRESH = 100
SOLVER_TOL = 1e-10

METHODS = (
    "CC", "CCC", "Shrinkage-CCC", "BMP", "Bayes", "Shrinkage-Bayes",
    "MLE", "PPI", "Labels",
)
STAN_METHODS = ("Bayes", "Shrinkage-Bayes")

RESULT_COLUMNS = (
    "scenario", "N", "m_calibration", "rep", "method", "class", "p_true",
    "estimate", "ci_low", "ci_high", "interval_available", "failure_reason",
)
SEED_NAMES = ("data", "bootstrap", "BMP", "Bayes", "Shrinkage-Bayes")

STAN_CODE = r"""
data {
  int<lower=2> K;
  array[K] int<lower=0> V;
  array[K, K] int<lower=0> C;
  vector<lower=0>[K] alpha_p;
  array[K] vector<lower=0>[K] eta_M;
}
transformed data {
  array[K] int<lower=0> n;
  for (i in 1:K) {
    n[i] = sum(C[i]);
  }
}
parameters {
  simplex[K] p;
  array[K] simplex[K] M;
}
transformed parameters {
  simplex[K] q;
  q = rep_vector(0.0, K);
  for (i in 1:K) {
    q += p[i] * M[i];
  }
}
model {
  p ~ dirichlet(alpha_p);
  for (i in 1:K) {
    M[i] ~ dirichlet(eta_M[i]);
    C[i] ~ multinomial(M[i]);
  }
  n ~ multinomial(p);
  V ~ multinomial(q);
}
""".strip() + "\n"


def validate_settings() -> None:
    if not 0 <= BMP_SUCCESS_THRESHOLD < BMP_COMPONENT_DRAWS:
        raise ValueError("Require 0 <= BMP_SUCCESS_THRESHOLD < BMP_COMPONENT_DRAWS.")
    if not 1 <= BOOTSTRAP_MIN_USABLE <= BOOTSTRAP_DRAWS:
        raise ValueError("Bootstrap minimum usable draws must be between 1 and BOOTSTRAP_DRAWS.")
    if any(n_target < 1 or m_calibration < 1 for n_target, m_calibration in SAMPLE_SIZE_SETTINGS):
        raise ValueError("Every N and m must be positive.")
    for name, prevalence in P_SCENARIOS.items():
        if (
            prevalence.shape != (K,)
            or np.any(prevalence <= 0.0)
            or not np.isclose(prevalence.sum(), 1.0)
        ):
            raise ValueError(f"Prevalence scenario {name!r} must be a positive K-simplex.")
    for name, matrix in M_SCENARIOS.items():
        if matrix.shape != (K, K) or np.any(matrix < 0.0):
            raise ValueError(f"Classifier scenario {name!r} must be nonnegative and K by K.")
        if not np.allclose(matrix.sum(axis=1), 1.0):
            raise ValueError(f"Each row of classifier scenario {name!r} must sum to one.")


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


def clopper_pearson(counts, sample_size: int):
    counts = np.asarray(counts, dtype=int)
    lower = np.zeros(counts.shape, dtype=float)
    upper = np.ones(counts.shape, dtype=float)
    positive = counts > 0
    below_total = counts < sample_size
    lower[positive] = betaincinv(
        counts[positive], sample_size - counts[positive] + 1, ALPHA / 2.0
    )
    upper[below_total] = betaincinv(
        counts[below_total] + 1,
        sample_size - counts[below_total],
        1.0 - ALPHA / 2.0,
    )
    return lower, upper


def ccc_simplex_least_squares_single(q, matrix, *, full_rank=None):
    """Two stages: simplex residual minimum, then minimum norm at that fit.

    Enumerating the 31 nonempty faces is practical for K=5. The second
    stage fixes A @ p, rather than perturbing the first-stage objective.
    """
    design_matrix = np.asarray(matrix, dtype=float).T
    q = np.asarray(q, dtype=float)
    best, best_loss = None, np.inf
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            indices = np.asarray(support, dtype=int)
            block = design_matrix[:, indices]
            if size == 1:
                weights = np.ones(1)
            else:
                free = np.linalg.lstsq(
                    block[:, :-1] - block[:, [-1]], q - block[:, -1], rcond=None
                )[0]
                weights = np.r_[free, 1.0 - free.sum()]
            if not np.isfinite(weights).all():
                raise ArithmeticError("Residual minimization returned nonfinite weights.")
            if weights.min() < -SOLVER_TOL:
                continue
            try:
                weights = clean_simplex_roundoff(weights)
            except ArithmeticError:
                # This face's unconstrained candidate is not simplex-feasible
                # within tolerance; other faces still have to be considered.
                continue
            candidate = np.zeros(K)
            candidate[indices] = weights
            loss = float(np.sum((design_matrix @ candidate - q) ** 2))
            if loss < best_loss:
                best, best_loss = candidate, loss
    if best is None or not np.isfinite(best_loss):
        raise ArithmeticError("No finite feasible simplex residual minimum was found.")
    # Verify first-stage optimality on the simplex (convex KKT condition).
    gradient = design_matrix.T @ (design_matrix @ best - q)
    if np.min(gradient - gradient @ best) < -SOLVER_TOL:
        raise ArithmeticError("Simplex residual minimum failed KKT verification.")
    if full_rank is None:
        full_rank = np.linalg.matrix_rank(design_matrix) == K
    if full_rank:
        return best

    fitted = design_matrix @ best
    equality_matrix = np.vstack((design_matrix, np.ones((1, K))))
    equality_target = np.r_[fitted, 1.0]
    minimum_norm, minimum_norm_squared = None, np.inf
    for size in range(1, K + 1):
        for support in combinations(range(K), size):
            indices = np.asarray(support, dtype=int)
            block = equality_matrix[:, indices]
            weights = np.linalg.lstsq(block, equality_target, rcond=None)[0]
            if not np.isfinite(weights).all():
                raise ArithmeticError("Minimum-norm fit returned nonfinite weights.")
            if (weights.min() < -SOLVER_TOL or not np.allclose(
                    block @ weights, equality_target,
                    atol=SOLVER_TOL, rtol=SOLVER_TOL)):
                continue
            if abs(weights.sum() - 1.0) > SOLVER_TOL:
                continue
            try:
                weights = clean_simplex_roundoff(weights)
            except ArithmeticError:
                continue
            candidate = np.zeros(K)
            candidate[indices] = weights
            # Recheck the fixed fit after roundoff cleanup, not just before it.
            if not np.allclose(equality_matrix @ candidate, equality_target,
                               atol=SOLVER_TOL, rtol=SOLVER_TOL):
                continue
            norm_squared = float(candidate @ candidate)
            if norm_squared < minimum_norm_squared:
                minimum_norm, minimum_norm_squared = candidate, norm_squared
    if minimum_norm is None:
        raise ArithmeticError("No feasible minimum-norm simplex fit was found.")
    return minimum_norm


def clean_simplex_roundoff(weights):
    """Repair only tolerance-sized nonnegativity/sum roundoff."""
    weights = np.asarray(weights, dtype=float)
    if (not np.isfinite(weights).all() or weights.min() < -SOLVER_TOL
            or weights.max() > 1.0 + SOLVER_TOL
            or abs(weights.sum() - 1.0) > SOLVER_TOL):
        raise ArithmeticError("Candidate violates simplex feasibility tolerance.")
    clean = np.maximum(weights, 0.0)
    clean /= clean.sum()
    if np.max(np.abs(clean - weights)) > SOLVER_TOL:
        raise ArithmeticError("Simplex cleanup exceeds the roundoff tolerance.")
    return clean


def ccc_constrained_correction(q, matrix):
    """Shared CCC/S-CCC/BMP correction, with rank used only for branching."""
    q, matrix = np.asarray(q, dtype=float), np.asarray(matrix, dtype=float)
    if (q.shape != (K,) or matrix.shape != (K, K)
            or not np.isfinite(q).all() or not np.isfinite(matrix).all()):
        raise ValueError("Correction requires a finite K-vector and K by K matrix.")
    design = matrix.T
    full_rank = np.linalg.matrix_rank(design) == K
    if full_rank:
        try:
            raw = np.linalg.solve(design, q)
        except np.linalg.LinAlgError:
            pass  # A failed direct solve is a reason to use the constrained fit.
        else:
            try:
                return clean_simplex_roundoff(raw)
            except ArithmeticError:
                pass  # The direct solution is not simplex-feasible within tolerance.
    return ccc_simplex_least_squares_single(q, matrix, full_rank=full_rank)


def ccc_calibration_matrix(calibration, pseudocount=None):
    """Use empirical rows (empty = uniform) or the specified fixed pseudocounts."""
    calibration = np.asarray(calibration, dtype=float)
    adjusted = calibration if pseudocount is None else calibration + pseudocount
    row_totals = adjusted.sum(axis=1)
    return np.divide(
        adjusted, row_totals[:, None],
        out=np.full_like(adjusted, 1.0 / K),
        where=row_totals[:, None] > 0,
    )


def estimate_ccc(target, calibration, pseudocount=None):
    """CCC/S-CCC share a solver; only the calibration matrix estimate differs."""
    target = np.asarray(target, dtype=float)
    n_target = int(target.sum())
    matrix = ccc_calibration_matrix(calibration, pseudocount)
    return ccc_constrained_correction(target / n_target, matrix)


def matched_mle_marginals(target, calibration):
    """Compute the matched MLE, using uniform B columns when calibration is empty."""
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    n_target = target.sum()
    m_calibration = calibration.sum()
    predicted_totals = calibration.sum(axis=0)
    reverse_probabilities = np.divide(
        calibration, predicted_totals, out=np.full_like(calibration, 1.0 / K),
        where=predicted_totals > 0,
    )
    pooled_prediction = (target + predicted_totals) / (n_target + m_calibration)
    return reverse_probabilities @ pooled_prediction


def bootstrap_percentile_interval(target_draws, calibration_draws, fit):
    """Attempt every paired draw and use all successful fits above threshold."""
    if (np.shape(target_draws) != (BOOTSTRAP_DRAWS, K)
            or np.shape(calibration_draws) != (BOOTSTRAP_DRAWS, K, K)):
        raise ValueError(f"Bootstrap requires all {BOOTSTRAP_DRAWS} paired draws.")
    estimates = np.empty((BOOTSTRAP_DRAWS, K))
    usable = np.zeros(BOOTSTRAP_DRAWS, dtype=bool)
    first_failure = None
    for index, (target_draw, calibration_draw) in enumerate(
            zip(target_draws, calibration_draws)):
        try:
            estimates[index] = fit(target_draw, calibration_draw)
            if not np.isfinite(estimates[index]).all():
                raise ArithmeticError("Bootstrap fit returned a nonfinite point estimate.")
            usable[index] = True
        except Exception as exc:
            if first_failure is None:
                first_failure = (
                    f"Bootstrap draw {index + 1}/{BOOTSTRAP_DRAWS}: "
                    f"{type(exc).__name__}: {exc}"
                )
    usable_count = int(usable.sum())
    if usable_count < BOOTSTRAP_MIN_USABLE:
        reason = (
            f"bootstrap_insufficient_usable: {usable_count}/{BOOTSTRAP_DRAWS} "
            f"usable draws; required at least {BOOTSTRAP_MIN_USABLE}"
        )
        if first_failure is not None:
            reason += f"; first failure: {first_failure}"
        raise RuntimeError(reason)
    return np.quantile(estimates[usable], INTERVAL_PROBS, axis=0)


def mle_bootstrap_from_draws(target_draws, calibration_draws):
    """Use the original-sample MLE rule for every paired bootstrap refit."""
    return bootstrap_percentile_interval(
        target_draws, calibration_draws, matched_mle_marginals)


def estimate_mle(target, calibration, target_draws, calibration_draws,
                 *, bootstrap_error=None):
    """Original-sample matched MLE with 95% percentile bootstrap intervals.

    Resampling failures leave an available original point estimate intact.
    Bootstrap endpoints are used directly, without projection or truncation.
    """
    try:
        estimate = matched_mle_marginals(target, calibration)
        if not np.isfinite(estimate).all():
            raise ArithmeticError("Matched MLE returned a nonfinite point estimate.")
    except Exception as exc:
        return unavailable_result(f"Point MLE: {type(exc).__name__}: {exc}")
    if bootstrap_error is not None:
        return unavailable_result(bootstrap_error, estimate=estimate)
    try:
        ci_low, ci_high = mle_bootstrap_from_draws(target_draws, calibration_draws)
    except Exception as exc:
        return unavailable_result(f"{type(exc).__name__}: {exc}", estimate=estimate)
    return numerical_result(estimate, ci_low, ci_high)


def ccc_bootstrap_from_draws(target_draws, calibration_draws, n_target, pseudocount=None):
    """Add the fixed pseudocount once per bootstrap refit."""
    def fit(target_draw, calibration_draw):
        matrix = ccc_calibration_matrix(calibration_draw, pseudocount)
        return ccc_constrained_correction(target_draw / n_target, matrix)
    return bootstrap_percentile_interval(target_draws, calibration_draws, fit)


def ccc_bootstrap_result(target, calibration, target_draws, calibration_draws,
                         pseudocount=None, *, bootstrap_error=None):
    """A failed bootstrap leaves the original-sample point estimate intact."""
    try:
        point = estimate_ccc(target, calibration, pseudocount)
        if not np.isfinite(point).all():
            raise ArithmeticError("Solver returned a nonfinite point estimate.")
    except Exception as exc:
        return unavailable_result(f"Point correction: {type(exc).__name__}: {exc}")
    if bootstrap_error is not None:
        return unavailable_result(bootstrap_error, estimate=point)
    try:
        low, high = ccc_bootstrap_from_draws(
            target_draws, calibration_draws, int(target.sum()), pseudocount)
    except Exception as exc:
        return unavailable_result(f"{type(exc).__name__}: {exc}", estimate=point)
    return numerical_result(point, low, high)


def numerical_result(estimate, ci_low, ci_high, failure_reason: Union[str, np.ndarray] = ""):
    """Normalize availability and require a reason for each unavailable result."""
    estimate, low, high = (np.asarray(values, dtype=float) for values in
                           (estimate, ci_low, ci_high))
    if any(values.shape != (K,) for values in (estimate, low, high)):
        raise ValueError("Method results must contain K components.")
    reasons = np.broadcast_to(np.asarray(failure_reason, dtype=object), (K,)).copy()
    available = np.isfinite(low) & np.isfinite(high) & (low <= high)
    for i in range(K):
        if np.isfinite(estimate[i]) and available[i]:
            reasons[i] = ""
        elif not reasons[i]:
            problems = []
            if not np.isfinite(estimate[i]):
                problems.append("nonfinite point estimate")
            if not np.isfinite(low[i]) or not np.isfinite(high[i]):
                problems.append("nonfinite interval endpoint")
            elif low[i] > high[i]:
                problems.append("interval endpoints out of order")
            reasons[i] = "; ".join(problems)
    return dict(estimate=estimate, ci_low=low, ci_high=high,
                interval_available=available, failure_reason=reasons)


def unavailable_result(reason, *, estimate=None):
    if estimate is None:
        estimate = np.full(K, np.nan)
    return numerical_result(estimate, np.full(K, np.nan), np.full(K, np.nan), reason)


def method_result(function, *args):
    """Isolate method exceptions; KeyboardInterrupt/SystemExit still propagate."""
    try:
        return function(*args)
    except Exception as exc:
        return unavailable_result(f"{type(exc).__name__}: {exc}")


def ppi_estimate(target, calibration):
    """Raw residual estimate and its unprojected plug-in covariance.

    The benchmark point estimate is projected separately by ppi_result.
    """
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    n_target = target.sum()
    m_calibration = calibration.sum()
    target_prediction = target / n_target
    calibration_truth = calibration.sum(axis=1) / m_calibration
    calibration_prediction = calibration.sum(axis=0) / m_calibration
    joint = calibration / m_calibration
    correction = calibration_truth - calibration_prediction
    target_covariance = np.diag(target_prediction) - np.outer(
        target_prediction, target_prediction
    )
    calibration_covariance = (
        np.diag(calibration_truth)
        + np.diag(calibration_prediction)
        - joint
        - joint.T
        - np.outer(correction, correction)
    )
    return (
        target_prediction + correction,
        target_covariance / n_target + calibration_covariance / m_calibration,
    )


def project_to_simplex(vector):
    """Euclidean simplex projection along the last axis, also for bootstrap batches."""
    vector = np.asarray(vector, dtype=float)
    if vector.ndim < 1 or not vector.shape[-1] or not np.isfinite(vector).all():
        raise ValueError("Simplex projection requires finite nonempty vectors.")
    ordered = np.sort(vector, axis=-1)[..., ::-1]
    excess = np.cumsum(ordered, axis=-1) - 1.0
    ranks = np.arange(1, vector.shape[-1] + 1)
    active = (ordered - excess / ranks > 0).sum(axis=-1)
    threshold = np.take_along_axis(excess, (active - 1)[..., None], axis=-1) / active[..., None]
    projected = np.maximum(vector - threshold, 0.0)
    return projected / projected.sum(axis=-1, keepdims=True)


def ppi_result(target, calibration, target_draws, calibration_draws, *, bootstrap_error=None):
    """Projected original PPI point and percentiles of projected bootstrap fits."""
    raw, _ = ppi_estimate(target, calibration)
    point = project_to_simplex(raw)
    if bootstrap_error is not None:
        return unavailable_result(bootstrap_error, estimate=point)
    try:
        if (np.shape(target_draws) != (BOOTSTRAP_DRAWS, K)
                or np.shape(calibration_draws) != (BOOTSTRAP_DRAWS, K, K)):
            raise ValueError(f"PPI requires all {BOOTSTRAP_DRAWS} paired draws.")
        n_target, m_calibration = np.sum(target), np.sum(calibration)
        raw_draws = (target_draws / n_target
                     + calibration_draws.sum(axis=2) / m_calibration
                     - calibration_draws.sum(axis=1) / m_calibration)
        finite = np.isfinite(raw_draws).all(axis=1)
        if finite.sum() < BOOTSTRAP_MIN_USABLE:
            raise RuntimeError("PPI bootstrap has insufficient finite fits.")
        draws = project_to_simplex(raw_draws[finite])
        low, high = np.quantile(draws, INTERVAL_PROBS, axis=0)
    except Exception as exc:
        return unavailable_result(f"{type(exc).__name__}: {exc}", estimate=point)
    return numerical_result(point, low, high)


def wald_result(estimate_result):
    """Raw Wald interval utility; the PPI benchmark uses projected bootstrap fits."""
    estimate, covariance = estimate_result
    variance = np.diag(covariance)
    if np.any(variance < -1e-12):
        raise ArithmeticError("Negative estimated variance beyond roundoff.")
    standard_error = np.sqrt(np.maximum(variance, 0.0))
    return numerical_result(estimate, estimate - Z * standard_error,
                            estimate + Z * standard_error)


def bmp_result_from_draws(q_draws, matrix_draws):
    """Attempt every BMP draw; summarize all successes only above the threshold."""
    if not 0 <= BMP_SUCCESS_THRESHOLD < BMP_COMPONENT_DRAWS:
        raise ValueError("Require 0 <= BMP_SUCCESS_THRESHOLD < BMP_COMPONENT_DRAWS.")
    if (np.shape(q_draws) != (BMP_COMPONENT_DRAWS, K)
            or np.shape(matrix_draws) != (BMP_COMPONENT_DRAWS, K, K)):
        raise ValueError(f"BMP requires all {BMP_COMPONENT_DRAWS} draws.")
    draws = np.empty((BMP_COMPONENT_DRAWS, K))
    usable = np.zeros(BMP_COMPONENT_DRAWS, dtype=bool)
    first_failure = None
    for index, (q_draw, matrix_draw) in enumerate(zip(q_draws, matrix_draws)):
        try:
            draws[index] = ccc_constrained_correction(q_draw, matrix_draw)
            if not np.isfinite(draws[index]).all():
                raise ArithmeticError("Solver returned a nonfinite point estimate.")
            usable[index] = True
        except Exception as exc:
            if first_failure is None:
                first_failure = (
                    f"BMP draw {index + 1}/{BMP_COMPONENT_DRAWS}: "
                    f"{type(exc).__name__}: {exc}"
                )
    usable_count = int(usable.sum())
    if usable_count <= BMP_SUCCESS_THRESHOLD:
        reason = (
            f"bmp_insufficient_usable: {usable_count}/{BMP_COMPONENT_DRAWS} "
            f"usable draws; required > {BMP_SUCCESS_THRESHOLD}"
        )
        if first_failure is not None:
            reason += f"; first failure: {first_failure}"
        raise RuntimeError(reason)
    successful_draws = draws[usable]
    low, high = np.quantile(successful_draws, INTERVAL_PROBS, axis=0)
    return numerical_result(successful_draws.mean(axis=0), low, high)


def estimate_nonstan_methods(target, calibration, bootstrap_rng, component_rng):
    """Compute the seven non-Stan methods with unchanged RNG order."""
    n_target = int(target.sum())
    m_calibration = int(calibration.sum())
    qhat = target / n_target
    label_counts = calibration.sum(axis=1)

    def count_result(counts, total):
        low, high = clopper_pearson(counts, total)
        return numerical_result(counts / total, low, high)

    cc_result = method_result(count_result, target, n_target)
    # Generate once and share both arrays across CCC, S-CCC, and MLE.
    bootstrap_options = {}
    try:
        target_bootstrap = bootstrap_rng.multinomial(
            n_target, qhat, size=BOOTSTRAP_DRAWS)
        calibration_bootstrap = bootstrap_rng.multinomial(
            m_calibration, (calibration / m_calibration).ravel(), size=BOOTSTRAP_DRAWS
        ).reshape(-1, K, K)
    except Exception as exc:
        target_bootstrap = calibration_bootstrap = None
        bootstrap_options["bootstrap_error"] = (
            f"Bootstrap resampling: {type(exc).__name__}: {exc}")
    ccc_result = ccc_bootstrap_result(
        target, calibration, target_bootstrap, calibration_bootstrap, **bootstrap_options)
    shrinkage_ccc_result = ccc_bootstrap_result(
        target, calibration, target_bootstrap, calibration_bootstrap, ETA_SHRINK,
        **bootstrap_options)
    mle_result = estimate_mle(
        target, calibration, target_bootstrap, calibration_bootstrap,
        **bootstrap_options)

    def component_result():
        q_draws = component_rng.dirichlet(
            target + ALPHA_COMPONENT, size=BMP_COMPONENT_DRAWS)
        matrix_draws = np.stack([
            component_rng.dirichlet(
                calibration[row] + ALPHA_COMPONENT, size=BMP_COMPONENT_DRAWS)
            for row in range(K)
        ], axis=1)
        return bmp_result_from_draws(q_draws, matrix_draws)

    return {
        "CC": cc_result,
        "CCC": ccc_result,
        "Shrinkage-CCC": shrinkage_ccc_result,
        "BMP": method_result(component_result),
        "MLE": mle_result,
        "PPI": ppi_result(target, calibration, target_bootstrap, calibration_bootstrap,
                          **bootstrap_options),
        "Labels": method_result(count_result, label_counts, m_calibration),
    }


def configure_cmdstan():
    if not os.environ.get("CMDSTAN"):
        for candidate in (
            Path(sys.prefix) / "Library/bin/cmdstan",
            Path(sys.prefix) / "bin/cmdstan",
        ):
            if candidate.is_dir():
                set_cmdstan_path(str(candidate))
                break
    if os.name == "nt":
        directories = [
            Path(sys.prefix) / part
            for part in (
                "Library/mingw-w64/bin",
                "Library/usr/bin",
                "Library/bin",
                "Scripts",
            )
        ]
        os.environ["PATH"] = os.pathsep.join(
            [str(path) for path in directories if path.is_dir()]
            + [os.environ.get("PATH", "")]
        )


def fit_stan_method(model, method, target, calibration, seed, work_dir):
    """Reject the entire method if any p component fails R-hat or bulk ESS."""
    warning = ""
    try:
        eta = ETA_WEAK if method == "Bayes" else ETA_SHRINK
        data = {
            "K": K,
            "V": target.astype(int).tolist(),
            "C": calibration.astype(int).tolist(),
            "alpha_p": ALPHA_P.tolist(),
            "eta_M": eta.tolist(),
        }
        with tempfile.TemporaryDirectory(prefix=f"{method}_", dir=work_dir) as directory:
            fit = model.sample(
                data=data,
                chains=STAN_CHAINS,
                parallel_chains=1,
                threads_per_chain=1,
                seed=int(seed),
                iter_warmup=STAN_WARMUP,
                iter_sampling=STAN_SAMPLING,
                thin=1,
                adapt_delta=STAN_ADAPT_DELTA[method],
                max_treedepth=STAN_MAX_TREEDEPTH,
                metric=STAN_METRIC,
                inits=STAN_INIT_RADIUS,
                sig_figs=STAN_SIG_FIGS,
                show_progress=False,
                show_console=False,
                refresh=STAN_REFRESH,
                output_dir=directory,
            )
            posterior = fit.draws_xr(vars="p")
            try:
                divergences = int(np.sum(fit.divergences))
                treedepth_hits = int(np.sum(fit.max_treedepths))
                if divergences or treedepth_hits:
                    warning = (f"divergences={divergences}; "
                               f"max_treedepth_hits={treedepth_hits}")
            except Exception as exc:
                warning = f"Sampling diagnostics unavailable: {type(exc).__name__}: {exc}"
        draws = np.asarray(posterior["p"].transpose("chain", "draw", ...).values, dtype=float)
        expected_shape = (STAN_CHAINS, STAN_SAMPLING, K)
        if draws.shape != expected_shape:
            raise RuntimeError(f"Unexpected Stan draw shape: {draws.shape}; expected {expected_shape}")
        if (not np.isfinite(draws).all() or np.any(draws < 0.0)
                or not np.allclose(draws.sum(axis=-1), 1.0, atol=1e-8, rtol=0.0)):
            raise RuntimeError("Stan returned invalid prevalence draws.")
        rhat_stats = cast(Dataset, az.rhat(posterior, method="rank"))
        ess_stats = cast(Dataset, az.ess(posterior, method="bulk"))
        rhat = np.asarray(rhat_stats["p"].values, dtype=float)
        bulk_ess = np.asarray(ess_stats["p"].values, dtype=float)
        if (rhat.shape != (K,) or bulk_ess.shape != (K,)
                or not np.isfinite(rhat).all() or not np.isfinite(bulk_ess).all()):
            raise RuntimeError("Stan prevalence R_hat or bulk_ess is unavailable or nonfinite.")
        if np.any(rhat >= STAN_RHAT_MAX) or np.any(bulk_ess < STAN_BULK_ESS_MIN):
            raise RuntimeError(
                f"stan_diagnostics_failed: max R_hat={rhat.max():.8g} "
                f"(required < {STAN_RHAT_MAX}); min bulk_ess={bulk_ess.min():.8g} "
                f"(required >= {STAN_BULK_ESS_MIN})"
            )
        draws = draws.reshape(-1, K)
        lower, upper = np.quantile(draws, INTERVAL_PROBS, axis=0)
        result = numerical_result(draws.mean(axis=0), lower, upper)
    except Exception as exc:
        result = unavailable_result(f"Stan {method}: {type(exc).__name__}: {exc}")
    return result, warning


_STAN_WORKER = local()


def initialize_stan_worker(executable):
    _STAN_WORKER.model = CmdStanModel(exe_file=executable)


def result_records(scenario, n_target, m_calibration, rep, prevalence, estimates):
    rows = []
    for method in METHODS:
        result = estimates[method]
        for i in range(K):
            rows.append((
                scenario, n_target, m_calibration, rep, method, i + 1,
                float(prevalence[i]), float(result["estimate"][i]),
                float(result["ci_low"][i]), float(result["ci_high"][i]),
                bool(result["interval_available"][i]), str(result["failure_reason"][i]),
            ))
    return rows


def run_replicate(task, work_dir):
    scenario, n_target, m_calibration, rep = task
    prevalence_name, matrix_name = SCENARIOS[scenario]
    prevalence = P_SCENARIOS[prevalence_name]
    matrix = M_SCENARIOS[matrix_name]
    streams = np.random.SeedSequence([SEED, n_target, m_calibration, rep]).spawn(
        len(SEED_NAMES)
    )
    seeds = {
        name: int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
        for name, stream in zip(SEED_NAMES, streams)
    }
    target, calibration = generate_counts(
        n_target, m_calibration, prevalence, matrix,
        np.random.default_rng(seeds["data"]),
    )
    estimates = estimate_nonstan_methods(
        target, calibration,
        np.random.default_rng(seeds["bootstrap"]),
        np.random.default_rng(seeds["BMP"]),
    )
    warnings = []
    for method in STAN_METHODS:
        estimates[method], warning = fit_stan_method(
            _STAN_WORKER.model, method, target, calibration, seeds[method], work_dir,
        )
        if warning:
            warnings.append(
                f"Stan warning: {scenario}, N={n_target}, m={m_calibration}, "
                f"rep={rep}, {method}: {warning}"
            )
    rows = result_records(scenario, n_target, m_calibration, rep, prevalence, estimates)
    return scenario, rows, warnings


def run_simulation():
    """Run every setting for N_REPS replications and save only result CSVs."""
    validate_settings()
    configure_cmdstan()
    # Print our concise warning once per fit; failures are recorded in each CSV.
    get_cmdstan_logger().setLevel(logging.ERROR)
    total = len(SCENARIOS) * len(SAMPLE_SIZE_SETTINGS) * N_REPS
    tasks = iter(
        (scenario, n_target, m_calibration, rep)
        for scenario in SCENARIOS
        for n_target, m_calibration in SAMPLE_SIZE_SETTINGS
        for rep in range(N_REPS)
    )
    started = time.monotonic()
    completed = 0
    with tempfile.TemporaryDirectory(prefix="multi_class_stan_") as work_dir:
        stan_file = Path(work_dir) / "multi_class.stan"
        stan_file.write_text(STAN_CODE, encoding="utf-8")
        model = CmdStanModel(stan_file=str(stan_file))
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = OUTPUT_BASE / run_id
        output.mkdir(parents=True, exist_ok=False)
        print(f"Running {total} datasets; results: {output}", flush=True)
        with ExitStack() as stack:
            handles = {
                scenario: stack.enter_context((output / RESULT_FILES[scenario]).open(
                    "w", newline="", encoding="utf-8"))
                for scenario in SCENARIOS
            }
            writers = {scenario: csv.writer(handle) for scenario, handle in handles.items()}
            for writer in writers.values():
                writer.writerow(RESULT_COLUMNS)
            pool = stack.enter_context(ThreadPoolExecutor(
                max_workers=WORKERS,
                initializer=initialize_stan_worker,
                initargs=(model.exe_file,),
            ))
            pending = set()

            def submit_next():
                task = next(tasks, None)
                if task is not None:
                    pending.add(pool.submit(run_replicate, task, work_dir))

            for _ in range(min(2 * WORKERS, total)):
                submit_next()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    pending.remove(future)
                    scenario, rows, warnings = future.result()
                    writers[scenario].writerows(rows)
                    for warning in warnings:
                        print(warning, file=sys.stderr, flush=True)
                    completed += 1
                    submit_next()
                    if completed % PROGRESS_EVERY == 0 or completed == total:
                        for handle in handles.values():
                            handle.flush()
                        elapsed = time.monotonic() - started
                        remaining = elapsed / completed * (total - completed)
                        print(
                            f"{completed}/{total} datasets; "
                            f"elapsed {elapsed / 60.0:.1f} min; "
                            f"ETA {remaining / 3600.0:.2f} h",
                            flush=True,
                        )
    if completed != total:
        raise RuntimeError("The simulation did not return every dataset.")
    print(f"Completed. Results saved to: {output}", flush=True)
    return output


if __name__ == "__main__":
    run_simulation()
