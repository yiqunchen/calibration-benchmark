"""Estimate 34-class Tariff prevalence from repeated UP calibration splits.

Keep predictions_calibration.csv in the same directory as this script.
Use --help for server and job-partitioning options. Results are protected
against overwriting and include split IDs for replay. Target labels are not
used for fitting. Evaluation uses the full UP pool's empirical prevalence.

Estimators, bootstrap gates, priors, and Stan diagnostics follow
multi_matched.py; the two-stage constrained least-squares backend is adapted
from k20_matched.py for 34 classes. PPI projects both point and bootstrap fits.
"""

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import hashlib
import json
import logging
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import betaincinv

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_CSV = Path("predictions_calibration_CB.csv")
OUTPUT_BASE = PROJECT_ROOT / "results" / "tariff_estimate"
K = 34
POPULATION_SITE = "UP"
N_TARGET = 1000
M_CALIBRATION = 200
SEED = 2026
N_REPS = 200
REP_START = 0
WORKERS = 4
BOOTSTRAP_DRAWS = 1500
BOOTSTRAP_MIN_USABLE = 1200
BMP_COMPONENT_DRAWS = 4000
BMP_SUCCESS_THRESHOLD = 3000
CONFIDENCE_LEVEL = 0.95
ALPHA = 1.0 - CONFIDENCE_LEVEL
INTERVAL_PROBS = (ALPHA / 2.0, 1.0 - ALPHA / 2.0)
ANCHOR_EPSILON = 0.05
ANCHOR_STRENGTH = 20.0
H_ANCHOR = np.full((K, K), ANCHOR_EPSILON / (K - 1), dtype=float)
np.fill_diagonal(H_ANCHOR, 1.0 - ANCHOR_EPSILON)
ALPHA_P = np.ones(K)
ALPHA_COMPONENT = np.ones(K)
ETA_WEAK = np.ones((K, K))
ETA_SHRINK = ANCHOR_STRENGTH * H_ANCHOR
STAN_CHAINS = 4
STAN_PARALLEL_CHAINS = 4
STAN_THREADS_PER_CHAIN = 1
STAN_RHAT_MAX = 1.01
STAN_BULK_ESS_MIN = 400
STAN_WARMUP = 2000
STAN_SAMPLING = 4000
STAN_ADAPT_DELTA = {"Bayes": 0.9, "Shrinkage-Bayes": 0.99}
STAN_MAX_TREEDEPTH = 12
STAN_METRIC = "diag_e"
STAN_INIT_RADIUS = 2.0
STAN_SIG_FIGS = 10
STAN_REFRESH = 100
SOLVER_TOL = 1e-10
METHODS = ("CC", "CCC", "Shrinkage-CCC", "BMP", "Bayes", "Shrinkage-Bayes",
           "MLE", "PPI", "Labels")
STAN_METHODS = ("Bayes", "Shrinkage-Bayes")
RESULT_COLUMNS = ("scenario", "N", "m_calibration", "rep", "method", "class",
                  "p_true", "estimate", "ci_low", "ci_high", "interval_available",
                  "failure_reason")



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


def clean_simplex(point, tol):
    """Repair roundoff only, without projecting invalid estimates."""
    point = np.asarray(point, dtype=float)
    if (not np.isfinite(point).all() or point.min() < -tol
            or point.max() > 1 + tol or abs(point.sum() - 1) > tol):
        raise ArithmeticError("Simplex feasibility tolerance exceeded")
    clean = np.maximum(point, 0)
    clean /= clean.sum()
    if np.max(np.abs(clean - point)) > tol:
        raise ArithmeticError("Simplex roundoff repair exceeded tolerance")
    return clean


def simplex_kkt_error(design, q, point):
    gradient = design.T @ (design @ point - q)
    return max(0.0, float(gradient @ point - gradient.min()))


def active_set_least_squares(design, q, tol, initial=None):
    """Fully corrective active-set QP; never enumerate supports."""
    k = design.shape[1]
    if initial is None:
        point = np.zeros(k)
        point[np.argmin(np.sum((design - q[:, None]) ** 2, axis=0))] = 1
    else:
        point = clean_simplex(initial, tol)
    support = list(np.flatnonzero(point > 0))
    for _ in range(max(100, 20 * k * k)):
        indices = np.asarray(support, dtype=int)
        block = design[:, indices]
        if len(indices) == 1:
            weights = np.ones(1)
        else:
            free = np.linalg.lstsq(
                block[:, :-1] - block[:, [-1]], q - block[:, -1], rcond=None)[0]
            weights = np.r_[free, 1 - free.sum()]
        if not np.isfinite(weights).all():
            raise ArithmeticError("Nonfinite active-set solution")
        candidate = np.zeros(k)
        candidate[indices] = weights
        if weights.min() < -tol:
            direction = candidate - point
            decreasing = indices[direction[indices] < 0]
            ratios = -point[decreasing] / direction[decreasing]
            step = float(np.min(ratios))
            hit = decreasing[np.isclose(ratios, step, rtol=0, atol=1e-14)]
            point += step * direction
            point[hit] = 0
            point = clean_simplex(point, tol)
            support = [i for i in support if point[i] > 0]
            if not support:
                raise ArithmeticError("Empty active set")
            continue
        point = clean_simplex(candidate, tol)
        gradient = design.T @ (design @ point - q)
        if float(gradient @ point - gradient.min()) <= tol:
            return point
        entering = int(np.argmin(gradient))
        if entering in support:
            raise ArithmeticError("Active-set stagnation before KKT convergence")
        support = sorted([i for i in support if point[i] > 0] + [entering])
    raise ArithmeticError("Active-set iteration limit exceeded")


def minimum_norm_at_fit(design, point, tol):
    """Minimize norm at the fixed LS fit using feasible active-set steps."""
    equality = np.vstack((design, np.ones(design.shape[1])))
    _, singular, vt = np.linalg.svd(equality, full_matrices=False)
    rank = int(np.sum(singular > singular.max() * max(equality.shape) * np.finfo(float).eps))
    basis = vt[:rank]  # Independent, orthonormal equality rows.
    target = basis @ point
    null = vt[rank:].T
    offset = null.T @ point
    unconstrained = point - null @ offset
    if unconstrained.min() >= -tol:
        candidate = clean_simplex(unconstrained, tol)
    else:
        # At each step, minimize on the current face, then use an LP in the
        # equality null space to find a feasible descent direction. This also
        # handles degenerate faces where SLSQP can stop at a nonminimum.
        candidate = point.copy()
        face_tol = tol / 100.0
        for _ in range(500):
            support = candidate > face_tol
            face = np.zeros_like(candidate)
            face[support] = np.linalg.lstsq(
                basis[:, support], target, rcond=1e-12)[0]
            if np.max(np.abs(basis @ face - target)) > tol:
                raise ArithmeticError("Minimum-norm face did not preserve the LS fit")
            if face.min() < -face_tol:
                direction = face - candidate
                decreasing = direction < -face_tol
                step = np.min(-candidate[decreasing] / direction[decreasing])
                candidate += step * direction
                candidate[np.abs(candidate) < face_tol] = 0
                continue
            candidate = np.maximum(face, 0)
            zero = candidate <= face_tol
            gradient = null.T @ candidate
            direction_fit = linprog(
                gradient, A_ub=-null[zero], b_ub=np.zeros(int(zero.sum())),
                bounds=[(-1, 1)] * null.shape[1], method="highs")
            if not direction_fit.success:
                raise ArithmeticError("Minimum-norm descent LP failed: " + direction_fit.message)
            direction = null @ direction_fit.x
            slope = float(candidate @ direction)
            if slope >= -face_tol:
                break
            decreasing = direction < -face_tol
            boundary = np.min(-candidate[decreasing] / direction[decreasing], initial=np.inf)
            step = min(-slope / float(direction @ direction), boundary)
            if step < face_tol:
                raise ArithmeticError("Minimum-norm active-set stagnated")
            candidate += step * direction
            candidate[np.abs(candidate) < face_tol] = 0
        else:
            raise ArithmeticError("Minimum-norm active-set iteration limit exceeded")
        candidate = clean_simplex(candidate, tol)
    if (np.max(np.abs(basis @ candidate - target)) > tol
            or np.max(np.abs(design @ candidate - design @ point)) > tol):
        raise ArithmeticError("Minimum-norm QP did not preserve the LS fit")
    positive, zero = candidate > tol, candidate <= tol
    # Minimize a common stationarity slack instead of demanding numerically
    # exact equalities in HiGHS. Degenerate empirical matrices can make the
    # latter falsely report infeasibility even for a valid minimizer.
    positive_rows = basis[:, positive].T
    zero_rows = basis[:, zero].T
    inequalities = np.vstack((
        np.column_stack((positive_rows, -np.ones(positive_rows.shape[0]))),
        np.column_stack((-positive_rows, -np.ones(positive_rows.shape[0]))),
        np.column_stack((-zero_rows, -np.ones(zero_rows.shape[0]))),
    ))
    limits = np.r_[-candidate[positive], candidate[positive], candidate[zero]]
    objective = np.r_[np.zeros(rank), 1.0]
    certificate = linprog(
        objective, A_ub=inequalities, b_ub=limits,
        bounds=[(None, None)] * rank + [(0, None)], method="highs",
        options={"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10})
    if not certificate.success:
        raise ArithmeticError("Minimum-norm QP failed KKT verification: " + certificate.message)
    residual = candidate + basis.T @ certificate.x[:-1]
    if (np.max(np.abs(residual[positive]), initial=0) > 5 * tol
            or np.min(residual[zero], initial=0) < -5 * tol):
        raise ArithmeticError("Minimum-norm KKT residual exceeded tolerance")
    return candidate


def ccc_simplex_least_squares_single(q, matrix, *, full_rank=None):
    """Minimize simplex residual, then norm at the fixed fit.

    Match multi_matched's two-stage objective without enumerating 2**34 faces.
    The shared ccc_constrained_correction wrapper handles feasible direct solves.
    """
    tol = SOLVER_TOL
    q, matrix = np.asarray(q, dtype=float), np.asarray(matrix, dtype=float)
    k = q.size
    if (q.shape != (k,) or matrix.shape != (k, k)
            or not np.isfinite(q).all() or not np.isfinite(matrix).all()):
        raise ValueError("Correction requires a finite vector and square matrix")
    design = matrix.T
    if full_rank is None:
        full_rank = np.linalg.matrix_rank(design) == k
    try:
        point = active_set_least_squares(design, q, tol)
    except ArithmeticError:
        answer = minimize(
            lambda x: .5 * float(np.sum((design @ x - q) ** 2)), np.full(k, 1 / k),
            jac=lambda x: design.T @ (design @ x - q), method="SLSQP",
            bounds=[(0, None)] * k,
            constraints=[dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones(k))],
            options=dict(ftol=1e-14, maxiter=1000))
        point = clean_simplex(answer.x, tol)
        if simplex_kkt_error(design, q, point) > tol:
            point = active_set_least_squares(design, q, tol, initial=point)
    if simplex_kkt_error(design, q, point) > tol:
        raise ArithmeticError("Simplex LS failed global KKT verification")
    if not full_rank:
        point = minimum_norm_at_fit(design, point, tol)
        if simplex_kkt_error(design, q, point) > 5 * tol:
            raise ArithmeticError("Minimum-norm stage changed LS optimality")
    return point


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
    """Raw residual estimate, projected separately by ppi_result.

    Intervals use bootstrap fits, so no plug-in covariance is computed.
    """
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    n_target = target.sum()
    m_calibration = calibration.sum()
    target_prediction = target / n_target
    calibration_truth = calibration.sum(axis=1) / m_calibration
    calibration_prediction = calibration.sum(axis=0) / m_calibration
    correction = calibration_truth - calibration_prediction
    return target_prediction + correction


def project_to_simplex(vector):
    """Euclidean simplex projection along the last axis, also for bootstrap batches."""
    vector = np.asarray(vector, dtype=float)
    if vector.ndim < 1 or not vector.shape[-1] or not np.isfinite(vector).all():
        raise ValueError("Simplex projection requires finite nonempty vectors.")
    ordered = np.sort(vector, axis=-1)[..., ::-1]
    excess = np.subtract(np.cumsum(ordered, axis=-1), 1.0)
    ranks = np.arange(1, vector.shape[-1] + 1)
    active = (ordered - excess / ranks > 0).sum(axis=-1)
    threshold = np.take_along_axis(excess, (active - 1)[..., None], axis=-1) / active[..., None]
    projected = np.maximum(vector - threshold, 0.0)
    return projected / projected.sum(axis=-1, keepdims=True)


def ppi_result(target, calibration, target_draws, calibration_draws, *, bootstrap_error=None):
    """Projected original PPI point and percentiles of projected bootstrap fits."""
    raw = ppi_estimate(target, calibration)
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
    from cmdstanpy import set_cmdstan_path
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
    import arviz as az
    from xarray import Dataset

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
                parallel_chains=STAN_PARALLEL_CHAINS,
                threads_per_chain=STAN_THREADS_PER_CHAIN,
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
        rhat_stats = az.rhat(posterior, method="rank")
        ess_stats = az.ess(posterior, method="bulk")
        if not isinstance(rhat_stats, Dataset) or not isinstance(ess_stats, Dataset):
            raise RuntimeError("Stan diagnostics did not return xarray datasets")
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


def load_input(path):
    """Read UP records from a path relative to the script and keep IDs as strings."""
    import io

    path = PROJECT_ROOT / path
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    required = {"newid", "site", "y_true", "y_pred"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Input CSV must contain newid, site, y_true and y_pred columns")
    ids, truth, predictions = [], [], []
    for line, row in enumerate(reader, start=2):
        site = (row["site"] or "").strip()
        if not site:
            raise ValueError(f"Missing site at CSV line {line}")
        if site != POPULATION_SITE:
            continue
        record_id = (row["newid"] or "").strip()
        if not record_id:
            raise ValueError(f"Missing newid at CSV line {line}")
        try:
            true_code = int(row["y_true"])
            predicted_code = int(row["y_pred"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid class code at CSV line {line}") from exc
        if not (1 <= true_code <= K and 1 <= predicted_code <= K):
            raise ValueError(f"Class codes at CSV line {line} must be in 1..{K}")
        ids.append(record_id)
        truth.append(true_code - 1)
        predictions.append(predicted_code - 1)
    if len(ids) < N_TARGET + M_CALIBRATION:
        raise ValueError(
            f"Input must contain at least {N_TARGET + M_CALIBRATION} "
            f"{POPULATION_SITE} rows "
            f"for {N_TARGET} target and {M_CALIBRATION} calibration records")
    if len(ids) != len(set(ids)):
        raise ValueError("Input contains duplicate newid values")
    return (tuple(ids), np.asarray(truth, dtype=int),
            np.asarray(predictions, dtype=int)), hashlib.sha256(content).hexdigest()


def replicate_streams(seed, rep):
    """Index streams by the global replicate, independently of job partitioning."""
    streams = np.random.SeedSequence([seed, rep]).spawn(5)
    words = streams[0].generate_state(4, dtype=np.uint32)
    split_seed = sum(int(word) << (32 * index) for index, word in enumerate(words))
    stan_seeds = [int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
                  for stream in streams[3:5]]
    return split_seed, streams[1], streams[2], stan_seeds


def split_counts(data, split_seed):
    """Sample the target first, then calibration from the remaining records."""
    ids, truth, predictions = data
    rng = np.random.default_rng(split_seed)
    target_indices = rng.choice(len(ids), size=N_TARGET, replace=False)
    remaining_mask = np.ones(len(ids), dtype=bool)
    remaining_mask[target_indices] = False
    remaining_indices = np.flatnonzero(remaining_mask)
    calibration_indices = rng.choice(
        remaining_indices, size=M_CALIBRATION, replace=False)
    calibration = np.zeros((K, K), dtype=int)
    np.add.at(calibration, (truth[calibration_indices], predictions[calibration_indices]), 1)
    target = np.bincount(predictions[target_indices], minlength=K)
    return calibration_indices, target_indices, target, calibration


_WORKER_DATA: Optional[Tuple[Tuple[str, ...], np.ndarray, np.ndarray]] = None
_WORKER_SEED: Optional[int] = None
_WORKER_MODEL = None
_WORKER_DIR: Optional[str] = None


def initialize_worker(data, seed, executable, work_dir):
    from cmdstanpy import CmdStanModel

    global _WORKER_DATA, _WORKER_SEED, _WORKER_MODEL, _WORKER_DIR
    _WORKER_DATA, _WORKER_SEED, _WORKER_DIR = data, seed, work_dir
    _WORKER_MODEL = CmdStanModel(exe_file=executable)


def run_replicate(rep):
    if (_WORKER_DATA is None or _WORKER_SEED is None
            or _WORKER_MODEL is None or _WORKER_DIR is None):
        raise RuntimeError("Replication worker has not been initialized")
    started = time.monotonic()
    print(f"rep={rep}: starting split and non-Stan methods", flush=True)
    split_seed, bootstrap_stream, component_stream, stan_seeds = replicate_streams(
        _WORKER_SEED, rep)
    ids, truth, _ = _WORKER_DATA
    calibration_indices, target_indices, target, calibration = split_counts(
        _WORKER_DATA, split_seed)
    estimates = estimate_nonstan_methods(
        target, calibration, np.random.default_rng(bootstrap_stream),
        np.random.default_rng(component_stream))
    warnings = []
    for method, stan_seed in zip(STAN_METHODS, stan_seeds):
        print(f"rep={rep}: fitting {method} (elapsed {(time.monotonic() - started) / 60:.1f} min)",
              flush=True)
        estimates[method], warning = fit_stan_method(
            _WORKER_MODEL, method, target, calibration, stan_seed, _WORKER_DIR)
        if warning:
            warnings.append((rep, method, warning))

    # Full-pool labels define the fixed evaluation reference only after fitting.
    prevalence = np.bincount(truth, minlength=K) / len(truth)
    rows = result_records("tariff_up", int(target.sum()), M_CALIBRATION,
                          rep, prevalence, estimates)
    calibration_rows = [(rep, f"{split_seed:032x}", ids[index])
                        for index in calibration_indices]
    target_rows = [(rep, f"{split_seed:032x}", ids[index])
                   for index in target_indices]
    return rep, rows, calibration_rows, target_rows, warnings


def run_simulation(*, seed=SEED, reps=N_REPS, rep_start=REP_START,
                   workers=WORKERS, output=None):
    if seed < 0 or reps < 1 or rep_start < 0 or workers < 1:
        raise ValueError("seed and rep-start must be nonnegative; reps and workers must be positive")
    input_csv = INPUT_CSV
    data, input_hash = load_input(input_csv)
    print(f"Input CSV: {PROJECT_ROOT / input_csv}", flush=True)
    if output is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = OUTPUT_BASE / run_id
    else:
        output = Path(output).expanduser().resolve()
    files = ("tariff_estimates.csv", "calibration_samples.csv", "target_samples.csv",
             "stan_warnings.csv", "run_config.json")
    result_file, calibration_file, target_file, warning_file, config_file = files
    for name in files + (".run_config.completed.tmp",):
        if (output / name).exists():
            raise FileExistsError(f"Output already exists: {output / name}")

    # Fail before creating output if the required model environment is missing.
    import arviz
    import cmdstanpy
    import scipy
    from cmdstanpy import CmdStanModel
    from cmdstanpy.utils import get_logger as get_cmdstan_logger

    configure_cmdstan()
    get_cmdstan_logger().setLevel(logging.ERROR)
    config = {
        "status": "running", "input": str(input_csv), "input_sha256": input_hash,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": seed, "rep_start": rep_start, "reps": reps, "workers": workers,
        "population_site": POPULATION_SITE, "n_records": len(data[0]),
        "m_calibration": M_CALIBRATION,
        "n_target": N_TARGET, "n_unused": len(data[0]) - N_TARGET - M_CALIBRATION,
        "sampling_order": "target without replacement, then calibration from the remainder",
        "class_codes": list(range(1, K + 1)),
        "methods": list(METHODS), "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_min_usable": BOOTSTRAP_MIN_USABLE,
        "bmp_draws": BMP_COMPONENT_DRAWS, "bmp_success_threshold_exclusive": BMP_SUCCESS_THRESHOLD,
        "stan_chains": STAN_CHAINS, "stan_warmup": STAN_WARMUP,
        "stan_parallel_chains": STAN_PARALLEL_CHAINS,
        "stan_threads_per_chain": STAN_THREADS_PER_CHAIN,
        "stan_sampling": STAN_SAMPLING, "stan_max_treedepth": STAN_MAX_TREEDEPTH,
        "stan_rhat_max_exclusive": STAN_RHAT_MAX,
        "stan_bulk_ess_min": STAN_BULK_ESS_MIN, "stan_adapt_delta": STAN_ADAPT_DELTA,
        "seed_rule": "SeedSequence([seed, global_rep]).spawn(5)",
        "split_seed_encoding": "128-bit hexadecimal, least significant word first",
        "ppi": "Euclidean simplex projection of point and each bootstrap fit",
        "p_true": "Full UP evaluation-pool class proportions, used only for evaluation",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "arviz": arviz.__version__,
                     "cmdstanpy": version("cmdstanpy"),
                     "cmdstan": str(cmdstanpy.cmdstan_version())},
    }
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tariff_estimate_stan_") as work_dir:
        stan_file = Path(work_dir) / "tariff_matched.stan"
        stan_file.write_text(STAN_CODE, encoding="utf-8")
        print("Preparing the 34-class Stan model...", flush=True)
        model = CmdStanModel(stan_file=str(stan_file))
        output.mkdir(parents=True, exist_ok=True)
        print(f"Running {reps} replicates; results: {output}", flush=True)
        with ExitStack() as stack:
            result_handle = stack.enter_context((output / result_file).open(
                "x", newline="", encoding="utf-8"))
            split_handle = stack.enter_context((output / calibration_file).open(
                "x", newline="", encoding="utf-8"))
            target_handle = stack.enter_context((output / target_file).open(
                "x", newline="", encoding="utf-8"))
            warning_handle = stack.enter_context((output / warning_file).open(
                "x", newline="", encoding="utf-8"))
            config_handle = stack.enter_context((output / config_file).open("x", encoding="utf-8"))
            json.dump(config, config_handle, indent=2, ensure_ascii=False)
            config_handle.write("\n")
            config_handle.flush()
            result_writer, split_writer, target_writer, warning_writer = (
                csv.writer(result_handle), csv.writer(split_handle),
                csv.writer(target_handle), csv.writer(warning_handle))
            result_writer.writerow(RESULT_COLUMNS)
            split_writer.writerow(("rep", "split_seed_hex", "newid"))
            target_writer.writerow(("rep", "split_seed_hex", "newid"))
            warning_writer.writerow(("rep", "method", "warning"))
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=workers, initializer=initialize_worker,
                initargs=(data, seed, model.exe_file, work_dir)))
            seen_seeds, seen_samples = set(), set()
            jobs = range(rep_start, rep_start + reps)
            for completed, (rep, rows, split_rows, target_rows, warnings) in enumerate(
                    pool.map(run_replicate, jobs, chunksize=1), start=1):
                split_seed = split_rows[0][1]
                sample = tuple(sorted(row[2] for row in split_rows))
                if split_seed in seen_seeds or sample in seen_samples:
                    raise RuntimeError(f"Repeated split seed or calibration sample at rep {rep}")
                seen_seeds.add(split_seed)
                seen_samples.add(sample)
                result_writer.writerows(rows)
                split_writer.writerows(split_rows)
                target_writer.writerows(target_rows)
                warning_writer.writerows(warnings)
                for handle in (result_handle, split_handle, target_handle, warning_handle):
                    handle.flush()
                for _, method, warning in warnings:
                    print(f"Stan warning: rep={rep}, {method}: {warning}",
                          file=sys.stderr, flush=True)
                elapsed = time.monotonic() - started
                remaining = elapsed / completed * (reps - completed)
                print(f"{completed}/{reps} replicates; elapsed {elapsed / 60:.1f} min; "
                      f"ETA {remaining / 3600:.2f} h", flush=True)
        config["status"] = "completed"
        config["completed_reps"] = reps
        config["elapsed_seconds"] = time.monotonic() - started
        config_path = output / config_file
        temp_config = output / ".run_config.completed.tmp"
        with temp_config.open("x", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(str(temp_config), str(config_path))
    print(f"Completed. Results saved to: {output}", flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Root random seed (default: %(default)s).")
    parser.add_argument("--reps", type=int, default=N_REPS,
                        help="Number of replicates (default: %(default)s).")
    parser.add_argument("--rep-start", type=int, default=REP_START,
                        help="First global, zero-based replicate index (default: %(default)s).")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="Concurrent replicate processes (default: %(default)s).")
    parser.add_argument("--output", type=Path,
                        help="Output directory; defaults to a timestamped results folder.")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.rep_start < 0 or args.reps < 1 or args.workers < 1:
        parser.error("--seed and --rep-start must be nonnegative; --reps and --workers must be positive")
    return run_simulation(seed=args.seed, reps=args.reps, rep_start=args.rep_start,
                          workers=args.workers, output=args.output)


if __name__ == "__main__":
    main()
