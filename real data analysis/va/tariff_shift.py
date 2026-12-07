"""UP Tariff label-shift experiment with replayable samples and counts.

The transfer estimators follow multi_class_transfer.py; the 34-class CCC
backend uses the existing two-stage solver from tariff_estimate.py.
Copy this standalone script and predictions_calibration.csv to the server.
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

import argparse
import csv
import logging
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, Union, cast

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import betaincinv
from scipy.stats import norm




import hashlib
import json
from importlib.metadata import version

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_CSV = PROJECT_ROOT / "predictions_calibration.csv"
OUTPUT_BASE = PROJECT_ROOT / "results" / "tariff_shift"
SEED = 2026
K = 34
N_TARGET = 1000
M_CALIBRATION = 200
N_REPS = 200
REP_START = 0
SHIFT_CLASSES = (2, 4, 5, 12, 14, 15, 16, 18, 19, 30,34)
SHIFT_MULTIPLIER = 3.0
SCENARIOS = ("label_shift",)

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
STAN_WARMUP = 2000
STAN_SAMPLING = 4000
STAN_RHAT_MAX = 1.01
STAN_BULK_ESS_MIN = 400
STAN_ADAPT_DELTA = {
    "Bayes": 0.9,
    "Shrinkage-Bayes": 0.99,
}
STAN_MAX_TREEDEPTH = 12
STAN_METRIC = "diag_e"
STAN_INIT_RADIUS = 2.0
STAN_SIG_FIGS = 10
STAN_REFRESH = 100
SOLVER_TOL = 1e-10
# Normalized likelihood tolerance: at most (N+m)*1e-10 in log-likelihood.
MLE_LIKELIHOOD_TOL = 1e-10
MLE_KKT_TOL = 1e-7
MLE_PREVALENCE_TOL = 1e-5  # Distinguish separate optima from solver roundoff.

METHODS = (
    "CC", "CCC", "Shrinkage-CCC", "BMP", "Bayes", "Shrinkage-Bayes",
    "MLE", "PPI", "Labels",
)

STAN_METHODS = ("Bayes", "Shrinkage-Bayes")

RESULT_COLUMNS = (
    "scenario", "N", "m_calibration", "rep", "method", "class", "p_true",
    "estimate", "ci_low", "ci_high", "interval_available", "failure_reason",
)

STAN_CODE = r"""
data {
  int<lower=2> K;
  array[K] int<lower=0> V;
  array[K, K] int<lower=0> C;
  vector<lower=0>[K] alpha_p;
  array[K] vector<lower=0>[K] eta_M;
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
  V ~ multinomial(q);
}
""".strip() + "\n"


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


def mle_log_likelihood(target, calibration, prevalence, matrix):
    """Profile likelihood, with 0*log(0)=0 and no pseudocounts or penalty."""
    q = matrix.T @ prevalence
    c_positive, v_positive = calibration > 0, target > 0
    if (np.any(matrix[c_positive] <= 0) or np.any(q[v_positive] <= 0)
            or not np.isfinite(q).all()):
        return -np.inf
    return float(np.sum(calibration[c_positive] * np.log(matrix[c_positive]))
                 + np.sum(target[v_positive] * np.log(q[v_positive])))


def mle_minimum_norm_polytope(equality, rhs, inequality=None, upper=None):
    """Minimum ||pi||^2 in a linear feasible set; None means proven infeasible.

    An LP supplies a feasible start and a second LP verifies the convex QP's
    first-order global optimality condition. Redundant equalities are removed.
    """
    u, singular, vt = np.linalg.svd(equality, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(equality.shape)
                      * np.finfo(float).eps))
    basis = vt[:rank]
    reduced_rhs = (u[:, :rank].T @ rhs) / singular[:rank]
    if np.max(np.abs(equality @ (basis.T @ reduced_rhs) - rhs)) > SOLVER_TOL:
        return None
    lp_options = dict(primal_feasibility_tolerance=1e-10,
                      dual_feasibility_tolerance=1e-10)
    feasible = linprog(
        np.zeros(K), A_eq=basis, b_eq=reduced_rhs, A_ub=inequality, b_ub=upper,
        bounds=[(0, 1)] * K, method="highs", options=lp_options)
    if feasible.status == 2:
        return None
    if not feasible.success:
        raise ArithmeticError("MLE feasible-set LP: " + feasible.message)
    constraints = [dict(type="eq", fun=lambda p: basis @ p - reduced_rhs,
                        jac=lambda p: basis)]
    if inequality is not None:
        constraints.append(dict(type="ineq", fun=lambda p: upper - inequality @ p,
                                jac=lambda p: -inequality))
    fit = minimize(lambda p: .5 * float(p @ p), feasible.x, jac=lambda p: p,
                   method="SLSQP", bounds=[(0, 1)] * K, constraints=constraints,
                   options=dict(ftol=1e-14, maxiter=1000))
    if not fit.success:
        raise ArithmeticError("MLE minimum-norm QP: " + fit.message)
    point = clean_simplex_roundoff(fit.x)
    if (np.max(np.abs(equality @ point - rhs)) > SOLVER_TOL
            or (inequality is not None
                and np.max(inequality @ point - upper) > SOLVER_TOL)):
        raise ArithmeticError("MLE minimum-norm QP failed feasibility check.")
    certificate = linprog(
        point, A_eq=basis, b_eq=reduced_rhs, A_ub=inequality, b_ub=upper,
        bounds=[(0, 1)] * K, method="highs", options=lp_options)
    if (not certificate.success
            or point @ point - certificate.fun > MLE_KKT_TOL):
        raise ArithmeticError("MLE minimum-norm QP failed global KKT check.")
    return point


def mle_saturated_fit(target, calibration):
    """Exact MLE/minimum-norm shortcut when both multinomials attain their maxima.

    Observed rows must equal C_i/n_i. With empty rows, their combined target
    contribution can be any nonnegative residual. Thus the FULL maximizer set
    in pi is a convex polytope; empty rows are not fixed at their initial values.
    """
    qhat = target / target.sum()
    observed = calibration.sum(axis=1) > 0
    matrix = ccc_calibration_matrix(calibration)
    if observed.all():
        if np.linalg.matrix_rank(matrix) == K:
            try:
                point = clean_simplex_roundoff(np.linalg.solve(matrix.T, qhat))
            except (ArithmeticError, np.linalg.LinAlgError):
                return None
            if np.max(np.abs(matrix.T @ point - qhat)) > SOLVER_TOL:
                return None
        else:
            point = mle_minimum_norm_polytope(
                np.vstack((np.ones(K), matrix.T)), np.r_[1., qhat])
            if point is None:
                return None
    else:
        design = matrix.T.copy()
        design[:, ~observed] = 0
        point = mle_minimum_norm_polytope(
            np.ones((1, K)), np.ones(1), design, qhat)
        if point is None:
            raise ArithmeticError("Empty-row saturated MLE set unexpectedly infeasible.")
        residual = qhat - design @ point
        missing_mass = point[~observed].sum()
        if missing_mass > SOLVER_TOL:
            if residual.min() < -SOLVER_TOL:
                raise ArithmeticError("Negative target residual in empty-row MLE.")
            remainder = np.maximum(residual, 0)
            if remainder.sum() <= 0:
                raise ArithmeticError("Missing target mass in empty-row MLE.")
            matrix[~observed] = remainder / remainder.sum()
        # If missing_mass is zero, these rows have no target likelihood weight.
        if np.max(np.abs(matrix.T @ point - qhat)) > 5 * SOLVER_TOL:
            raise ArithmeticError("Empty-row MLE failed target-fit check.")
    positive_c, positive_v = calibration > 0, target > 0
    empirical = ccc_calibration_matrix(calibration)
    upper = float(np.sum(calibration[positive_c] * np.log(empirical[positive_c]))
                  + np.sum(target[positive_v] * np.log(qhat[positive_v])))
    actual = mle_log_likelihood(target, calibration, point, matrix)
    if (not np.isfinite(actual) or abs(actual - upper)
            > MLE_LIKELIHOOD_TOL * (target.sum() + calibration.sum())):
        raise ArithmeticError("Saturated MLE did not attain likelihood upper bound.")
    return point, matrix


def mle_initial_values(calibration):
    """Deterministic starts, isolated from the simulation's random streams.

    Empty rows start uniform and remain free parameters. The small positive
    initialization is never added to the likelihood or bootstrap counts.
    """
    initial_matrix = (calibration + 1e-6) / (
        calibration.sum(axis=1, keepdims=True) + K * 1e-6)
    uniform = np.full(K, 1 / K)
    yield np.r_[uniform, initial_matrix.ravel()]
    labels = (calibration.sum(axis=1) + 1e-6) / (calibration.sum() + K * 1e-6)
    yield np.r_[labels, np.full(K * K, 1 / K)]
    for i in range(K):
        peaked = np.full(K, .05 / (K - 1))
        peaked[i] = .95
        yield np.r_[peaked, initial_matrix.ravel()]


def mle_interior_initial_values(target, calibration):
    """Extra starts with target-supported prediction columns.

    An almost-empty fitted prediction column can give enormous scores when
    target counts in that column are positive. Mixing the empirical rows with
    a positive target distribution avoids this initialization problem. These
    values are starts only; no pseudocounts enter the likelihood.
    """
    target_distribution = (target + .1) / (target.sum() + .1 * K)
    matrix = (.85 * ccc_calibration_matrix(calibration)
              + .15 * target_distribution[None, :])
    yield np.r_[np.full(K, 1 / K), matrix.ravel()]
    labels = (calibration.sum(axis=1) + .5) / (calibration.sum() + .5 * K)
    yield np.r_[labels, matrix.ravel()]
    for i in range(K):
        peaked = np.full(K, .05 / (K - 1))
        peaked[i] = .95
        yield np.r_[peaked, matrix.ravel()]


def mle_alternating_start(target, calibration, start, max_cycles=40):
    """Alternate the concave pi and M subproblems, returning a joint-fit start.

    Each accepted block update is feasible and nondecreasing in likelihood.
    Alternating updates can still converge to a nonglobal stationary point;
    a joint optimization and multistart comparison must follow them.
    The returned trace is useful for checking monotonicity in small tests.
    """
    p, matrix = start[:K].copy(), start[K:].reshape(K, K).copy()
    positive_v, positive_c = target > 0, calibration > 0
    n_target = float(target.sum())
    total = n_target + calibration.sum()
    row_equalities = np.zeros((K, K * K))
    for i in range(K):
        row_equalities[i, K * i:K * (i + 1)] = 1

    def p_objective(point):
        q = matrix.T @ point
        if np.any(q[positive_v] <= 0):
            return np.inf, np.zeros(K)
        score = np.divide(target, q, out=np.zeros(K), where=positive_v)
        loss = -np.sum(target[positive_v] * np.log(q[positive_v])) / n_target
        return loss, -matrix @ score / n_target

    def matrix_objective(values):
        rows = values.reshape(K, K)
        likelihood = mle_log_likelihood(target, calibration, p, rows)
        if not np.isfinite(likelihood):
            return np.inf, np.zeros(K * K)
        q = rows.T @ p
        score_q = np.divide(target, q, out=np.zeros(K), where=positive_v)
        score_m = np.divide(calibration, rows, out=np.zeros((K, K)), where=positive_c)
        return -likelihood / total, -(score_m + p[:, None] * score_q).ravel() / total

    likelihood = mle_log_likelihood(target, calibration, p, matrix)
    trace = [likelihood]
    for _ in range(max_cycles):
        fit = minimize(p_objective, p, jac=True, method="SLSQP",
                       bounds=[(0, 1)] * K,
                       constraints=[dict(type="eq", fun=lambda z: z.sum() - 1,
                                         jac=lambda z: np.ones(K))],
                       options=dict(ftol=1e-13, maxiter=500))
        if not fit.success:
            break
        try:
            candidate = clean_simplex_roundoff(fit.x)
        except ArithmeticError:
            break
        candidate_likelihood = mle_log_likelihood(target, calibration, candidate, matrix)
        if not np.isfinite(candidate_likelihood) or candidate_likelihood < likelihood:
            break
        p = candidate
        trace.append(candidate_likelihood)
        fit = minimize(matrix_objective, matrix.ravel(), jac=True, method="SLSQP",
                       bounds=[(0, 1)] * (K * K),
                       constraints=[dict(type="eq", fun=lambda z: row_equalities @ z - 1,
                                         jac=lambda z: row_equalities)],
                       options=dict(ftol=1e-13, maxiter=1000))
        if not fit.success:
            break
        try:
            rows = np.stack([clean_simplex_roundoff(row)
                             for row in fit.x.reshape(K, K)])
        except ArithmeticError:
            break
        new_likelihood = mle_log_likelihood(target, calibration, p, rows)
        if not np.isfinite(new_likelihood) or new_likelihood < candidate_likelihood:
            break
        matrix = rows
        trace.append(new_likelihood)
        if new_likelihood - likelihood < 1e-9:
            break
        likelihood = new_likelihood
    return np.r_[p, matrix.ravel()], np.asarray(trace)


def mle_estimate(target, calibration, initial_fit=None, *, alternating=False):
    """Joint label-shift MLE, then minimum ||pi||^2 at the best likelihood.

    rho profiles out as n/m. The saturated branch is globally certified.
    Otherwise retain the original K+2 starts, add K+2 interior starts and
    an optional original-data fit, and refine the best numerical likelihood.
    Optional alternating convex block fits provide additional starts;
    finite multistart is NOT a proof of global optimality. The second stage
    constrains the likelihood (within MLE_LIKELIHOOD_TOL per observation),
    varies BOTH pi and M, and never adds a ridge term to the likelihood.
    Returns (pi, M); numerical failures raise and are recorded by the caller.
    """
    target, calibration = np.asarray(target, float), np.asarray(calibration, float)
    if (target.shape != (K,) or calibration.shape != (K, K)
            or not np.isfinite(target).all() or not np.isfinite(calibration).all()
            or np.any(target < 0) or np.any(calibration < 0)
            or target.sum() <= 0 or calibration.sum() <= 0):
        raise ValueError("MLE requires finite nonnegative counts and positive N, m.")
    saturated = mle_saturated_fit(target, calibration)
    if saturated is not None:
        return saturated
    total = float(target.sum() + calibration.sum())
    positive_c, positive_v = calibration > 0, target > 0

    def objective(parameters):
        p, matrix = parameters[:K], parameters[K:].reshape(K, K)
        likelihood = mle_log_likelihood(target, calibration, p, matrix)
        if not np.isfinite(likelihood):
            return np.inf, np.zeros_like(parameters)
        q = matrix.T @ p
        score_q = np.divide(target, q, out=np.zeros(K), where=positive_v)
        score_m = np.divide(calibration, matrix, out=np.zeros((K, K)), where=positive_c)
        gradient = -np.r_[matrix @ score_q,
                          (score_m + p[:, None] * score_q).ravel()] / total
        return -likelihood / total, gradient

    equalities = np.zeros((K + 1, K + K * K))
    equalities[0, :K] = 1
    for i in range(K):
        equalities[i + 1, K + i * K:K + (i + 1) * K] = 1
    constraints = [dict(type="eq", fun=lambda x: equalities @ x - 1,
                        jac=lambda x: equalities)]
    bounds = [(0, 1)] * (K + K * K)

    def checked(fit):
        if not fit.success or not np.isfinite(fit.x).all():
            return None
        try:
            p = clean_simplex_roundoff(fit.x[:K])
            matrix = np.stack([clean_simplex_roundoff(row)
                               for row in fit.x[K:].reshape(K, K)])
        except ArithmeticError:
            return None
        x = np.r_[p, matrix.ravel()]
        value, gradient = objective(x)
        if not np.isfinite(value):
            return None
        return x, value, gradient

    def optimize(start, ftol=1e-13, maxiter=2000):
        fit = minimize(objective, start, jac=True, method="SLSQP", bounds=bounds,
                       constraints=constraints,
                       options=dict(ftol=ftol, maxiter=maxiter))
        candidate = checked(fit)
        if candidate is None:
            return None
        # A feasible descent direction on any simplex must be negligible.
        x, _, gradient = candidate
        errors = [gradient[:K] @ x[:K] - gradient[:K].min()]
        for i in range(K):
            section = slice(K + i * K, K + (i + 1) * K)
            errors.append(gradient[section] @ x[section] - gradient[section].min())
        if max(errors) > MLE_KKT_TOL:
            refined = minimize(objective, x, jac=True, method="SLSQP", bounds=bounds,
                               constraints=constraints,
                               options=dict(ftol=1e-15, maxiter=4000))
            candidate = checked(refined)
            if candidate is None:
                return None
            x, _, gradient = candidate
            sections = [slice(0, K)] + [slice(K + i*K, K + (i+1)*K) for i in range(K)]
            if max(gradient[s] @ x[s] - gradient[s].min() for s in sections) > MLE_KKT_TOL:
                return None
        return candidate

    starts = list(mle_initial_values(calibration))
    if initial_fit is not None:
        initial_p, initial_matrix = initial_fit
        initial_p = clean_simplex_roundoff(initial_p)
        initial_matrix = np.stack([clean_simplex_roundoff(row) for row in initial_matrix])
        if initial_matrix.shape != (K, K):
            raise ValueError("MLE warm start requires a K by K matrix.")
        starts.append(np.r_[initial_p, initial_matrix.ravel()])
    interior = list(mle_interior_initial_values(target, calibration))
    starts.extend(interior)
    if alternating:
        for start in interior:
            refined, _ = mle_alternating_start(target, calibration, start)
            starts.append(refined)
    candidates = [candidate for start in starts
                  if (candidate := optimize(start)) is not None]
    if not candidates:
        raise ArithmeticError("MLE: no converged feasible multistart fit.")
    for _ in range(3):
        best_loss = min(item[1] for item in candidates)
        tied = [item for item in candidates if item[1] - best_loss <= MLE_LIKELIHOOD_TOL]
        if np.max(np.ptp([item[0][:K] for item in tied], axis=0)) > MLE_PREVALENCE_TOL:
            # Verify apparent ties with tighter likelihood optimization first.
            polished = []
            for candidate in tied:
                refined = optimize(candidate[0], ftol=1e-15, maxiter=4000)
                polished.append(refined if refined is not None and refined[1] <= candidate[1]
                                else candidate)
            candidates = [item for item in candidates if item[1] - best_loss > MLE_LIKELIHOOD_TOL] + polished
            best_loss = min(item[1] for item in candidates)
            tied = [item for item in candidates if item[1] - best_loss <= MLE_LIKELIHOOD_TOL]
        if np.max(np.ptp([item[0][:K] for item in tied], axis=0)) <= MLE_PREVALENCE_TOL:
            # Starts agree on pi: do not shrink a unique estimate merely because
            # the numerical likelihood tolerance admits nearby inferior fits.
            chosen = min(tied, key=lambda item: item[1])[0]
            return chosen[:K], chosen[K:].reshape(K, K)
        # Minimize over the likelihood-level set, not just the list of candidates.
        level_constraints = constraints + [dict(
            type="ineq", fun=lambda x: best_loss + MLE_LIKELIHOOD_TOL - objective(x)[0],
            jac=lambda x: -objective(x)[1])]
        solutions = []
        improved = []
        for start, _, _ in tied:
            fit = minimize(lambda x: .5 * float(x[:K] @ x[:K]), start,
                           jac=lambda x: np.r_[x[:K], np.zeros(K*K)],
                           method="SLSQP", bounds=bounds, constraints=level_constraints,
                           options=dict(ftol=1e-14, maxiter=2000))
            candidate = checked(fit)
            if candidate is None:
                continue
            if candidate[1] < best_loss - MLE_LIKELIHOOD_TOL:
                refined = optimize(candidate[0])
                if refined is not None:
                    improved.append(refined)
            elif candidate[1] <= best_loss + MLE_LIKELIHOOD_TOL + 1e-14:
                solutions.append(candidate)
        if improved:
            candidates.extend(improved)
            continue
        if not solutions:
            raise ArithmeticError("MLE minimum-pi-norm likelihood-level optimization failed.")
        chosen = min(solutions, key=lambda item: float(item[0][:K] @ item[0][:K]))[0]
        return chosen[:K], chosen[K:].reshape(K, K)
    raise ArithmeticError("MLE likelihood kept improving during minimum-norm refinement.")


def mle_bootstrap_from_draws(target_draws, calibration_draws, initial_fit=None):
    """Attempt all paired draws; use all successes if the minimum is met."""
    if (np.shape(target_draws) != (BOOTSTRAP_DRAWS, K)
            or np.shape(calibration_draws) != (BOOTSTRAP_DRAWS, K, K)):
        raise ValueError(f"Bootstrap requires all {BOOTSTRAP_DRAWS} paired draws.")
    if not 1 <= BOOTSTRAP_MIN_USABLE <= BOOTSTRAP_DRAWS:
        raise ValueError("Invalid minimum usable bootstrap count.")
    estimates = []
    first_error = None
    for index, (target, calibration) in enumerate(zip(target_draws, calibration_draws)):
        try:
            point, _ = mle_estimate(target, calibration, initial_fit=initial_fit)
            if np.shape(point) != (K,):
                raise ValueError("Bootstrap MLE must return a K-vector.")
            # Validate without changing the estimator's returned coordinates.
            clean_simplex_roundoff(point)
            point = np.array(point, dtype=float, copy=True)
        except Exception as exc:
            if first_error is None:
                first_error = (f"draw {index + 1}: {type(exc).__name__}: {exc}")
            continue
        estimates.append(point)
    usable = len(estimates)
    failed = BOOTSTRAP_DRAWS - usable
    if usable < BOOTSTRAP_MIN_USABLE:
        raise RuntimeError(
            f"bootstrap_insufficient_usable: {usable}/{BOOTSTRAP_DRAWS} usable; "
            f"minimum={BOOTSTRAP_MIN_USABLE}; failed={failed}; first failure: {first_error}")
    if failed:
        warnings.warn(
            f"MLE bootstrap: {usable}/{BOOTSTRAP_DRAWS} usable; failed={failed}; "
            f"percentile interval uses all successful fits; first failure: {first_error}",
            RuntimeWarning, stacklevel=2)
    return np.quantile(np.asarray(estimates), INTERVAL_PROBS, axis=0)


def estimate_mle(target, calibration, target_draws, calibration_draws,
                 *, bootstrap_error=None):
    """Keep the original point estimate if a bootstrap fit fails."""
    try:
        point, matrix = mle_estimate(target, calibration)
    except Exception as exc:
        return unavailable_result(f"Point MLE: {type(exc).__name__}: {exc}")
    if bootstrap_error is not None:
        return unavailable_result(bootstrap_error, estimate=point)
    try:
        low, high = mle_bootstrap_from_draws(
            target_draws, calibration_draws, initial_fit=(point, matrix))
    except Exception as exc:
        return unavailable_result(f"{type(exc).__name__}: {exc}", estimate=point)
    return numerical_result(point, low, high)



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
    """Require finite ordered bounds; retain endpoints outside [0,1].

    Point estimates are retained separately from interval availability.
    """
    estimate, low, high = (np.array(values, dtype=float, copy=True) for values in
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
    low[~available] = np.nan
    high[~available] = np.nan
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
    excess = np.subtract(np.cumsum(ordered, axis=-1), 1.0)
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
    """Compute raw-centered Wald bounds without truncation or domain rejection."""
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
    """Reject the whole method if any p component fails R-hat or bulk ESS."""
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
                parallel_chains=1,
                threads_per_chain=1,
                chain_ids=list(range(1, STAN_CHAINS + 1)),
                seed=int(seed),
                iter_warmup=STAN_WARMUP,
                iter_sampling=STAN_SAMPLING,
                thin=1,
                adapt_delta=STAN_ADAPT_DELTA[method],
                max_treedepth=STAN_MAX_TREEDEPTH,
                metric=STAN_METRIC,
                inits=STAN_INIT_RADIUS,
                adapt_engaged=True,
                save_warmup=False,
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


def load_input(path=INPUT_CSV):
    import io
    content = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig'), newline=''))
    required = {'newid', 'site', 'y_true', 'y_pred'}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError('Input must contain newid, site, y_true, y_pred')
    ids, truth, predictions = [], [], []
    for line, row in enumerate(reader, 2):
        record_id = (row['newid'] or '').strip()
        if not record_id or (row['site'] or '').strip() != 'UP':
            raise ValueError(f'Missing ID or non-UP site on line {line}')
        try:
            true, pred = int(row['y_true']), int(row['y_pred'])
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid label on line {line}') from exc
        if not (1 <= true <= K and 1 <= pred <= K):
            raise ValueError(f'Label outside 1..{K} on line {line}')
        ids.append(record_id)
        truth.append(true - 1)
        predictions.append(pred - 1)
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate newid values')
    if len(ids) < N_TARGET + M_CALIBRATION:
        raise ValueError('Not enough UP records for target and calibration samples')
    return (tuple(ids), np.asarray(truth, dtype=int), np.asarray(predictions, dtype=int)), hashlib.sha256(content).hexdigest()


def replicate_seeds(seed, rep):
    """Named 128-bit child seeds; indices remain stable across process layouts."""
    names = ('target', 'shift_calibration',
             'label_shift_bootstrap', 'label_shift_BMP', 'label_shift_Bayes', 'label_shift_Shrinkage-Bayes')
    streams = np.random.SeedSequence([seed, rep]).spawn(len(names))
    return {name: sum(int(word) << (32*i) for i, word in enumerate(stream.generate_state(4)))
            for name, stream in zip(names, streams)}


def draw_inputs(data, seeds):
    ids, truth, predictions = data
    target_idx = np.random.default_rng(seeds['target']).choice(len(ids), N_TARGET, replace=False)
    mask = np.ones(len(ids), dtype=bool)
    mask[target_idx] = False
    candidates = np.flatnonzero(mask)
    weights = np.where(np.isin(truth[candidates] + 1, SHIFT_CLASSES), SHIFT_MULTIPLIER, 1.0)
    # Sequential PPS sampling: at each draw renormalize after removing the selected record.
    rng = np.random.default_rng(seeds['shift_calibration'])
    remaining, remaining_weights = candidates.copy(), weights.copy()
    shift_idx = np.empty(M_CALIBRATION, dtype=int)
    for j in range(M_CALIBRATION):
        pick = rng.choice(len(remaining), p=remaining_weights / remaining_weights.sum())
        shift_idx[j] = remaining[pick]
        remaining = np.delete(remaining, pick)
        remaining_weights = np.delete(remaining_weights, pick)
    target = np.bincount(predictions[target_idx], minlength=K)
    result = {}
    for scenario, indices in (('label_shift', shift_idx),):
        calibration = np.zeros((K, K), dtype=int)
        np.add.at(calibration, (truth[indices], predictions[indices]), 1)
        result[scenario] = (indices, target.copy(), calibration)
    return target_idx, result


_WORKER_DATA: Optional[Tuple[Tuple[str, ...], np.ndarray, np.ndarray]] = None
_WORKER_SEED: Optional[int] = None
_WORKER_MODEL = None
_WORKER_DIR: Optional[str] = None


def initialize_worker(data, seed, executable, work_dir):
    from cmdstanpy import CmdStanModel
    global _WORKER_DATA, _WORKER_SEED, _WORKER_MODEL, _WORKER_DIR
    _WORKER_DATA, _WORKER_SEED = data, seed
    _WORKER_MODEL, _WORKER_DIR = CmdStanModel(exe_file=executable), work_dir


def run_replicate(rep):
    if (_WORKER_DATA is None or _WORKER_SEED is None
            or _WORKER_MODEL is None or _WORKER_DIR is None):
        raise RuntimeError('Replication worker has not been initialized')
    ids, truth, _ = _WORKER_DATA
    seeds = replicate_seeds(_WORKER_SEED, rep)
    target_idx, cases = draw_inputs(_WORKER_DATA, seeds)
    output, warnings_out = [], []
    for scenario, (indices, target, calibration) in cases.items():
        print(f'rep={rep}, {scenario}: fitting methods', flush=True)
        estimates = estimate_nonstan_methods(target, calibration,
                     np.random.default_rng(seeds[scenario + '_bootstrap']),
                     np.random.default_rng(seeds[scenario + '_BMP']))
        for method in STAN_METHODS:
            # CmdStan accepts a 32-bit positive integer.
            stan_seed = seeds[scenario + '_' + method] % (2**32 - 1) + 1
            estimates[method], warning = fit_stan_method(_WORKER_MODEL, method, target, calibration, stan_seed, _WORKER_DIR)
            if warning:
                warnings_out.append((rep, scenario, method, warning))
        # Only after fitting: target labels serve evaluation, never fitting.
        prevalence = np.bincount(truth, minlength=K) / len(truth)
        rows = []
        for method in METHODS:
            result = estimates[method]
            for i in range(K):
                rows.append((scenario, N_TARGET, M_CALIBRATION, rep, method, i+1,
                             float(prevalence[i]), float(result['estimate'][i]),
                             float(result['ci_low'][i]), float(result['ci_high'][i]),
                             bool(result['interval_available'][i]), str(result['failure_reason'][i])))
        output.append((scenario, indices, target, calibration, rows))
    return rep, target_idx, seeds, output, warnings_out


def run_simulation(*, seed=SEED, reps=N_REPS, rep_start=REP_START, workers=WORKERS, output=None):
    if seed < 0 or reps < 1 or rep_start < 0 or workers < 1:
        raise ValueError('Invalid seed, repetition range or worker count')
    data, input_hash = load_input()
    output = (Path(output).expanduser().resolve() if output is not None else
              OUTPUT_BASE / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    filenames = ('tariff_estimates.csv', 'target_ids.csv', 'calibration_ids.csv',
                 'random_seeds.csv', 'target_counts.csv', 'calibration_counts.csv',
                 'stan_warnings.csv', 'run_config.json')
    for name in filenames + ('.run_config.completed.tmp',):
        if (output / name).exists():
            raise FileExistsError(f'Output already exists: {output / name}')
    import arviz
    import scipy
    import cmdstanpy
    from cmdstanpy import CmdStanModel
    from cmdstanpy.utils import get_logger as get_cmdstan_logger
    configure_cmdstan()
    get_cmdstan_logger().setLevel(logging.ERROR)
    config = {'status': 'running', 'input': str(INPUT_CSV), 'input_sha256': input_hash,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'seed': seed, 'rep_start': rep_start, 'reps': reps, 'workers': workers,
              'n_records': len(data[0]), 'n_target': N_TARGET, 'm_calibration': M_CALIBRATION,
              'class_codes': list(range(1, K+1)), 'scenarios': list(SCENARIOS),
              'shift_classes': SHIFT_CLASSES, 'shift_multiplier': SHIFT_MULTIPLIER,
              'seed_rule': 'SeedSequence([seed, global_rep]).spawn(6), 128-bit little-endian words; Stan seed = child % (2**32-1)+1',
              'methods': METHODS, 'bootstrap_draws': BOOTSTRAP_DRAWS, 'bootstrap_min_usable': BOOTSTRAP_MIN_USABLE,
              'bmp_draws': BMP_COMPONENT_DRAWS, 'bmp_success_threshold_exclusive': BMP_SUCCESS_THRESHOLD,
              'stan_chains': STAN_CHAINS, 'stan_warmup': STAN_WARMUP, 'stan_sampling': STAN_SAMPLING,
              'stan_rhat_max_exclusive': STAN_RHAT_MAX, 'stan_bulk_ess_min': STAN_BULK_ESS_MIN,
              'stan_adapt_delta': STAN_ADAPT_DELTA,
              'p_true': 'target sample labels, evaluated after fitting',
              'versions': {'python': sys.version.split()[0], 'numpy': np.__version__, 'scipy': scipy.__version__,
                           'arviz': arviz.__version__, 'cmdstanpy': version('cmdstanpy'), 'cmdstan': str(cmdstanpy.cmdstan_version())}}
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix='tariff_shift_stan_') as work_dir:
        stan_file = Path(work_dir) / 'tariff_shift.stan'
        stan_file.write_text(STAN_CODE, encoding='utf-8')
        model = CmdStanModel(stan_file=str(stan_file))
        output.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            handles = [stack.enter_context((output / name).open('x', newline='', encoding='utf-8')) for name in filenames[:-1]]
            writers = [csv.writer(handle) for handle in handles]
            headers = (RESULT_COLUMNS, ('rep','newid'), ('rep','scenario','newid'),
                       ('rep','stream','seed_hex','stan_seed'), ('rep','scenario','predicted_class','count'),
                       ('rep','scenario','true_class','predicted_class','count'), ('rep','scenario','method','warning'))
            for writer, header in zip(writers, headers):
                writer.writerow(header)
            config_path = output / filenames[-1]
            with config_path.open('x', encoding='utf-8') as f:
                json.dump(config, f, indent=2); f.write('\n')
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                                        initargs=(data, seed, model.exe_file, work_dir)))
            for done, (rep, target_idx, seeds, cases, warning_rows) in enumerate(pool.map(run_replicate, range(rep_start, rep_start+reps), chunksize=1), 1):
                writers[1].writerows((rep, data[0][i]) for i in target_idx)
                for name, value in seeds.items():
                    stan_seed = value % (2**32-1) + 1 if name.endswith(('_Bayes', '_Shrinkage-Bayes')) else ''
                    writers[3].writerow((rep, name, f'{value:032x}', stan_seed))
                for scenario, indices, target, calibration, rows in cases:
                    writers[0].writerows(rows)
                    writers[2].writerows((rep, scenario, data[0][i]) for i in indices)
                    writers[4].writerows((rep, scenario, j+1, int(v)) for j, v in enumerate(target))
                    writers[5].writerows((rep, scenario, i+1, j+1, int(calibration[i,j])) for i in range(K) for j in range(K))
                writers[6].writerows(warning_rows)
                for handle in handles: handle.flush()
                print(f'{done}/{reps} repetitions completed; elapsed {(time.monotonic()-started)/60:.1f} min', flush=True)
        config.update(status='completed', completed_reps=reps, elapsed_seconds=time.monotonic()-started)
        temp_config = output / '.run_config.completed.tmp'
        with temp_config.open('x', encoding='utf-8') as f:
            json.dump(config, f, indent=2); f.write('\n')
        os.replace(str(temp_config), str(config_path))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--reps', type=int, default=N_REPS)
    parser.add_argument('--rep-start', type=int, default=REP_START)
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.rep_start < 0 or args.reps < 1 or args.workers < 1:
        parser.error('seed and rep-start must be nonnegative; reps and workers must be positive')
    return run_simulation(seed=args.seed, reps=args.reps, rep_start=args.rep_start, workers=args.workers, output=args.output)


if __name__ == '__main__':
    main()


