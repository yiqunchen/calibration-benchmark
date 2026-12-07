"""Standalone K=20 label-shift simulation with independent target PI and RHO.

Put va_k20_ml.csv beside this script and run: python k20_transfer.py
Scenario, target PI, sample-size settings and seed mapping follow k20_matched.py.
The calibration population uses the separate RHO vector below and the same M.
Estimators, priors, Stan model and failure rules follow multi_class_transfer.py;
the K=20 simplex solver preserves the same two-stage optimization objective.

CCC, S-CCC and MLE each attempt all 1500 paired bootstrap fits and use every
successful fit when at least 1200 succeed. BMP attempts all 4000
draws and uses all successful corrections only when more than 3000 succeed.
MLE uses batched Newton with the same fallback and tie rules as k20_transfer_mle.py.
PPI projects the point estimate and paired bootstrap fits onto the simplex.
Bayes/S-Bayes use four parallel chains, 2000 warmup and 4000 sampling draws per chain;
all p components need rank R-hat < 1.01 and bulk ESS >= 400.

Optional overrides: --reps 10 --rep-start 0 --workers 4 --output results/job_001
The only saved output is K20_Ml.csv under results/k20_transfer/<timestamp>/,
or in the specified output directory. Existing result CSVs are protected.
Stan files use temporary directories and are removed when the run finishes.
No other project Python script is imported. Requires numpy, scipy, arviz,
xarray, cmdstanpy and an installed CmdStan toolchain.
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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from threading import local
from typing import Any, Callable, List, Tuple, Union, cast

import numpy as np
import arviz as az
from cmdstanpy import CmdStanModel, set_cmdstan_path
from cmdstanpy.utils import get_logger as get_cmdstan_logger
from scipy.linalg.lapack import get_lapack_funcs
from scipy.optimize import linprog, minimize
from scipy.special import betaincinv
from scipy.stats import norm
from xarray import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent
MATRIX_CSV = PROJECT_ROOT / "va_k20_ml.csv"
OUTPUT_BASE = PROJECT_ROOT / "results" / "k20_transfer"

K = 20
SEED = 2026
N_REPS = 500             
REP_START = 0
WORKERS = 4
SAMPLE_SIZE_SETTINGS = (
    (20000, 1000),
)
BOOTSTRAP_DRAWS = 1500
BOOTSTRAP_MIN_USABLE = 1200
BMP_COMPONENT_DRAWS = 4000
BMP_SUCCESS_THRESHOLD = 3000
STAN_CHAINS = 4
STAN_RHAT_MAX = 1.01
STAN_BULK_ESS_MIN = 400
STAN_WARMUP = 3000
STAN_SAMPLING = 6000
STAN_ADAPT_DELTA = {
    "Bayes": 0.9,
    "Shrinkage-Bayes": 0.99,
}
PROGRESS_EVERY = 1

PI = np.array([
    .035, .040, .015, .009, .004, .012, .026, .072, .011, .006,
    .043, .170, .120, .065, .055, .032, .060, .091, .045, .089,
], dtype=float)

# Random calibration prevalence; target prevalence remains PI above.
RHO = np.array([
    .038, .043, .016, .010, .006, .013, .028, .070, .012, .008,
    .045, .156, .115, .067, .057, .033, .062, .088, .047, .086,
], dtype=float)
P_SCENARIOS = {"fixed": PI}
M_SCENARIOS = {}
SCENARIOS = {"K20_Ml": ("fixed", "Ml")}
RESULT_FILES = {"K20_Ml": "K20_Ml.csv"}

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

STAN_MAX_TREEDEPTH = 12
STAN_METRIC = "diag_e"
STAN_INIT_RADIUS = 2.0
STAN_SIG_FIGS = 10
STAN_REFRESH = 100
SOLVER_TOL = 1e-10
# Preserve the transfer MLE tolerances at K=20.
MLE_LIKELIHOOD_TOL = 1e-10
MLE_KKT_TOL = 1e-7
MLE_PREVALENCE_TOL = 1e-5  # Distinguish separate optima from solver roundoff.
MLE_EM_NEAR_TOL=1e-6  # Per-observation loss window for SLSQP refinement (reference solver).
MLE_EM_MAX_ITER=3000
MLE_SOLVER="newton"  # "newton" (fast, default) or "reference" (original SQUAREM + SLSQP).
MLE_BARRIER_START=0.3  # Initial log-barrier weight, in count units (like a 0.3 pseudo-count).
MLE_BARRIER_FINAL=1e-10  # Final barrier weight; numerically the unpenalized problem.
MLE_NEWTON_TOL=1e-7  # Scaled KKT residual (count units) required at the final barrier weight.
MLE_NEWTON_MAX_ITER=150
MLE_ACTIVE_TOL=1e-9  # Coordinates below this (multiplier > 0.1 count) are set to exactly 0.
MLE_FLAT_TOL=1e-9  # Per-observation profile curvature below this => possible tie => reference solver.
MLE_BATCH_FITS=4  # Datasets solved together (each contributes K+2 starts); small batches stay in cache.
MLE_INTERVAL_PROBS = (0.025, 0.975)  # Match the standalone MLE percentile probabilities exactly.
_IDX = np.arange(K)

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


def validate_settings() -> None:
    if not 0 <= BMP_SUCCESS_THRESHOLD < BMP_COMPONENT_DRAWS:
        raise ValueError("Require 0 <= BMP_SUCCESS_THRESHOLD < BMP_COMPONENT_DRAWS.")
    if not 1 <= BOOTSTRAP_MIN_USABLE <= BOOTSTRAP_DRAWS:
        raise ValueError("Require 1 <= BOOTSTRAP_MIN_USABLE <= BOOTSTRAP_DRAWS.")
    if not SCENARIOS:
        raise ValueError("At least one K=20 transfer scenario is required.")
    if len(set(RESULT_FILES.values())) != len(SCENARIOS):
        raise ValueError("Each scenario must have a distinct result CSV.")
    if (not SAMPLE_SIZE_SETTINGS
            or len(set(SAMPLE_SIZE_SETTINGS)) != len(SAMPLE_SIZE_SETTINGS)):
        raise ValueError("Sample-size settings must be nonempty and distinct.")
    if any(n_target < 1 or m_calibration < 1 for n_target, m_calibration in SAMPLE_SIZE_SETTINGS):
        raise ValueError("Every N and m must be positive.")
    for name, prevalence in P_SCENARIOS.items():
        if (
            prevalence.shape != (K,)
            or np.any(prevalence <= 0.0)
            or not np.isclose(prevalence.sum(), 1.0)
        ):
            raise ValueError(f"Prevalence scenario {name!r} must be a positive K-simplex.")
    if RHO.shape != (K,) or np.any(RHO <= 0.0) or not np.isclose(RHO.sum(), 1.0):
        raise ValueError("Calibration prevalence rho must be a positive K-simplex.")
    for name, matrix in M_SCENARIOS.items():
        if matrix.shape != (K, K) or np.any(matrix < 0.0):
            raise ValueError(f"Classifier scenario {name!r} must be nonnegative and K by K.")
        if not np.allclose(matrix.sum(axis=1), 1.0):
            raise ValueError(f"Each row of classifier scenario {name!r} must sum to one.")
    for scenario, (prevalence_name, matrix_name) in SCENARIOS.items():
        if prevalence_name not in P_SCENARIOS or matrix_name not in M_SCENARIOS:
            raise ValueError(f"Scenario {scenario!r} references an unknown component.")
    if not np.allclose(ETA_SHRINK.sum(axis=1), ANCHOR_STRENGTH):
        raise ValueError("Each shrinkage-prior row must have the requested strength.")



def load_matrix():
    """Read the labeled CSV, align columns to rows, and normalize each row."""
    with MATRIX_CSV.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    columns = rows[0][1:]
    labels = [row[0] for row in rows[1:]]
    order = [columns.index(label) for label in labels]
    matrix = np.array([row[1:] for row in rows[1:]], dtype=float)[:, order]
    return matrix / matrix.sum(axis=1, keepdims=True)


def generate_counts(
    n_target: int,
    m_calibration: int,
    prevalence,
    calibration_prevalence,
    matrix,
    rng: np.random.Generator,
):
    """Generate independent target and random calibration counts with shared M."""
    target_prediction = matrix.T @ prevalence
    target = rng.multinomial(n_target, target_prediction)
    calibration = rng.multinomial(
        m_calibration, (calibration_prevalence[:, None] * matrix).ravel()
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
    """Separate minimum-norm QP at the fixed LS fit, without a ridge penalty."""
    equality = np.vstack((design, np.ones(design.shape[1])))
    _, singular, vt = np.linalg.svd(equality, full_matrices=False)
    rank = int(np.sum(singular > singular.max() * max(equality.shape) * np.finfo(float).eps))
    basis = vt[:rank]  # Independent, orthonormal equality rows.
    target = basis @ point
    null = vt[rank:].T
    offset = null.T @ point
    unconstrained = point - null @ offset
    solver_message = "unconstrained fixed-fit minimum norm"
    if unconstrained.min() >= -tol:
        candidate = clean_simplex(unconstrained, tol)
    else:
        # Work in the equality null space. Full-space SLSQP can falsely stop
        # at degenerate vertices with several redundant active constraints.
        norms = np.linalg.norm(null, axis=1)
        nonzero = norms > 10 * len(point) * np.finfo(float).eps
        inequalities = null[nonzero] / norms[nonzero, None]
        lower = point[nonzero] / norms[nonzero]
        answer = minimize(
            lambda z: .5 * float(np.sum((z + offset) ** 2)), np.zeros(null.shape[1]),
            jac=lambda z: z + offset, method="SLSQP",
            constraints=[dict(type="ineq", fun=lambda z: lower + inequalities @ z,
                              jac=lambda z: inequalities)],
            options=dict(ftol=1e-14, maxiter=1000))
        solver_message = str(answer.message)
        candidate = clean_simplex(point + null @ answer.x, tol)
    # Polish on the support located by SLSQP. This solves the exact fixed-fit
    # minimum-norm problem on that support, rather than adding a ridge term.
    support = candidate > tol
    polished = np.zeros_like(candidate)
    polished[support] = np.linalg.lstsq(basis[:, support], target, rcond=None)[0]
    if (polished.min() >= -tol
            and np.max(np.abs(basis @ polished - target)) <= tol):
        candidate = clean_simplex(polished, tol)
    if (np.max(np.abs(basis @ candidate - target)) > tol
            or np.max(np.abs(design @ candidate - design @ point)) > tol):
        raise ArithmeticError("Minimum-norm QP did not preserve the LS fit")
    positive, zero = candidate > tol, candidate <= tol
    certificate = linprog(
        np.zeros(rank), A_ub=-basis[:, zero].T if zero.any() else None,
        b_ub=candidate[zero] + tol if zero.any() else None,
        A_eq=basis[:, positive].T, b_eq=-candidate[positive],
        bounds=[(None, None)] * rank, method="highs",
        options={"dual_feasibility_tolerance": 1e-10, "primal_feasibility_tolerance": 1e-10})
    if not certificate.success:
        raise ArithmeticError("Minimum-norm QP failed KKT verification: " + solver_message)
    residual = candidate + basis.T @ certificate.x
    if (np.max(np.abs(residual[positive]), initial=0) > 5 * tol
            or np.min(residual[zero], initial=0) < -5 * tol):
        raise ArithmeticError("Minimum-norm KKT residual exceeded tolerance")
    return candidate


def ccc_simplex_least_squares_single(q, matrix, *, full_rank=None):
    """K=20 backend: minimize simplex residual, then norm at the fixed fit.

    Match multi_class_transfer's two-stage objective without enumerating 2**20 faces.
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


def mle_accelerated_em(start, target, calibration, objective):
    """Monotone SQUAREM with an EM safeguard and simplex KKT stopping test."""
    total_target = target.sum()
    row_counts = calibration.sum(axis=1)
    sections = [slice(0, K)] + [slice(K+i*K, K+(i+1)*K) for i in range(K)]

    def step(x):
        p, matrix = x[:K], x[K:].reshape(K, K)
        q = matrix.T @ p
        if np.any(q[target > 0] <= 0):
            raise ArithmeticError("EM encountered zero target probability")
        ratio = np.divide(target, q, out=np.zeros(K), where=q > 0)
        latent = p[:, None] * matrix * ratio
        new_p = latent.sum(axis=1) / total_target
        counts = calibration + latent
        denominators = row_counts + latent.sum(axis=1)
        new_matrix = np.divide(counts, denominators[:, None], out=matrix.copy(),
                               where=denominators[:, None] > 0)
        return np.r_[new_p, new_matrix.ravel()]

    x = np.array(start, dtype=float, copy=True)
    for _ in range(MLE_EM_MAX_ITER):
        value, gradient = objective(x)
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            return None
        error = max(gradient[s] @ x[s] - gradient[s].min() for s in sections)
        if error <= MLE_KKT_TOL:
            return x, value, gradient
        x1 = step(x)
        x2 = step(x1)
        r = x1 - x
        v = x2 - 2*x1 + x
        vnorm = np.linalg.norm(v)
        trial = x2
        if vnorm > 0:
            alpha = min(-1.0, -np.linalg.norm(r) / vnorm)
            for _ in range(12):
                extrapolated = x - 2*alpha*r + alpha*alpha*v
                if all(np.min(extrapolated[s]) >= 0 and np.max(extrapolated[s]) <= 1
                       and abs(extrapolated[s].sum()-1) <= SOLVER_TOL for s in sections):
                    try:
                        proposal = step(extrapolated)
                        if objective(proposal)[0] <= objective(x2)[0] + 1e-15:
                            trial = proposal
                            break
                    except (ArithmeticError, FloatingPointError):
                        pass
                alpha = (alpha - 1.0) / 2.0
        if objective(trial)[0] > value + 1e-13:
            return None
        x = trial
    return None


# ----------------------------------------------------------------------------
# Fast solver: batched primal-dual interior-point Newton
# ----------------------------------------------------------------------------

def _mle_initial_values_batch(calibration):
    """mle_initial_values for D datasets at once: (D,K+2,K) and (D,K+2,K,K)."""
    count = calibration.shape[0]
    rows = calibration.sum(axis=2, keepdims=True)
    initial_matrix = (calibration + 1e-6) / (rows + K * 1e-6)
    p = np.empty((count, K + 2, K))
    matrix = np.empty((count, K + 2, K, K))
    p[:, 0] = 1 / K
    matrix[:, 0] = initial_matrix
    p[:, 1] = (rows[:, :, 0] + 1e-6) / (calibration.sum(axis=(1, 2))[:, None] + K * 1e-6)
    matrix[:, 1] = 1 / K
    p[:, 2:] = .05 / (K - 1)
    p[:, 2 + _IDX, _IDX] = .95
    matrix[:, 2:] = initial_matrix[:, None]
    return p, matrix


def _mle_solve_batch(lhs, rhs):
    """Stacked linear solve; singular systems give NaN instead of aborting the batch."""
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        out = np.full(rhs.shape, np.nan)
        for i in range(lhs.shape[0]):
            try:
                out[i] = np.linalg.solve(lhs[i], rhs[i])
            except np.linalg.LinAlgError:
                pass
        return out


def _mle_tangent_matrix(hessian):
    """Restrict a (P,K,K) matrix to {d: sum(d)=0}; the 1-direction gets a positive scale.

    Returns the restricted matrix (usable for the constrained Newton solve) and a
    per-problem flag that it is positive definite (Cholesky succeeds).
    """
    sym = 0.5 * (hessian + hessian.transpose(0, 2, 1))
    sym = sym - sym.mean(axis=1, keepdims=True)
    sym = sym - sym.mean(axis=2, keepdims=True)
    scale = np.abs(sym[:, _IDX, _IDX]).max(axis=1)
    sym += (scale / K)[:, None, None]
    sym[:, _IDX, _IDX] += 1e-13 * scale[:, None]
    try:
        np.linalg.cholesky(sym)
        return sym, np.ones(sym.shape[0], bool)
    except np.linalg.LinAlgError:
        # Some are indefinite or non-finite: test one by one (LAPACK info == 0 means definite).
        cholesky = cast(Callable[..., Any], get_lapack_funcs("potrf", (sym,)))
        definite = np.fromiter((np.isfinite(block[0, 0]) and cholesky(block, lower=1)[1] == 0
                                for block in sym), bool, sym.shape[0])
        return sym, definite


def _mle_gradient_parts(p, matrix, target, calibration, zp, zm, rows, total_target, ridge):
    """Scores and multiplier estimates of the barrier KKT system.

    ridge (P,) is 0 for the likelihood itself; a positive value subtracts
    ridge/2*||pi||^2 and is used only to trace the minimum-norm path for ties.
    """
    inverse = 1.0 / matrix
    q = np.matmul(p[:, None, :], matrix)[:, 0, :]
    w = target / q                                   # d loglik / d q_j
    s = w / q                                        # -d2 loglik / d q_j^2
    score_p = np.matmul(matrix, w[:, :, None])[:, :, 0]
    cross = p[:, :, None] * w[:, None, :]
    c_over_m = calibration * inverse
    row_multiplier = rows + p * score_p + (matrix * zm).sum(axis=2)
    p_multiplier = total_target + (p * zp).sum(axis=1) - ridge * (p * p).sum(axis=1)
    score_p = score_p - ridge[:, None] * p
    return inverse, q, w, s, score_p, cross, c_over_m, row_multiplier, p_multiplier


def _mle_schur_parts(p, matrix, zero_cell, zp, zm, mu, total_target, ridge, parts):
    """Newton system with M, q and the row multipliers eliminated.

    For blend weight t in [0,1] the K x K matrix in the prevalence directions is
    W(t) = W00 + t*W01 + t^2*W11 and the right-hand side r0 + t*r1. t=1 is the
    exact Newton step (W = minus the Hessian of the profile log-likelihood plus
    barrier terms); t=0 drops the indefinite bilinear pi-M cross terms
    (Gauss-Newton), which makes the model concave.
    """
    inverse, q, w, s, score_p, cross, c_over_m, row_multiplier, p_multiplier = parts
    mu3 = mu[:, None, None]
    h = 1.0 / (c_over_m * inverse + zm * inverse)    # inverse curvature of each M cell
    # Residual form: per-row constants are annihilated below, so subtracting the
    # multiplier estimate avoids cancellation near convergence.
    resid_m = c_over_m + zero_cell * (mu3 * inverse) + cross - row_multiplier[:, :, None]
    resid_p = score_p + mu[:, None] / p - p_multiplier[:, None]
    eta = h.sum(axis=2)
    omega = (w - total_target[:, None])[:, None, :]  # centred cross-term coefficients
    h_omega = h * omega
    mean_omega = h_omega.sum(axis=2)
    g_omega = h_omega - h * (mean_omega / eta)[:, :, None]
    quad_omega = (h_omega * omega).sum(axis=2) - mean_omega * mean_omega / eta
    h_resid = h * resid_m
    g_resid = h_resid - h * (h_resid.sum(axis=2) / eta)[:, :, None]
    lin_omega = (g_resid * omega).sum(axis=2)
    matrix_t = matrix.transpose(0, 2, 1)
    y = (p[:, :, None] * g_omega).transpose(0, 2, 1)
    b_q = np.matmul(p[:, None, :], g_resid)[:, 0, :]
    p2 = p * p
    system = -np.matmul((h * (p2 / eta)[:, :, None]).transpose(0, 2, 1), h)
    system[:, _IDX, _IDX] += np.matmul(p2[:, None, :], h)[:, 0, :]
    system *= s[:, None, :]
    system[:, _IDX, _IDX] += 1.0
    x = _mle_solve_batch(system, np.concatenate([matrix_t, y, b_q[:, :, None]], axis=2))
    s_x = s[:, :, None] * x
    m_s = np.matmul(matrix, s_x)
    y_s = np.matmul(y.transpose(0, 2, 1), s_x[:, :, K:])
    w00 = m_s[:, :, :K]
    w00[:, _IDX, _IDX] += zp / p + ridge[:, None]
    w01 = m_s[:, :, K:2 * K]
    w01 = w01 + w01.transpose(0, 2, 1)
    w11 = y_s[:, :, :K]
    w11[:, _IDX, _IDX] -= quad_omega
    r0 = resid_p - m_s[:, :, 2 * K]
    r1 = lin_omega - y_s[:, :, K]
    return h, resid_m, resid_p, eta, omega, x, w00, w01, w11, r0, r1


def _mle_barrier_value(p, matrix, target, weights, mu, ridge):
    count = p.shape[0]
    q = np.matmul(p[:, None, :], matrix)[:, 0, :]
    return ((weights * np.log(matrix)).reshape(count, -1).sum(axis=1)
            + (target * np.log(q)).sum(axis=1) + mu * np.log(p).sum(axis=1)
            - 0.5 * ridge * (p * p).sum(axis=1))


def _mle_newton_batch(target, calibration, p, matrix, ridge=None, barrier_start=None):
    """Maximize sum(C log M) + sum(V log M'pi) over pi and the rows of M for P problems.

    target (P,K), calibration (P,K,K); p (P,K), matrix (P,K,K) are strictly
    positive feasible starts. Primal-dual interior point method: the bounds
    pi_i >= 0 and M_ij >= 0 on cells with C_ij = 0 get a log barrier of weight
    mu (cells with C_ij > 0 are kept interior by the likelihood itself). Each
    iteration solves the Newton system of the perturbed KKT conditions exactly,
    by eliminating M (diagonal plus row constraints), q and the row multipliers
    down to a K x K system in the prevalence directions. If that system is not
    positive definite on the simplex tangent space, the indefinite bilinear
    cross terms are scaled down (t < 1) until it is; t = 0 is always concave.
    Steps keep the equality constraints, use a fraction-to-boundary rule and an
    Armijo line search on the barrier function, so the barrier objective is
    monotone. mu decreases superlinearly from MLE_BARRIER_START to
    MLE_BARRIER_FINAL. Returns p, matrix and a per-problem convergence flag.
    """
    count = target.shape[0]
    out_p = np.array(p, dtype=float)
    out_m = np.array(matrix, dtype=float)
    converged = np.zeros(count, bool)
    ids = np.arange(count)
    zero_cell = (calibration == 0).astype(float)
    rows = calibration.sum(axis=2)
    total_target = target.sum(axis=1)
    p = np.maximum(out_p, 1e-8)
    p /= p.sum(axis=1, keepdims=True)
    matrix = np.maximum(out_m, 1e-8)
    matrix /= matrix.sum(axis=2, keepdims=True)
    mu = np.full(count, float(MLE_BARRIER_START if barrier_start is None else barrier_start))
    ridge = np.zeros(count) if ridge is None else np.array(ridge, dtype=float)
    zp = mu[:, None] / p
    zm = zero_cell * (mu[:, None, None] / matrix)
    stalled = np.zeros(count, int)
    fraction = 0.995
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(MLE_NEWTON_MAX_ITER):
            size = p.shape[0]
            parts = _mle_gradient_parts(p, matrix, target, calibration, zp, zm, rows, total_target, ridge)
            _, q, w, s, score_p, cross, c_over_m, row_multiplier, p_multiplier = parts
            # Scaled residuals of the perturbed KKT conditions (count units).
            error = np.maximum.reduce([
                np.abs((score_p + zp - p_multiplier[:, None]) * p).max(axis=1),
                np.abs((c_over_m + cross + zm - row_multiplier[:, :, None]) * matrix).reshape(size, -1).max(axis=1),
                np.abs(p * zp - mu[:, None]).max(axis=1),
                (zero_cell * np.abs(matrix * zm - mu[:, None, None])).reshape(size, -1).max(axis=1)])
            finished = (mu <= MLE_BARRIER_FINAL * (1 + 1e-12)) & (error <= np.maximum(10 * mu, MLE_NEWTON_TOL))
            stop = finished | ~np.isfinite(error) | (stalled >= 3)
            if stop.any():
                out_p[ids[stop]] = p[stop]
                out_m[ids[stop]] = matrix[stop]
                converged[ids[stop]] = finished[stop]
                keep = ~stop
                if not keep.any():
                    ids = ids[:0]
                    break
                (ids, zero_cell, rows, total_target, target, calibration, p, matrix, mu, zp, zm,
                 stalled, error, ridge) = [a[keep] for a in (
                     ids, zero_cell, rows, total_target, target, calibration, p, matrix, mu, zp, zm,
                     stalled, error, ridge)]
                parts = tuple(a[keep] for a in parts)
                _, q, w, s, score_p, cross, c_over_m, row_multiplier, p_multiplier = parts
                size = p.shape[0]
            shrink = error <= 10 * mu
            if shrink.any():
                mu = np.where(shrink, np.maximum(MLE_BARRIER_FINAL, np.minimum(0.2 * mu, mu ** 1.5)), mu)
            (h, resid_m, resid_p, eta, omega, x, w00, w01, w11, r0, r1) = _mle_schur_parts(
                p, matrix, zero_cell, zp, zm, mu, total_target, ridge, parts)
            # Largest blend weight t for which the model is concave on the tangent space.
            blend = np.ones(size)
            tangent, definite = _mle_tangent_matrix(w00 + w01 + w11)
            if not definite.all():
                need = ~definite
                for value in (0.5, 0.2, 0.05, 0.0):
                    index = np.nonzero(need)[0]
                    if index.size == 0:
                        break
                    trial, good = _mle_tangent_matrix(w00[index] + value * w01[index] + value * value * w11[index])
                    if value == 0.0:
                        good[:] = True
                    tangent[index[good]] = trial[good]
                    blend[index[good]] = value
                    need[index[good]] = False
            rhs = r0 + blend[:, None] * r1
            rhs -= rhs.mean(axis=1, keepdims=True)
            dp = _mle_solve_batch(tangent, rhs[:, :, None])[:, :, 0]
            dp -= dp.mean(axis=1, keepdims=True)
            dq = x[:, :, 2 * K] + np.matmul(x[:, :, :K] + blend[:, None, None] * x[:, :, K:2 * K], dp[:, :, None])[:, :, 0]
            u = resid_m + (blend[:, None, None] * omega) * dp[:, :, None] - p[:, :, None] * (s * dq)[:, None, :]
            h_u = h * u
            dm = h_u - h * (h_u.sum(axis=2) / eta)[:, :, None]
            slope = (resid_p * dp).sum(axis=1) + (resid_m * dm).reshape(size, -1).sum(axis=1)
            inverse = parts[0]
            mu3 = mu[:, None, None]
            dzp = mu[:, None] / p - zp - (zp / p) * dp
            dzm = zero_cell * (mu3 * inverse) - zm - (zm * inverse) * dm
            step = np.minimum(1.0, np.minimum(
                np.where(dp < 0, -fraction * p / dp, np.inf).min(axis=1),
                np.where(dm < 0, -fraction * matrix / dm, np.inf).reshape(size, -1).min(axis=1)))
            dual_step = np.minimum(1.0, np.minimum(
                np.where(dzp < 0, -fraction * zp / dzp, np.inf).min(axis=1),
                np.where(dzm < 0, -fraction * zm / dzm, np.inf).reshape(size, -1).min(axis=1)))
            # Monotone (Armijo) line search on the barrier function.
            weights = calibration + mu3 * zero_cell
            base = _mle_barrier_value(p, matrix, target, weights, mu, ridge)
            slack = 1e-13 * np.abs(base)
            new_p = p + step[:, None] * dp
            new_m = matrix + step[:, None, None] * dm
            accepted = _mle_barrier_value(new_p, new_m, target, weights, mu, ridge) >= base + 1e-4 * step * slope - slack
            for _ in range(40):
                index = np.nonzero(~accepted)[0]
                if index.size == 0:
                    break
                step[index] *= 0.5
                trial_p = p[index] + step[index, None] * dp[index]
                trial_m = matrix[index] + step[index, None, None] * dm[index]
                good = (_mle_barrier_value(trial_p, trial_m, target[index], weights[index], mu[index], ridge[index])
                        >= base[index] + 1e-4 * step[index] * slope[index] - slack[index])
                new_p[index] = trial_p
                new_m[index] = trial_m
                accepted[index] = good
            failed = ~accepted
            if failed.any():
                step[failed] = 0.0
                new_p[failed] = p[failed]
                new_m[failed] = matrix[failed]
            stalled = np.where(failed, stalled + 1, 0)
            p, matrix = new_p, new_m
            dual_step = np.where(failed, 0.0, dual_step)
            zp = np.where(failed[:, None], zp, zp + dual_step[:, None] * dzp)
            zm = np.where(failed[:, None, None], zm, zm + dual_step[:, None, None] * dzm)
    if ids.size:
        out_p[ids] = p
        out_m[ids] = matrix
    return out_p, out_m, converged


def _mle_loss_and_gap_batch(p, matrix, target, calibration):
    """Per-observation loss and the original simplex KKT error, unpenalized, 0*log(0)=0."""
    count = p.shape[0]
    rows = calibration.sum(axis=2)
    total = target.sum(axis=1) + rows.sum(axis=1)
    q = np.matmul(p[:, None, :], matrix)[:, 0, :]
    positive_c, positive_v = calibration > 0, target > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = ~(np.any(positive_c & (matrix <= 0), axis=(1, 2)) | np.any(positive_v & (q <= 0), axis=1))
        loglik = (np.where(positive_c, calibration * np.log(matrix), 0.0).reshape(count, -1).sum(axis=1)
                  + np.where(positive_v, target * np.log(q), 0.0).sum(axis=1))
        w = np.where(positive_v, target / q, 0.0)
        score_m = np.where(positive_c, calibration / matrix, 0.0) + p[:, :, None] * w[:, None, :]
    score_p = np.matmul(matrix, w[:, :, None])[:, :, 0]
    gap = np.maximum(score_p.max(axis=1) - (p * score_p).sum(axis=1),
                     (score_m.max(axis=2) - (matrix * score_m).sum(axis=2)).max(axis=1)) / total
    loss = -loglik / total
    bad = ~valid | ~np.isfinite(loss) | ~np.isfinite(gap)
    return np.where(bad, np.inf, loss), np.where(bad, np.inf, gap)


def _mle_profile_curvature(p, matrix, target, calibration):
    """Smallest eigenvalue, per observation, of minus the profile Hessian on the tangent space.

    Evaluated at an interior solution with centred duals (z = mu/x at the final
    barrier weight), so coordinates at a bound are stiff and only genuinely
    free prevalence directions can be flat.
    """
    zero_cell = (calibration == 0).astype(float)
    rows = calibration.sum(axis=2)
    total_target = target.sum(axis=1)
    mu = np.full(p.shape[0], float(MLE_BARRIER_FINAL))
    ridge = np.zeros(p.shape[0])
    zp = mu[:, None] / p
    zm = zero_cell * (mu[:, None, None] / matrix)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        parts = _mle_gradient_parts(p, matrix, target, calibration, zp, zm, rows, total_target, ridge)
        pieces = _mle_schur_parts(p, matrix, zero_cell, zp, zm, mu, total_target, ridge, parts)
        hessian = pieces[6] + pieces[7] + pieces[8]
        hessian = 0.5 * (hessian + hessian.transpose(0, 2, 1))
        hessian = hessian - hessian.mean(axis=1, keepdims=True)
        hessian = hessian - hessian.mean(axis=2, keepdims=True)
    out = np.full(p.shape[0], -np.inf)
    for i in range(p.shape[0]):
        if np.isfinite(hessian[i]).all():
            # One exact zero eigenvalue belongs to the removed 1-direction.
            out[i] = np.linalg.eigvalsh(hessian[i])[1]
    return out / (total_target + rows.sum(axis=1))


def _mle_clean_batch(p, matrix, calibration):
    """Coordinates held at a bound end at mu/z; set them to exactly 0 and renormalize."""
    clean_p = np.where(p < MLE_ACTIVE_TOL, 0.0, p)
    clean_p /= clean_p.sum(axis=1, keepdims=True)
    clean_m = np.where((calibration == 0) & (matrix < MLE_ACTIVE_TOL), 0.0, matrix)
    clean_m /= clean_m.sum(axis=2, keepdims=True)
    return clean_p, clean_m


def _mle_minimum_norm_level(target, calibration, start_p, start_m, best_loss, objective):
    """Minimum ||pi||^2 over {loss <= best_loss + MLE_LIKELIHOOD_TOL}, varying pi and M.

    A KKT point of that problem maximizes loglik - ridge/2*||pi||^2 for the ridge
    (inverse multiplier) at which the likelihood constraint is active, so the
    Newton solver traces the ridge path from the best fit and the largest ridge
    that still satisfies the constraint is located by nested log-grids. The
    ridge is a device for the constrained problem only; the returned point is
    checked against the unpenalized likelihood level. Returns (x, loss) or None.
    """
    total = float(target.sum() + calibration.sum())
    points = 17
    low, high = 1e-9 * total, 1.0 * total
    chosen = None
    for _ in range(3):
        ridge = np.exp(np.linspace(np.log(low), np.log(high), points))
        p, matrix, converged = _mle_newton_batch(
            np.repeat(target[None], points, axis=0), np.repeat(calibration[None], points, axis=0),
            np.repeat(start_p[None], points, axis=0), np.repeat(start_m[None], points, axis=0),
            ridge=ridge, barrier_start=1e-3)
        clean_p, clean_m = _mle_clean_batch(p, matrix, np.repeat(calibration[None], points, axis=0))
        feasible = np.zeros(points, bool)
        values = np.full(points, np.inf)
        for i in range(points):
            if converged[i]:
                values[i] = objective(np.r_[clean_p[i], clean_m[i].ravel()])[0]
                feasible[i] = values[i] <= best_loss + MLE_LIKELIHOOD_TOL
        if values.min() < best_loss - MLE_LIKELIHOOD_TOL:
            return None  # A better likelihood exists: not a tie; let the caller re-solve.
        if not feasible[0]:
            break
        last = int(np.argmin(feasible)) - 1 if not feasible.all() else points - 1
        chosen = (np.r_[clean_p[last], clean_m[last].ravel()], float(values[last]))
        start_p, start_m = p[last], matrix[last]
        if last == points - 1:
            break
        low, high = ridge[last], ridge[last + 1]
    return chosen


def _mle_newton_candidates(targets, calibrations):
    """Run the K+2 starts for D non-saturated datasets; return verified candidates.

    Output per dataset: (points (S,K+K*K) cleaned, losses (S,), interior p (S,K),
    interior M (S,K,K)); S may be 0 if no start converged to a KKT point.
    """
    count = targets.shape[0]
    starts = K + 2
    p, matrix = _mle_initial_values_batch(calibrations)
    target = np.repeat(targets, starts, axis=0)
    calibration = np.repeat(calibrations, starts, axis=0)
    p, matrix, converged = _mle_newton_batch(target, calibration, p.reshape(-1, K), matrix.reshape(-1, K, K))
    clean_p, clean_m = _mle_clean_batch(p, matrix, calibration)
    loss, gap = _mle_loss_and_gap_batch(clean_p, clean_m, target, calibration)
    raw_loss, raw_gap = _mle_loss_and_gap_batch(p, matrix, target, calibration)
    use_raw = ~(gap <= MLE_KKT_TOL) & (raw_gap <= MLE_KKT_TOL)
    clean_p[use_raw] = p[use_raw]
    clean_m[use_raw] = matrix[use_raw]
    loss = np.where(use_raw, raw_loss, loss)
    gap = np.where(use_raw, raw_gap, gap)
    valid = converged & (gap <= MLE_KKT_TOL) & np.isfinite(loss)
    out = []
    for d in range(count):
        block = slice(d * starts, (d + 1) * starts)
        good = valid[block]
        points = np.concatenate([clean_p[block][good], clean_m[block][good].reshape(-1, K * K)], axis=1)
        out.append((points, loss[block][good], p[block][good], matrix[block][good]))
    return out


# ----------------------------------------------------------------------------
# Shared objective / refinement / selection (original definitions)
# ----------------------------------------------------------------------------

def _mle_validate(target, calibration):
    target, calibration = np.asarray(target, float), np.asarray(calibration, float)
    if (target.shape != (K,) or calibration.shape != (K, K)
            or not np.isfinite(target).all() or not np.isfinite(calibration).all()
            or np.any(target < 0) or np.any(calibration < 0)
            or target.sum() <= 0 or calibration.sum() <= 0):
        raise ValueError("MLE requires finite nonnegative counts and positive N, m.")
    return target, calibration


def _mle_tools(target, calibration):
    """Per-observation objective, feasibility check and checked SLSQP refinement."""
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
    sections = [slice(0, K)] + [slice(K + i*K, K + (i+1)*K) for i in range(K)]

    def kkt_error(x, gradient):
        # A feasible descent direction on any simplex must be negligible.
        return max(gradient[s] @ x[s] - gradient[s].min() for s in sections)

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
        x, _, gradient = candidate
        if kkt_error(x, gradient) > MLE_KKT_TOL:
            refined = minimize(objective, x, jac=True, method="SLSQP", bounds=bounds,
                               constraints=constraints,
                               options=dict(ftol=1e-15, maxiter=4000))
            candidate = checked(refined)
            if candidate is None:
                return None
            x, _, gradient = candidate
            if kkt_error(x, gradient) > MLE_KKT_TOL:
                return None
        return candidate

    return objective, checked, optimize, constraints, bounds, kkt_error


def _mle_select(candidates, tools):
    """Best likelihood; minimum ||pi||^2 over the likelihood-level set if tied fits disagree on pi."""
    objective, checked, optimize, constraints, bounds, _ = tools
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


def _mle_reference_nonsaturated(target, calibration):
    """Original route: K+2 SQUAREM starts, checked SLSQP refinement, then selection."""
    tools = _mle_tools(target, calibration)
    objective, _, optimize = tools[:3]
    candidates = []
    for start in mle_initial_values(calibration):
        try:
            candidate = mle_accelerated_em(start, target, calibration, objective)
        except (ArithmeticError, FloatingPointError, ValueError):
            candidate = None
        if candidate is None:
            candidate = optimize(start)
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        raise ArithmeticError("MLE: no converged feasible multistart fit.")
    # Polish the best and every distinct near-best candidate, including candidates
    # with different matrices but similar prevalence. Failed polish is a failure,
    # not evidence that an unchecked EM candidate is an optimum.
    best_em_loss = min(item[1] for item in candidates)
    near = [item for item in candidates if item[1] <= best_em_loss + MLE_EM_NEAR_TOL]
    polished = []
    for candidate in sorted(near, key=lambda item: item[1]):
        if any(np.max(np.abs(candidate[0] - previous[0])) < 1e-9 for previous in polished):
            continue
        refined = optimize(candidate[0], ftol=1e-15, maxiter=4000)
        if refined is None or refined[1] > candidate[1] + 1e-12:
            raise ArithmeticError("MLE: SLSQP refinement of a near-best fit failed or worsened its likelihood.")
        polished.append(refined)
    return _mle_select(polished, tools)


def mle_estimate_reference(target, calibration):
    """Original joint MLE implementation (slow); see mle_estimate for the definition."""
    target, calibration = _mle_validate(target, calibration)
    saturated = mle_saturated_fit(target, calibration)
    if saturated is not None:
        return saturated
    return _mle_reference_nonsaturated(target, calibration)


def _mle_newton_select(target, calibration, found):
    """Apply the original selection rule to the Newton candidates of one dataset."""
    points, losses, interior_p, interior_m = found
    if losses.size == 0:
        raise LookupError("no Newton start converged to a KKT point")
    tools = _mle_tools(target, calibration)
    objective, kkt_error = tools[0], tools[5]
    order = np.argsort(losses, kind="stable")
    candidates = []
    first = None
    for i in order:
        if losses[i] - losses[order[0]] > 2 * MLE_LIKELIHOOD_TOL:
            break
        if any(np.max(np.abs(points[i] - previous[0])) < 1e-9 for previous in candidates):
            continue  # Same optimum reached from another start.
        value, gradient = objective(points[i])
        # Certify each candidate with the original objective and KKT test.
        if np.isfinite(value) and kkt_error(points[i], gradient) <= MLE_KKT_TOL:
            candidates.append((points[i], value, gradient))
            first = i if first is None else first
    if not candidates:
        raise LookupError("Newton candidates failed the original KKT test")
    if first is None:
        raise LookupError("Newton candidate index is unavailable")
    tie = np.max(np.ptp([item[0][:K] for item in candidates], axis=0)) > MLE_PREVALENCE_TOL
    if not tie:
        # All tied starts agree on pi. Make sure this is a locally unique maximizer of
        # the profile likelihood and not the centre of a flat set of maximizers.
        curvature = _mle_profile_curvature(interior_p[first:first + 1], interior_m[first:first + 1],
                                           target[None], calibration[None])[0]
        if curvature > MLE_FLAT_TOL:
            return candidates[0][0][:K], candidates[0][0][K:].reshape(K, K)
    # Tied fits disagree on pi (or the maximizer set is flat): minimum ||pi||^2 over
    # the likelihood-level set, as in the original second stage.
    level = _mle_minimum_norm_level(target, calibration, interior_p[first], interior_m[first],
                                    candidates[0][1], objective)
    if level is not None:
        x = level[0]
        return clean_simplex_roundoff(x[:K]), np.stack([clean_simplex_roundoff(row) for row in x[K:].reshape(K, K)])
    if not tie:
        raise LookupError("flat profile likelihood and no minimum-norm path solution")
    return _mle_select(candidates, tools)  # Original SLSQP level-set route.


def mle_estimate_many(targets, calibrations, solver=None):
    """Joint MLE for a sequence of datasets; returns (pi, M) or the raised Exception per dataset."""
    solver = MLE_SOLVER if solver is None else solver
    if solver not in ("newton", "reference"):
        raise ValueError("solver must be 'newton' or 'reference'")
    if len(targets) != len(calibrations):
        raise ValueError("targets and calibrations must have the same length")
    results: List[Union[Tuple[np.ndarray, np.ndarray], Exception, None]] = [None] * len(targets)
    pending = []
    for index, (target, calibration) in enumerate(zip(targets, calibrations)):
        try:
            target, calibration = _mle_validate(target, calibration)
            saturated = mle_saturated_fit(target, calibration)
            if saturated is not None:
                results[index] = saturated
            elif solver == "reference":
                results[index] = _mle_reference_nonsaturated(target, calibration)
            else:
                pending.append((index, target, calibration))
        except Exception as exc:
            results[index] = exc
    for begin in range(0, len(pending), MLE_BATCH_FITS):
        chunk = pending[begin:begin + MLE_BATCH_FITS]
        found: List[Union[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Exception]]
        try:
            found = _mle_newton_candidates(np.stack([item[1] for item in chunk]),
                                           np.stack([item[2] for item in chunk]))
        except Exception as exc:  # Defensive: never lose a batch to one numerical accident.
            found = [exc] * len(chunk)
        for (index, target, calibration), item in zip(chunk, found):
            try:
                if isinstance(item, Exception):
                    raise LookupError(f"{type(item).__name__}: {item}")
                results[index] = _mle_newton_select(target, calibration, item)
            except LookupError as reason:
                # Rare: fall back to the original solver rather than change the estimator.
                warnings.warn(f"MLE Newton solver fell back to the reference solver: {reason}",
                              RuntimeWarning, stacklevel=2)
                try:
                    results[index] = _mle_reference_nonsaturated(target, calibration)
                except Exception as exc:
                    results[index] = exc
            except Exception as exc:
                results[index] = exc
    if any(result is None for result in results):
        raise RuntimeError("MLE batch did not return a result for every dataset")
    return cast(List[Union[Tuple[np.ndarray, np.ndarray], Exception]], results)


def mle_estimate(target, calibration, solver=None):
    """Joint label-shift MLE, then minimum ||pi||^2 at the best likelihood.

    rho profiles out as n/m. The saturated branch is globally certified.
    Otherwise K+2 deterministic starts are each driven to a KKT point of the
    unpenalized likelihood and the best is kept; finite multistart is NOT a
    proof of global optimality. If fits tied within MLE_LIKELIHOOD_TOL per
    observation disagree on pi, the second stage constrains the likelihood,
    varies BOTH pi and M, and never adds a ridge term to the likelihood.
    Returns (pi, M); numerical failures raise and are recorded by the caller.
    """
    result = mle_estimate_many([target], [calibration], solver=solver)[0]
    if isinstance(result, Exception):
        raise result
    return result


def mle_bootstrap_from_draws(target_draws, calibration_draws, solver=None):
    """Attempt all paired draws; use all successes if the minimum is met."""
    if (np.shape(target_draws) != (BOOTSTRAP_DRAWS, K)
            or np.shape(calibration_draws) != (BOOTSTRAP_DRAWS, K, K)):
        raise ValueError(f"Bootstrap requires all {BOOTSTRAP_DRAWS} paired draws.")
    if not 1 <= BOOTSTRAP_MIN_USABLE <= BOOTSTRAP_DRAWS:
        raise ValueError("Invalid minimum usable bootstrap count.")
    estimates = []
    first_error = None
    fits = mle_estimate_many(target_draws, calibration_draws, solver=solver)
    for index, fit in enumerate(fits):
        try:
            if isinstance(fit, Exception):
                raise fit
            point = fit[0]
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
    return np.quantile(np.asarray(estimates), MLE_INTERVAL_PROBS, axis=0)


def estimate_mle(target, calibration, target_draws, calibration_draws,
                 *, bootstrap_error=None, solver=None):
    """Keep the original point estimate if a bootstrap fit fails."""
    try:
        point, _ = mle_estimate(target, calibration, solver=solver)
    except Exception as exc:
        return unavailable_result(f"Point MLE: {type(exc).__name__}: {exc}")
    if bootstrap_error is not None:
        return unavailable_result(bootstrap_error, estimate=point)
    try:
        low, high = mle_bootstrap_from_draws(target_draws, calibration_draws, solver=solver)
    except Exception as exc:
        return unavailable_result(f"{type(exc).__name__}: {exc}", estimate=point)
    return numerical_result(point, low, high)


def ccc_bootstrap_from_draws(target_draws, calibration_draws, n_target, pseudocount=None):
    """Attempt all paired draws and use every successful fit if the minimum is met."""
    if (np.shape(target_draws) != (BOOTSTRAP_DRAWS, K)
            or np.shape(calibration_draws) != (BOOTSTRAP_DRAWS, K, K)):
        raise ValueError(f"Bootstrap requires all {BOOTSTRAP_DRAWS} paired draws.")
    estimates = np.empty((BOOTSTRAP_DRAWS, K))
    usable = np.zeros(BOOTSTRAP_DRAWS, dtype=bool)
    first_failure = None
    for index, (target_draw, calibration_draw) in enumerate(
            zip(target_draws, calibration_draws)):
        try:
            matrix = ccc_calibration_matrix(calibration_draw, pseudocount)
            estimates[index] = ccc_constrained_correction(target_draw / n_target, matrix)
            if not np.isfinite(estimates[index]).all():
                raise ArithmeticError("Solver returned a nonfinite point estimate.")
            usable[index] = True
        except Exception as exc:
            if first_failure is None:
                first_failure = (f"Bootstrap draw {index + 1}/{BOOTSTRAP_DRAWS}: "
                                 f"{type(exc).__name__}: {exc}")
    usable_count = int(usable.sum())
    if usable_count < BOOTSTRAP_MIN_USABLE:
        raise RuntimeError(
            f"bootstrap_insufficient_usable: {usable_count}/{BOOTSTRAP_DRAWS} "
            f"usable draws; required at least {BOOTSTRAP_MIN_USABLE}; "
            f"first failure: {first_failure}")
    return np.quantile(estimates[usable], INTERVAL_PROBS, axis=0)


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
    """Require finite ordered bounds in [0,1]; failed intervals are stored as NA.

    Point estimates are retained separately if their intervals are unavailable.
    """
    estimate, low, high = (np.array(values, dtype=float, copy=True) for values in
                           (estimate, ci_low, ci_high))
    if any(values.shape != (K,) for values in (estimate, low, high)):
        raise ValueError("Method results must contain K components.")
    reasons = np.broadcast_to(np.asarray(failure_reason, dtype=object), (K,)).copy()
    available = (np.isfinite(low) & np.isfinite(high) & (low <= high)
                 & (low >= 0.0) & (high <= 1.0))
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
            elif low[i] < 0.0 or high[i] > 1.0:
                problems.append("interval outside [0,1]")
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
    """Raw PPI estimate and plug-in covariance; ppi_result projects the estimate."""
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
    """Compute raw PPI Wald bounds; out-of-domain intervals are marked unavailable."""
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
    # Generate once and share both arrays across CCC, S-CCC, MLE, and PPI.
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
        "PPI": method_result(lambda: ppi_result(
            target, calibration, target_bootstrap, calibration_bootstrap, **bootstrap_options)),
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
    """Reject the whole method if any p component fails R-hat or bulk ESS."""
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
                parallel_chains=STAN_CHAINS,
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
    streams = np.random.SeedSequence([SEED, K, n_target, m_calibration, rep]).spawn(
        len(SEED_NAMES)
    )
    seeds = {
        name: int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
        for name, stream in zip(SEED_NAMES, streams)
    }
    target, calibration = generate_counts(
        n_target, m_calibration, prevalence, RHO, matrix,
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


def run_simulation(*, reps=None, rep_start=None, workers=None, output=None):
    """Run each setting with optional overrides; save only result CSVs."""
    reps = N_REPS if reps is None else reps
    rep_start = REP_START if rep_start is None else rep_start
    workers = WORKERS if workers is None else workers
    if reps < 1 or workers < 1 or rep_start < 0:
        raise ValueError("reps and workers must be positive; rep_start must be nonnegative.")
    if output is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output = OUTPUT_BASE / run_id
    else:
        output = Path(output).expanduser().resolve()
    # Allow an existing job directory, but never overwrite a result CSV.
    for filename in RESULT_FILES.values():
        if (output / filename).exists():
            raise FileExistsError(f"Result already exists: {output / filename}")
    M_SCENARIOS["Ml"] = load_matrix()
    validate_settings()
    configure_cmdstan()
    # Print our concise warning once per fit; failures are recorded in each CSV.
    get_cmdstan_logger().setLevel(logging.ERROR)
    total = len(SCENARIOS) * len(SAMPLE_SIZE_SETTINGS) * reps
    tasks = iter(
        (scenario, n_target, m_calibration, rep)
        for scenario in SCENARIOS
        for n_target, m_calibration in SAMPLE_SIZE_SETTINGS
        for rep in range(rep_start, rep_start + reps)
    )
    started = time.monotonic()
    completed = 0
    with tempfile.TemporaryDirectory(prefix="k20_transfer_stan_") as work_dir:
        stan_file = Path(work_dir) / "k20_transfer.stan"
        stan_file.write_text(STAN_CODE, encoding="utf-8")
        print("Preparing Stan model...", flush=True)
        model = CmdStanModel(stan_file=str(stan_file))
        output.mkdir(parents=True, exist_ok=True)
        print(f"Running {total} datasets; results: {output}", flush=True)
        with ExitStack() as stack:
            handles = {
                scenario: stack.enter_context((output / RESULT_FILES[scenario]).open(
                    "x", newline="", encoding="utf-8"))
                for scenario in SCENARIOS
            }
            writers = {scenario: csv.writer(handle) for scenario, handle in handles.items()}
            for writer in writers.values():
                writer.writerow(RESULT_COLUMNS)
            pool = stack.enter_context(ThreadPoolExecutor(
                max_workers=workers,
                initializer=initialize_stan_worker,
                initargs=(model.exe_file,),
            ))
            pending = set()

            def submit_next():
                task = next(tasks, None)
                if task is not None:
                    pending.add(pool.submit(run_replicate, task, work_dir))

            for _ in range(min(2 * workers, total)):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Standalone K=20 label-shift simulation (PI differs from RHO).")
    parser.add_argument("--reps", type=int, default=N_REPS,
                        help="Replications per sample-size setting (default: %(default)s).")
    parser.add_argument("--rep-start", type=int, default=REP_START,
                        help="First replication index (default: %(default)s).")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="Concurrent replications (default: %(default)s).")
    parser.add_argument("--output", type=Path,
                        help="Output directory; defaults to a timestamped results folder.")
    args = parser.parse_args(argv)
    if args.reps < 1 or args.workers < 1 or args.rep_start < 0:
        parser.error("--reps and --workers must be positive; --rep-start must be nonnegative.")
    return run_simulation(reps=args.reps, rep_start=args.rep_start,
                          workers=args.workers, output=args.output)


if __name__ == "__main__":
    main()
