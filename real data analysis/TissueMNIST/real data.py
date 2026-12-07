"""K=8 matched evaluation of AutoKeras predictions against full-test class proportions."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import logging
import secrets
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import Optional, Union, cast
import numpy as np
import pandas as pd
import arviz as az
from cmdstanpy import CmdStanModel, set_cmdstan_path
from cmdstanpy.utils import get_logger
from scipy.special import betaincinv
from xarray import Dataset

K, N, M = 8, 5000, 200
METHODS = ("CC", "Labels", "PPI", "CCC", "Shrinkage-CCC", "BMP", "MLE", "Bayes", "Shrinkage-Bayes")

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
STAN_METHODS = ("Bayes", "Shrinkage-Bayes")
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

    Enumerate the nonempty simplex faces for the requested K. The second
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


def load_aligned(labels_path, predictions_path):
    # Access only test_labels in the archive; no image array is loaded.
    with np.load(labels_path, allow_pickle=False) as data:
        y_true = data["test_labels"].ravel()
    scores = pd.read_csv(predictions_path, header=None, index_col=0).sort_index()
    if scores.shape != (len(y_true), K) or not np.array_equal(scores.index.to_numpy(), np.arange(len(y_true))):
        raise ValueError("Prediction rows and test labels do not align")
    values = scores.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Prediction scores contain missing or nonfinite values")
    return pd.DataFrame({"sample_id": scores.index.to_numpy(), "y_true": y_true, "y_pred": values.argmax(axis=1)})


def validate(aligned):
    cols = ["sample_id", "y_true", "y_pred"]
    if len(aligned) != 47280 or aligned[cols].isna().any().any() or aligned.sample_id.nunique() != 47280:
        raise ValueError("Input must have 47,280 unique IDs and no missing values")
    for col in ("y_true", "y_pred"):
        if not aligned[col].isin(range(K)).all():
            raise ValueError(f"{col} contains a value outside 0–7")


def replicate_seed(root_seed, rep):
    # Equivalent to SeedSequence(root_seed).spawn(...)[rep], without generating earlier children.
    child = np.random.SeedSequence(root_seed, spawn_key=(rep,))
    return sum(int(word) << (32 * i) for i, word in enumerate(child.generate_state(4)))


_WORKER_ALIGNED: Optional[pd.DataFrame] = None
_WORKER_REFERENCE: Optional[np.ndarray] = None
_WORKER_MODEL = None
_WORKER_SETUP_ERROR = None
_WORKER_TEMP = None


def initialize_worker(aligned: pd.DataFrame, executable, setup_error, temp):
    global _WORKER_ALIGNED, _WORKER_MODEL, _WORKER_SETUP_ERROR, _WORKER_TEMP
    global _WORKER_REFERENCE
    _WORKER_ALIGNED = aligned
    _WORKER_REFERENCE = np.bincount(aligned.y_true.to_numpy(dtype=int), minlength=K) / len(aligned)
    _WORKER_SETUP_ERROR = setup_error
    _WORKER_TEMP = temp
    _WORKER_MODEL = CmdStanModel(exe_file=executable) if executable else None


def run_one_replicate(task):
    rep, root_seed = task
    seed = replicate_seed(root_seed, rep)
    aligned = _WORKER_ALIGNED
    ref = _WORKER_REFERENCE
    if aligned is None or ref is None:
        raise RuntimeError("Worker input data were not initialized.")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(aligned), size=N + M, replace=False)
    target, calibration = aligned.iloc[chosen[:N]], aligned.iloc[chosen[N:]]
    if not set(target.sample_id).isdisjoint(calibration.sample_id):
        raise AssertionError("Target and calibration IDs overlap")
    V = np.bincount(target.y_pred.to_numpy(dtype=int), minlength=K)
    C = np.zeros((K, K), dtype=int)
    np.add.at(C, (calibration.y_true.to_numpy(dtype=int), calibration.y_pred.to_numpy(dtype=int)), 1)
    if V.sum() != N or C.sum() != M:
        raise AssertionError("Incorrect target or calibration total")
    streams = np.random.SeedSequence([seed, N, M, 0]).spawn(len(SEED_NAMES))
    seeds = {name: int(stream.generate_state(1, dtype=np.uint32)[0]) or 1
             for name, stream in zip(SEED_NAMES, streams)}
    estimates = estimate_nonstan_methods(V, C, np.random.default_rng(seeds["bootstrap"]),
                                         np.random.default_rng(seeds["BMP"]))
    for method in STAN_METHODS:
        if _WORKER_MODEL is None:
            estimates[method] = unavailable_result(_WORKER_SETUP_ERROR)
        else:
            estimates[method], warning = fit_stan_method(_WORKER_MODEL, method, V, C, seeds[method], _WORKER_TEMP)
            if warning:
                print(f"rep={rep} Stan warning {method}: {warning}", flush=True)
    np.testing.assert_allclose(estimates["CC"]["estimate"], V / N, rtol=0, atol=0)
    np.testing.assert_allclose(estimates["Labels"]["estimate"], C.sum(axis=1) / M, rtol=0, atol=0)
    class_rows, method_rows = [], []
    for method in METHODS:
        result = estimates[method]
        point = np.asarray(result["estimate"], dtype=float)
        point_ok = np.isfinite(point)
        interval_ok = np.asarray(result["interval_available"], dtype=bool)
        low = np.asarray(result["ci_low"], dtype=float)
        high = np.asarray(result["ci_high"], dtype=float)
        hits = (low <= ref) & (ref <= high) & interval_ok
        for k in range(K):
            ok = bool(interval_ok[k])
            class_rows.append(dict(
                rep=rep, root_seed=root_seed, seed=seed, method=method, **{"class": k},
                pi_ref=ref[k], estimate=point[k] if point_ok[k] else "NA",
                absolute_error=abs(point[k] - ref[k]) if point_ok[k] else "NA",
                ci_low=low[k] if ok else "NA", ci_high=high[k] if ok else "NA",
                interval_width=high[k] - low[k] if ok else "NA",
                contains_pi_ref=bool(hits[k]) if ok else "NA",
                point_available=bool(point_ok[k]), interval_available=ok,
                failure_reason=result["failure_reason"][k]))
        errors = point - ref
        method_rows.append(dict(
            rep=rep, root_seed=root_seed, seed=seed, method=method,
            L1_error=float(np.abs(errors).sum()) if point_ok.all() else "NA",
            RMSE=float(np.sqrt(np.mean(errors ** 2))) if point_ok.all() else "NA",
            mean_interval_width=float(np.mean((high - low)[interval_ok])) if interval_ok.any() else "NA",
            coverage="NA"))
    return rep, C.sum(axis=1).tolist(), ref.tolist(), class_rows, method_rows


def evaluate(aligned, output, root_seed, reps, rep_start, workers):
    validate(aligned)
    output.mkdir(parents=True, exist_ok=False)
    print(f"Root seed: {root_seed}; reps: {rep_start}..{rep_start + reps - 1}; output: {output.resolve()}", flush=True)
    class_fields = ["rep", "root_seed", "seed", "method", "class", "pi_ref", "estimate",
                    "absolute_error", "ci_low", "ci_high", "interval_width", "contains_pi_ref",
                    "point_available", "interval_available", "failure_reason"]
    method_fields = ["rep", "root_seed", "seed", "method", "L1_error", "RMSE",
                     "mean_interval_width", "coverage"]
    hits_total = {method: 0 for method in METHODS}
    intervals_total = {method: 0 for method in METHODS}
    configure_cmdstan()
    get_logger().setLevel(logging.ERROR)
    # Compile once per job; workers each open the same executable and use separate sample directories.
    with tempfile.TemporaryDirectory(prefix="real_data_stan_", dir=str(output)) as temp:
        try:
            stan_file = Path(temp) / "matched.stan"
            stan_file.write_text(STAN_CODE, encoding="utf-8")
            model = CmdStanModel(stan_file=str(stan_file))
            executable, setup_error = model.exe_file, None
        except Exception as exc:
            executable, setup_error = None, f"Stan setup: {type(exc).__name__}: {exc}"
            print(setup_error, flush=True)
        with (output / "by_class.csv").open("x", newline="", encoding="utf-8") as class_file, \
                (output / "by_method.csv").open("x", newline="", encoding="utf-8") as method_file:
            cw = csv.DictWriter(class_file, fieldnames=class_fields)
            mw = csv.DictWriter(method_file, fieldnames=method_fields)
            cw.writeheader(); mw.writeheader()
            tasks = [(rep, root_seed) for rep in range(rep_start, rep_start + reps)]
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                    initargs=(aligned, executable, setup_error, temp)) as executor:
                for rep, counts, ref, class_rows, method_rows in executor.map(run_one_replicate, tasks):
                    for row in class_rows:
                        if row["interval_available"]:
                            intervals_total[row["method"]] += 1
                            hits_total[row["method"]] += int(row["contains_pi_ref"])
                    cw.writerows(class_rows); mw.writerows(method_rows)
                    class_file.flush(); method_file.flush()
                    print(f"rep={rep} calibration_counts={counts} full_test_reference={ref}", flush=True)
    coverage = {m: hits_total[m] / intervals_total[m] if intervals_total[m] else "NA" for m in METHODS}
    method_path = output / "by_method.csv"
    temporary_path = output / "by_method.tmp"
    with method_path.open("r", newline="", encoding="utf-8") as source_file, \
            temporary_path.open("x", newline="", encoding="utf-8") as result_file:
        reader = csv.DictReader(source_file)
        writer = csv.DictWriter(result_file, fieldnames=method_fields)
        writer.writeheader()
        for row in reader:
            row["coverage"] = coverage[row["method"]]
            writer.writerow(row)
    os.replace(str(temporary_path), str(method_path))
    print("Coverage in job output is computed only over this job's valid intervals; merge jobs for full coverage.", flush=True)
    for method in METHODS:
        print(f"{method}: coverage={coverage[method]} ({hits_total[method]}/{intervals_total[method]})", flush=True)
    print(f"Results saved in {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--labels", type=Path, default=script_dir / "tissuemnist.npz")
    parser.add_argument("--predictions", type=Path,
                        default=script_dir / "tissuemnist_test_[AUC]0.948_[ACC]0.727@autokeras_2.csv")
    parser.add_argument("--seed", type=int, default=None, help="Optional nonnegative root seed to reproduce all 500 replicates")
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--rep-start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.reps <= 0 or args.rep_start < 0 or args.workers <= 0:
        parser.error("--reps and --workers must be positive; --rep-start must be nonnegative")
    if args.seed is None and (args.rep_start != 0 or args.reps != 500):
        parser.error("For partitioned runs, provide the same --seed to every job")
    if args.output is None and (args.rep_start != 0 or args.reps != 500):
        parser.error("For partitioned runs, provide a separate --output for each job")
    root_seed = secrets.randbits(128) if args.seed is None else args.seed
    output = args.output if args.output is not None else Path("results") / f"real_data_500_seed{root_seed}"
    evaluate(load_aligned(args.labels, args.predictions), output, root_seed,
             args.reps, args.rep_start, args.workers)


if __name__ == "__main__":
    main()
