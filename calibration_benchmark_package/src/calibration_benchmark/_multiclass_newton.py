"""Batched primal-dual Newton fits for the 20-class label-shift likelihood.

All starts are interior. A barrier enforces nonnegativity during optimization.
Candidate selection uses the unpenalized likelihood and simplex optimality
conditions. The likelihood-level constraint governs minimum-norm tie breaking.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg.lapack import get_lapack_funcs

from ._multiclass_numerics import clean_simplex_roundoff
from ._multiclass_shift import (
    MLE_KKT_TOL, MLE_LIKELIHOOD_TOL, MLE_PREVALENCE_TOL,
    mle_estimate, mle_log_likelihood, mle_saturated_fit,
)

K = 20
_IDX = np.arange(K)
MLE_BARRIER_START = 0.3
MLE_BARRIER_FINAL = 1e-10
MLE_NEWTON_TOL = 1e-7
MLE_NEWTON_MAX_ITER = 150
MLE_ACTIVE_TOL = 1e-9
MLE_FLAT_TOL = 1e-9
MLE_BATCH_FITS = 4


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
        cholesky = get_lapack_funcs("potrf", (sym,))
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
    inverse, _, w, s, score_p, cross, c_over_m, row_multiplier, p_multiplier = parts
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
            _, _, _, s, score_p, cross, c_over_m, row_multiplier, p_multiplier = parts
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
                _, _, _, s, score_p, cross, c_over_m, row_multiplier, p_multiplier = parts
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
    """Per-observation loss and the simplex KKT error, unpenalized, 0*log(0)=0."""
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


def _mle_minimum_norm_level(target, calibration, start_p, start_m, best_loss):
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
                values[i] = -mle_log_likelihood(target, calibration, clean_p[i], clean_m[i]) / total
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


def _select(target, calibration, found):
    """Check the best distinct solutions and resolve flat likelihood profiles."""
    points, losses, interior_p, interior_m = found
    if not len(losses):
        raise ArithmeticError("No Newton start passed the simplex optimality check")
    best = int(np.argmin(losses))
    loss = losses[best]
    near = losses <= loss + 2 * MLE_LIKELIHOOD_TOL
    differs = np.ptp(points[near, :K], axis=0).max() > MLE_PREVALENCE_TOL
    if not differs:
        curvature = _mle_profile_curvature(
            interior_p[best:best + 1], interior_m[best:best + 1],
            target[None], calibration[None])[0]
        if curvature > MLE_FLAT_TOL:
            x = points[best]
            point = clean_simplex_roundoff(x[:K])
            matrix = np.stack([clean_simplex_roundoff(row) for row in x[K:].reshape(K, K)])
            actual = -mle_log_likelihood(target, calibration, point, matrix)
            if abs(actual / (target.sum() + calibration.sum()) - loss) <= MLE_LIKELIHOOD_TOL:
                return point, matrix
            raise ArithmeticError("Simplex cleanup changed the likelihood")
    solution = _mle_minimum_norm_level(
        target, calibration, interior_p[best], interior_m[best], loss)
    if solution is None:
        raise ArithmeticError("Minimum-norm likelihood-level fit could not be certified")
    x, _ = solution
    return clean_simplex_roundoff(x[:K]), np.stack([
        clean_simplex_roundoff(row) for row in x[K:].reshape(K, K)])


def mle_estimate_many(targets, calibrations):
    """Fit paired count tables in order, retaining individual numerical failures.

    Each nonsaturated dataset contributes 22 deterministic starts. If a Newton
    result cannot be certified, use the multistart constrained optimizer on
    the same counts. No new data are sampled.
    """
    if len(targets) != len(calibrations):
        raise ValueError("Expected equal numbers of target and calibration arrays")
    results = [None] * len(targets)
    pending = []
    for i, (target, calibration) in enumerate(zip(targets, calibrations)):
        v, c = np.asarray(target, float), np.asarray(calibration, float)
        if (v.shape != (K,) or c.shape != (K, K) or not np.isfinite(v).all()
                or not np.isfinite(c).all() or v.min() < 0 or c.min() < 0
                or v.sum() <= 0 or c.sum() <= 0):
            results[i] = ValueError("Expected nonnegative 20-class counts with positive totals")
            continue
        try:
            results[i] = mle_saturated_fit(v, c)
            if results[i] is None:
                pending.append((i, v, c))
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            results[i] = exc

    for start in range(0, len(pending), MLE_BATCH_FITS):
        block = pending[start:start + MLE_BATCH_FITS]
        try:
            found = _mle_newton_candidates(
                np.stack([v for _, v, _ in block]), np.stack([c for _, _, c in block]))
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            found = [exc] * len(block)
        for (i, v, c), candidates in zip(block, found):
            try:
                if isinstance(candidates, Exception):
                    raise candidates
                results[i] = _select(v, c, candidates)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                warnings.warn(f"Newton fit {i + 1} requires multistart SLSQP: {exc}",
                              RuntimeWarning, stacklevel=2)
                try:
                    results[i] = mle_estimate(v, c)
                except Exception as error:
                    results[i] = error
    return results
