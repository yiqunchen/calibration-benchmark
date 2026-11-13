"""Simplex corrections and matched estimators from the K=5 study."""
from itertools import combinations

import numpy as np
from scipy.optimize import linprog, minimize

SOLVER_TOL = 1e-10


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


def ccc_simplex_least_squares_single(q, matrix, *, full_rank):
    """Two stages: simplex residual minimum, then minimum norm at that fit.

    At K=5 there are 31 nonempty faces. The second
    stage fixes A @ p, rather than perturbing the first-stage objective.
    """
    design_matrix = np.asarray(matrix, dtype=float).T
    q = np.asarray(q, dtype=float)
    k = len(q)
    best, best_loss = None, np.inf
    for size in range(1, k + 1):
        for support in combinations(range(k), size):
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
            candidate = np.zeros(k)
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
    if full_rank:
        return best

    fitted = design_matrix @ best
    equality_matrix = np.vstack((design_matrix, np.ones((1, k))))
    equality_target = np.r_[fitted, 1.0]
    minimum_norm, minimum_norm_squared = None, np.inf
    for size in range(1, k + 1):
        for support in combinations(range(k), size):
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
            candidate = np.zeros(k)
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


def _minimum_norm_fixed_fit(design, point):
    """Minimize squared norm with nonnegative weights at the same fitted predictions."""
    k = len(point)
    equalities = np.vstack((design, np.ones(k)))
    _, singular, vt = np.linalg.svd(equalities, full_matrices=False)
    rank = np.sum(singular > singular[0] * max(equalities.shape) * np.finfo(float).eps)
    basis = vt[:rank]
    rhs = basis @ point

    def dual(multiplier):
        # For fixed multipliers, the nonnegative minimizer is the positive
        # part of A.T @ multiplier. Matching the equalities solves the dual.
        weights = np.maximum(basis.T @ multiplier, 0)
        return 0.5 * (weights @ weights) - rhs @ multiplier, basis @ weights - rhs

    answer = minimize(dual, rhs, method="BFGS", jac=True,
                      options=dict(gtol=1e-12, maxiter=1000))
    scores = basis.T @ answer.x
    # At a degenerate boundary, roundoff can change the apparent support.
    # Polish that face and verify both its fixed fit and global optimality.
    for threshold in (0, np.sqrt(np.finfo(float).eps), -SOLVER_TOL):
        support = scores > threshold
        candidate = np.zeros(k)
        candidate[support] = np.linalg.lstsq(basis[:, support], rhs, rcond=None)[0]
        if (candidate.min() < -SOLVER_TOL or
                np.max(np.abs(equalities @ (candidate - point))) > SOLVER_TOL):
            continue
        candidate = clean_simplex_roundoff(candidate)
        certificate = linprog(
            candidate, A_eq=basis, b_eq=rhs, bounds=(0, 1), method="highs",
            options=dict(primal_feasibility_tolerance=SOLVER_TOL,
                         dual_feasibility_tolerance=SOLVER_TOL),
        )
        if (certificate.success and candidate @ candidate - certificate.fun <= SOLVER_TOL and
                np.max(np.abs(equalities @ (candidate - point))) <= SOLVER_TOL):
            return candidate
    raise ArithmeticError("No certified minimum-norm solution at the fitted predictions.")


def _large_simplex_least_squares(q, design, *, full_rank):
    """Solve the same two-stage problem without listing every simplex face."""
    k = len(q)

    def gradient(p):
        return design.T @ (design @ p - q)

    # Scale the objective and gradient together to resolve small differences
    # between neighboring faces without changing the residual minimizer.
    scale = 1.0 / max(np.linalg.norm(design, ord=2) ** 2, 1e-12)
    answer = minimize(
        lambda p: 0.5 * scale * np.sum((design @ p - q) ** 2), np.full(k, 1 / k),
        jac=lambda p: scale * gradient(p), method="SLSQP", bounds=[(0, 1)] * k,
        constraints=[dict(type="eq", fun=lambda p: p.sum() - 1, jac=lambda p: np.ones(k))],
        options=dict(ftol=1e-14, maxiter=1000),
    )
    point = clean_simplex_roundoff(answer.x)
    # Polish the least-squares fit on the face found by the optimizer.
    support = np.flatnonzero(point > SOLVER_TOL)
    if len(support) > 1:
        block = design[:, support]
        free = np.linalg.lstsq(block[:, :-1] - block[:, [-1]], q - block[:, -1], rcond=None)[0]
        weights = np.r_[free, 1 - free.sum()]
        if weights.min() >= -SOLVER_TOL:
            point = np.zeros(k)
            point[support] = clean_simplex_roundoff(weights)
    grad = gradient(point)
    if grad @ point - grad.min() > SOLVER_TOL:
        raise ArithmeticError("Simplex residual minimum failed KKT verification.")
    if full_rank:
        return point
    return _minimum_norm_fixed_fit(design, point)


def ccc_constrained_correction(q, matrix):
    """Shared CCC/S-CCC/BMP correction, with rank used only for branching."""
    q, matrix = np.asarray(q, dtype=float), np.asarray(matrix, dtype=float)
    k = q.size
    if (q.shape != (k,) or matrix.shape != (k, k)
            or not np.isfinite(q).all() or not np.isfinite(matrix).all()):
        raise ValueError("Correction requires a finite k-vector and k by k matrix.")
    design = matrix.T
    full_rank = np.linalg.matrix_rank(design) == k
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
    if k <= 5:
        return ccc_simplex_least_squares_single(q, matrix, full_rank=full_rank)
    return _large_simplex_least_squares(q, design, full_rank=full_rank)


def ccc_calibration_matrix(calibration, pseudocount=None):
    """Use empirical rows (empty = uniform) or the specified fixed pseudocounts."""
    calibration = np.asarray(calibration, dtype=float)
    k = calibration.shape[0]
    adjusted = calibration if pseudocount is None else calibration + pseudocount
    row_totals = adjusted.sum(axis=1)
    return np.divide(
        adjusted, row_totals[:, None],
        out=np.full_like(adjusted, 1.0 / k),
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
    k = len(target)
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    n_target = target.sum()
    m_calibration = calibration.sum()
    predicted_totals = calibration.sum(axis=0)
    reverse_probabilities = np.divide(
        calibration, predicted_totals, out=np.full_like(calibration, 1.0 / k),
        where=predicted_totals > 0,
    )
    pooled_prediction = (target + predicted_totals) / (n_target + m_calibration)
    return reverse_probabilities @ pooled_prediction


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

def raw_ppi(target, calibration):
    """Target prediction fractions plus the mean calibration residual."""
    target = np.asarray(target, dtype=float)
    calibration = np.asarray(calibration, dtype=float)
    # Rows index true classes and columns index predictions.
    total = calibration.sum(axis=(-2, -1))[..., None]
    residual = (calibration.sum(axis=-1) - calibration.sum(axis=-2)) / total
    return target / target.sum(axis=-1, keepdims=True) + residual
