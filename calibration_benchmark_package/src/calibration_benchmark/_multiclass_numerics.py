"""Simplex corrections and matched multiclass estimators."""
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


def _simplex_kkt_error(design, q, point):
    gradient = design.T @ (design @ point - q)
    return max(0.0, float(gradient @ point - gradient.min()))

def _active_set_least_squares(design, q, initial=None):
    """Fully corrective active-set QP; never enumerate supports."""
    tol = SOLVER_TOL
    k = design.shape[1]
    if initial is None:
        point = np.zeros(k)
        point[np.argmin(np.sum((design - q[:, None]) ** 2, axis=0))] = 1
    else:
        point = clean_simplex_roundoff(initial)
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
            point = clean_simplex_roundoff(point)
            support = [i for i in support if point[i] > 0]
            if not support:
                raise ArithmeticError("Empty active set")
            continue
        point = clean_simplex_roundoff(candidate)
        gradient = design.T @ (design @ point - q)
        if float(gradient @ point - gradient.min()) <= tol:
            return point
        entering = int(np.argmin(gradient))
        if entering in support:
            raise ArithmeticError("Active-set stagnation before KKT convergence")
        support = sorted([i for i in support if point[i] > 0] + [entering])
    raise ArithmeticError("Active-set iteration limit exceeded")

def _minimum_norm_fixed_fit(design, point):
    """Minimize norm at the fixed LS fit using feasible active-set steps."""
    tol = SOLVER_TOL
    equality = np.vstack((design, np.ones(design.shape[1])))
    _, singular, vt = np.linalg.svd(equality, full_matrices=False)
    rank = int(np.sum(singular > singular.max() * max(equality.shape) * np.finfo(float).eps))
    basis = vt[:rank]  # Independent, orthonormal equality rows.
    target = basis @ point
    null = vt[rank:].T
    offset = null.T @ point
    unconstrained = point - null @ offset
    if unconstrained.min() >= -tol:
        candidate = clean_simplex_roundoff(unconstrained)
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
        candidate = clean_simplex_roundoff(candidate)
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

def _large_simplex_least_squares(q, design, *, full_rank):
    """Active-set residual minimum, followed by minimum norm at the fixed fit."""
    tol = SOLVER_TOL
    k = len(q)
    try:
        point = _active_set_least_squares(design, q)
    except ArithmeticError:
        answer = minimize(
            lambda x: .5 * float(np.sum((design @ x - q) ** 2)), np.full(k, 1 / k),
            jac=lambda x: design.T @ (design @ x - q), method="SLSQP",
            bounds=[(0, None)] * k,
            constraints=[dict(type="eq", fun=lambda x: x.sum() - 1, jac=lambda x: np.ones(k))],
            options=dict(ftol=1e-14, maxiter=1000))
        point = clean_simplex_roundoff(answer.x)
        if _simplex_kkt_error(design, q, point) > tol:
            point = _active_set_least_squares(design, q, initial=point)
    if _simplex_kkt_error(design, q, point) > tol:
        raise ArithmeticError("Simplex LS failed global KKT verification")
    if not full_rank:
        point = _minimum_norm_fixed_fit(design, point)
        if _simplex_kkt_error(design, q, point) > 5 * tol:
            raise ArithmeticError("Minimum-norm stage changed LS optimality")
    return point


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
