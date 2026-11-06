"""Numerical routines adapted from the group K=5 and K=20 paper implementations."""
import numpy as np
from scipy.optimize import linprog, minimize

SOLVER_TOL = 1e-10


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
    """k=20 backend: minimize simplex residual, then norm at the fixed fit.

    Match multi_matched's two-stage objective without enumerating 2**20 faces.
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
    return ccc_simplex_least_squares_single(q, matrix, full_rank=full_rank)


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
