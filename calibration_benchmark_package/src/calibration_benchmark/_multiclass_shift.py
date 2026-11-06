"""Joint target-prevalence MLE under label shift, from multi_class_transfer.py."""
import numpy as np
from scipy.optimize import linprog, minimize

from ._multiclass_numerics import SOLVER_TOL, ccc_calibration_matrix, clean_simplex_roundoff

MLE_LIKELIHOOD_TOL = 1e-10
MLE_KKT_TOL = 1e-7
MLE_PREVALENCE_TOL = 1e-5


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
    k = equality.shape[1]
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
        np.zeros(k), A_eq=basis, b_eq=reduced_rhs, A_ub=inequality, b_ub=upper,
        bounds=[(0, 1)] * k, method="highs", options=lp_options)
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
                   method="SLSQP", bounds=[(0, 1)] * k, constraints=constraints,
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
        bounds=[(0, 1)] * k, method="highs", options=lp_options)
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
    k = len(target)
    qhat = target / target.sum()
    observed = calibration.sum(axis=1) > 0
    matrix = ccc_calibration_matrix(calibration)
    if observed.all():
        if np.linalg.matrix_rank(matrix) == k:
            try:
                point = clean_simplex_roundoff(np.linalg.solve(matrix.T, qhat))
            except (ArithmeticError, np.linalg.LinAlgError):
                return None
            if np.max(np.abs(matrix.T @ point - qhat)) > SOLVER_TOL:
                return None
        else:
            point = mle_minimum_norm_polytope(
                np.vstack((np.ones(k), matrix.T)), np.r_[1., qhat])
            if point is None:
                return None
    else:
        design = matrix.T.copy()
        design[:, ~observed] = 0
        point = mle_minimum_norm_polytope(
            np.ones((1, k)), np.ones(1), design, qhat)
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
    k = len(calibration)
    initial_matrix = (calibration + 1e-6) / (
        calibration.sum(axis=1, keepdims=True) + k * 1e-6)
    uniform = np.full(k, 1 / k)
    yield np.r_[uniform, initial_matrix.ravel()]
    labels = (calibration.sum(axis=1) + 1e-6) / (calibration.sum() + k * 1e-6)
    yield np.r_[labels, np.full(k * k, 1 / k)]
    for i in range(k):
        peaked = np.full(k, .05 / (k - 1))
        peaked[i] = .95
        yield np.r_[peaked, initial_matrix.ravel()]


def mle_interior_initial_values(target, calibration):
    """Extra starts with target-supported prediction columns.

    An almost-empty fitted prediction column can give enormous scores when
    target counts in that column are positive. Mixing the empirical rows with
    a positive target distribution avoids this initialization problem. These
    values are starts only; no pseudocounts enter the likelihood.
    """
    k = len(target)
    target_distribution = (target + .1) / (target.sum() + .1 * k)
    matrix = (.85 * ccc_calibration_matrix(calibration)
              + .15 * target_distribution[None, :])
    yield np.r_[np.full(k, 1 / k), matrix.ravel()]
    labels = (calibration.sum(axis=1) + .5) / (calibration.sum() + .5 * k)
    yield np.r_[labels, matrix.ravel()]
    for i in range(k):
        peaked = np.full(k, .05 / (k - 1))
        peaked[i] = .95
        yield np.r_[peaked, matrix.ravel()]


def mle_alternating_start(target, calibration, start, max_cycles=40):
    """Alternate the concave pi and M subproblems, returning a joint-fit start.

    Each accepted block update is feasible and nondecreasing in likelihood.
    Alternating updates can still converge to a nonglobal stationary point;
    a joint optimization and multistart comparison must follow them.
    The returned trace is useful for checking monotonicity in small tests.
    """
    k = len(target)
    p, matrix = start[:k].copy(), start[k:].reshape(k, k).copy()
    positive_v, positive_c = target > 0, calibration > 0
    n_target = float(target.sum())
    total = n_target + calibration.sum()
    row_equalities = np.zeros((k, k * k))
    for i in range(k):
        row_equalities[i, k * i:k * (i + 1)] = 1

    def p_objective(point):
        q = matrix.T @ point
        if np.any(q[positive_v] <= 0):
            return np.inf, np.zeros(k)
        score = np.divide(target, q, out=np.zeros(k), where=positive_v)
        loss = -np.sum(target[positive_v] * np.log(q[positive_v])) / n_target
        return loss, -matrix @ score / n_target

    def matrix_objective(values):
        rows = values.reshape(k, k)
        likelihood = mle_log_likelihood(target, calibration, p, rows)
        if not np.isfinite(likelihood):
            return np.inf, np.zeros(k * k)
        q = rows.T @ p
        score_q = np.divide(target, q, out=np.zeros(k), where=positive_v)
        score_m = np.divide(calibration, rows, out=np.zeros((k, k)), where=positive_c)
        return -likelihood / total, -(score_m + p[:, None] * score_q).ravel() / total

    likelihood = mle_log_likelihood(target, calibration, p, matrix)
    trace = [likelihood]
    for _ in range(max_cycles):
        fit = minimize(p_objective, p, jac=True, method="SLSQP",
                       bounds=[(0, 1)] * k,
                       constraints=[dict(type="eq", fun=lambda z: z.sum() - 1,
                                         jac=lambda z: np.ones(k))],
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
                       bounds=[(0, 1)] * (k * k),
                       constraints=[dict(type="eq", fun=lambda z: row_equalities @ z - 1,
                                         jac=lambda z: row_equalities)],
                       options=dict(ftol=1e-13, maxiter=1000))
        if not fit.success:
            break
        try:
            rows = np.stack([clean_simplex_roundoff(row)
                             for row in fit.x.reshape(k, k)])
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


def mle_estimate(target, calibration, initial_fit=None, *, alternating=False, interior_starts=True):
    """Joint label-shift MLE, then minimum ||pi||^2 at the best likelihood.

    rho profiles out as n/m. The saturated branch is globally certified.
    Otherwise retain the original k+2 starts, add k+2 interior starts and
    an optional original-data fit, and refine the best numerical likelihood.
    Optional alternating convex block fits provide additional starts;
    finite multistart is NOT a proof of global optimality. The second stage
    constrains the likelihood (within MLE_LIKELIHOOD_TOL per observation),
    varies BOTH pi and M, and never adds a ridge term to the likelihood.
    Returns (pi, M); numerical failures raise and are recorded by the caller.
    """
    k = len(target)
    target, calibration = np.asarray(target, float), np.asarray(calibration, float)
    if (target.shape != (k,) or calibration.shape != (k, k)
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
        p, matrix = parameters[:k], parameters[k:].reshape(k, k)
        likelihood = mle_log_likelihood(target, calibration, p, matrix)
        if not np.isfinite(likelihood):
            return np.inf, np.zeros_like(parameters)
        q = matrix.T @ p
        score_q = np.divide(target, q, out=np.zeros(k), where=positive_v)
        score_m = np.divide(calibration, matrix, out=np.zeros((k, k)), where=positive_c)
        gradient = -np.r_[matrix @ score_q,
                          (score_m + p[:, None] * score_q).ravel()] / total
        return -likelihood / total, gradient

    equalities = np.zeros((k + 1, k + k * k))
    equalities[0, :k] = 1
    for i in range(k):
        equalities[i + 1, k + i * k:k + (i + 1) * k] = 1
    constraints = [dict(type="eq", fun=lambda x: equalities @ x - 1,
                        jac=lambda x: equalities)]
    bounds = [(0, 1)] * (k + k * k)

    def checked(fit):
        if not fit.success or not np.isfinite(fit.x).all():
            return None
        try:
            p = clean_simplex_roundoff(fit.x[:k])
            matrix = np.stack([clean_simplex_roundoff(row)
                               for row in fit.x[k:].reshape(k, k)])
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
        errors = [gradient[:k] @ x[:k] - gradient[:k].min()]
        for i in range(k):
            section = slice(k + i * k, k + (i + 1) * k)
            errors.append(gradient[section] @ x[section] - gradient[section].min())
        if max(errors) > MLE_KKT_TOL:
            refined = minimize(objective, x, jac=True, method="SLSQP", bounds=bounds,
                               constraints=constraints,
                               options=dict(ftol=1e-15, maxiter=4000))
            candidate = checked(refined)
            if candidate is None:
                return None
            x, _, gradient = candidate
            sections = [slice(0, k)] + [slice(k + i*k, k + (i+1)*k) for i in range(k)]
            if max(gradient[s] @ x[s] - gradient[s].min() for s in sections) > MLE_KKT_TOL:
                return None
        return candidate

    starts = list(mle_initial_values(calibration))
    if initial_fit is not None:
        initial_p, initial_matrix = initial_fit
        initial_p = clean_simplex_roundoff(initial_p)
        initial_matrix = np.stack([clean_simplex_roundoff(row) for row in initial_matrix])
        if initial_matrix.shape != (k, k):
            raise ValueError("MLE warm start requires a k by k matrix.")
        starts.append(np.r_[initial_p, initial_matrix.ravel()])
    interior = list(mle_interior_initial_values(target, calibration)) if interior_starts else []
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
        if np.max(np.ptp([item[0][:k] for item in tied], axis=0)) > MLE_PREVALENCE_TOL:
            # Verify apparent ties with tighter likelihood optimization first.
            polished = []
            for candidate in tied:
                refined = optimize(candidate[0], ftol=1e-15, maxiter=4000)
                polished.append(refined if refined is not None and refined[1] <= candidate[1]
                                else candidate)
            candidates = [item for item in candidates if item[1] - best_loss > MLE_LIKELIHOOD_TOL] + polished
            best_loss = min(item[1] for item in candidates)
            tied = [item for item in candidates if item[1] - best_loss <= MLE_LIKELIHOOD_TOL]
        if np.max(np.ptp([item[0][:k] for item in tied], axis=0)) <= MLE_PREVALENCE_TOL:
            # Starts agree on pi: do not shrink a unique estimate merely because
            # the numerical likelihood tolerance admits nearby inferior fits.
            chosen = min(tied, key=lambda item: item[1])[0]
            return chosen[:k], chosen[k:].reshape(k, k)
        # Minimize over the likelihood-level set, not just the list of candidates.
        level_constraints = constraints + [dict(
            type="ineq", fun=lambda x: best_loss + MLE_LIKELIHOOD_TOL - objective(x)[0],
            jac=lambda x: -objective(x)[1])]
        solutions = []
        improved = []
        for start, _, _ in tied:
            fit = minimize(lambda x: .5 * float(x[:k] @ x[:k]), start,
                           jac=lambda x: np.r_[x[:k], np.zeros(k*k)],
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
        chosen = min(solutions, key=lambda item: float(item[0][:k] @ item[0][:k]))[0]
        return chosen[:k], chosen[k:].reshape(k, k)
    raise ArithmeticError("MLE likelihood kept improving during minimum-norm refinement.")
