"""Large-class correction feasibility, optimality and numerical regressions."""
import numpy as np
import pytest
from scipy.optimize import linprog

from calibration_benchmark import _multiclass_numerics as numerics
from calibration_benchmark.multiclass import estimate_prevalence
from calibration_benchmark.multiclass_simulation import k20_reference_scenarios


def assert_optimal(q, matrix, point, *, check_minimum_norm=False):
    """Check convex first-order conditions independently of the solver."""
    assert np.isfinite(point).all() and point.min() >= 0
    assert point.sum() == pytest.approx(1., abs=1e-12)
    design = matrix.T
    gradient = design.T @ (design @ point - q)
    assert gradient @ point - gradient.min() <= 1e-9
    if check_minimum_norm:
        # A feasible direction cannot reduce the norm at the same prediction fit.
        equalities = np.vstack((design, np.ones(len(point))))
        _, singular, vt = np.linalg.svd(equalities, full_matrices=False)
        rank = np.sum(singular > singular[0] * max(equalities.shape) * np.finfo(float).eps)
        basis = vt[:rank]
        certificate = linprog(point, A_eq=basis, b_eq=basis @ point, bounds=(0, 1),
                              method="highs", options=dict(primal_feasibility_tolerance=1e-10,
                                                           dual_feasibility_tolerance=1e-10))
        assert certificate.success
        assert point @ point - certificate.fun <= 1e-8


@pytest.mark.parametrize("k", [6, 12, 20, 34])
def test_boundary_correction_at_different_dimensions(k):
    matrix = .4 * np.eye(k) + .6 / k
    q = np.zeros(k)
    q[-1] = 1
    point = numerics.ccc_constrained_correction(q, matrix)
    np.testing.assert_allclose(point, q, atol=1e-12, rtol=0)
    assert_optimal(q, matrix, point)


@pytest.mark.parametrize("k", [6, 12, 20, 34])
def test_singular_correction_shares_indistinguishable_classes(k):
    matrix = np.eye(k)
    matrix[1] = matrix[0]
    q = np.zeros(k)
    q[[0, 1, -1]] = np.array([7, 2, 3]) / 12
    expected = q + q[1] / (k - 1)
    expected[0] /= 2
    expected[1] = expected[0]
    point = numerics.ccc_constrained_correction(q, matrix)
    np.testing.assert_allclose(point, expected, atol=1e-10, rtol=0)
    assert_optimal(q, matrix, point, check_minimum_norm=True)
    permutation = np.random.default_rng(71).permutation(k)
    permuted = numerics.ccc_constrained_correction(q[permutation],
                                                  matrix[np.ix_(permutation, permutation)])
    np.testing.assert_allclose(permuted, point[permutation], atol=1e-10, rtol=0)


def test_nearly_identical_rows_with_boundary_target():
    k = 20
    matrix = (1 - 1e-7) * np.full((k, k), 1 / k) + 1e-7 * np.eye(k)
    q = np.zeros(k)
    q[[0, 4, -1]] = [.25, .5, .25]
    point = numerics.ccc_constrained_correction(q, matrix)
    expected = np.zeros(k)
    expected[4] = 1
    np.testing.assert_allclose(point, expected, atol=1e-12, rtol=0)
    assert_optimal(q, matrix, point)


def test_nearly_duplicate_rows_keep_the_boundary_optimum():
    matrix = np.eye(20)
    matrix[1] = (1 - 1e-8) * matrix[0] + 1e-8 * matrix[1]
    q = np.zeros(20)
    q[[0, 1, -1]] = np.array([7, 2, 3]) / 12
    point = numerics.ccc_constrained_correction(q, matrix)
    assert point[0] == 0
    assert point[1] == pytest.approx(.5921052704293631, abs=1e-10)
    assert point[-1] == pytest.approx(.2587719294205912, abs=1e-10)
    np.testing.assert_allclose(point[2:-1], .00877192942059094, atol=1e-10, rtol=0)
    assert_optimal(q, matrix, point)


def test_rank_five_mixture_preserves_the_exact_fit_and_minimum_norm():
    spec = k20_reference_scenarios()["label_shift"]
    p, matrix = spec["prevalence"], spec["confusion"]
    rng = np.random.default_rng(np.random.SeedSequence([2026, 991]))
    # Reconstruct the rank-deficient case following the sparse input draws.
    for rho in (p, spec["calibration_prevalence"]):
        rng.multinomial(40, (rho[:, None] * matrix).ravel())
        rng.multinomial(20000, matrix.T @ p)
    for _ in range(3):
        latent = rng.dirichlet(np.full(5, .5), size=20)
        channels = rng.dirichlet(np.full(20, .5), size=5)
        matrix = latent @ channels
        rng.dirichlet(np.full(20, .1))
    q = matrix.T @ p
    assert np.linalg.matrix_rank(matrix) == 5
    point = numerics.ccc_constrained_correction(q, matrix)
    np.testing.assert_allclose(matrix.T @ point, q, atol=1e-10, rtol=0)
    assert_optimal(q, matrix, point, check_minimum_norm=True)


def test_fixed_bootstrap_counts_meet_optimality_conditions():
    # Fixed counts isolate the numerical regression from random-number versions.
    target = np.array([668, 819, 251, 237, 129, 571, 527, 1827, 444, 380,
                       2300, 1885, 1688, 2392, 925, 455, 824, 1846, 655, 1177])
    calibration = np.array([
        [28, 0, 0, 0, 0, 2, 0, 3, 0, 0, 2, 0, 0, 3, 0, 0, 0, 0, 0, 0],
        [0, 47, 0, 0, 0, 0, 1, 2, 0, 1, 0, 0, 0, 4, 0, 1, 0, 3, 0, 0],
        [0, 0, 9, 0, 0, 0, 0, 3, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 11, 0, 0, 0, 2, 0, 0, 1, 0, 1, 2, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 10, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 11, 1, 0, 0, 0, 1, 0, 0, 3, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 3, 14, 1, 0, 0, 1, 0, 0, 4, 0, 0, 0, 5, 0, 0],
        [0, 1, 2, 0, 0, 7, 0, 24, 2, 3, 6, 1, 1, 6, 0, 0, 2, 4, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 4, 0, 2, 9, 0, 1, 15, 0, 4, 0, 1, 2, 9],
        [2, 0, 1, 3, 0, 4, 1, 6, 1, 2, 13, 72, 3, 18, 1, 3, 3, 10, 2, 6],
        [2, 1, 1, 0, 0, 3, 0, 11, 1, 0, 13, 1, 76, 11, 3, 2, 0, 4, 0, 3],
        [0, 0, 0, 0, 0, 2, 5, 7, 0, 1, 8, 4, 3, 26, 0, 2, 0, 5, 3, 0],
        [0, 0, 0, 3, 0, 0, 0, 1, 1, 0, 4, 0, 0, 9, 26, 0, 0, 0, 0, 2],
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 4, 1, 0, 3, 1, 25, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 3, 0, 5, 0, 1, 3, 2, 4, 6, 0, 0, 28, 0, 0, 0],
        [0, 5, 0, 0, 2, 2, 4, 7, 2, 0, 7, 3, 1, 12, 1, 2, 0, 34, 4, 3],
        [2, 0, 1, 0, 0, 0, 0, 3, 2, 0, 5, 0, 0, 4, 0, 0, 0, 5, 31, 0],
        [0, 1, 0, 0, 0, 0, 0, 5, 1, 4, 13, 7, 0, 9, 0, 0, 2, 2, 1, 21],
    ])
    expected = [
        .03680094511920873, .0342397421616919, .012078269511739272, .007371181691740809,
        .004439729082205569, 0, .03353775573528032, .08040908177715288, .010416214699605292,
        .025689137117115242, 0, .1442706107851097, .12634952761301352, .01859097399940332,
        .06555301625666915, .01901826076818795, .06102162966114599, .1485959270638885,
        .036549436882703686, .13506856007413814,
    ]
    fit = estimate_prevalence(target, calibration, method="CCC", population="label_shift",
                              interval=None)
    assert fit.status == "ok"
    np.testing.assert_allclose(fit.estimate, expected, atol=1e-10, rtol=0)
    matrix = calibration / calibration.sum(axis=1, keepdims=True)
    assert_optimal(target / target.sum(), matrix, np.array(fit.estimate))


def test_slsqp_fallback_preserves_the_fixed_fit_tie_break(monkeypatch):
    def unavailable_active_set(*args, **kwargs):
        raise ArithmeticError("Active-set numerical failure")

    monkeypatch.setattr(numerics, "_active_set_least_squares", unavailable_active_set)
    matrix = np.full((12, 12), 1 / 12)
    q = np.arange(1, 13, dtype=float)
    q /= q.sum()
    point = numerics.ccc_constrained_correction(q, matrix)
    np.testing.assert_allclose(point, np.full(12, 1 / 12), atol=1e-10, rtol=0)
    assert_optimal(q, matrix, point, check_minimum_norm=True)


def test_k20_minimum_norm_at_nonnegative_boundary():
    """Class 2 predicts classes 0 and 1 equally, leaving one free weight."""
    calibration = 2 * np.eye(20, dtype=int)
    calibration[2, :3] = [1, 1, 0]
    target = np.zeros(20, dtype=int)
    target[:2] = [95, 5]
    # Exact fits have weights (.95 - t/2, .05 - t/2, t). The unconstrained
    # minimum has t = 1/3, but nonnegativity restricts t to [0, .1].
    expected = np.zeros(20)
    expected[:3] = [.9, 0, .1]
    fit = estimate_prevalence(target, calibration, method="CCC", interval=None)
    assert fit.status == "ok"
    point = np.asarray(fit.estimate)
    np.testing.assert_allclose(point, expected, rtol=0, atol=1e-10)
    matrix = calibration / 2
    q = target / target.sum()
    np.testing.assert_allclose(matrix.T @ point, q, rtol=0, atol=1e-10)
    assert_optimal(q, matrix, point, check_minimum_norm=True)
