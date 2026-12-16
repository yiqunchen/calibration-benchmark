"""Numerical regression tests for the 20-class label-shift likelihood."""
import numpy as np
import pytest

from calibration_benchmark import _multiclass_newton as newton
from calibration_benchmark._multiclass_shift import mle_log_likelihood, mle_saturated_fit
from calibration_benchmark.multiclass import _paired_bootstrap_draws, estimate_prevalence
from calibration_benchmark.multiclass_simulation import k20_reference_scenarios, simulate_multiclass


@pytest.fixture
def counts():
    case = k20_reference_scenarios()["label_shift"]
    # First study replicate. Hold both streams fixed independently of the runner.
    return simulate_multiclass(case["prevalence"], case["confusion"], n_target=20000,
                               n_calibration=1000, calibration_prevalence=case["calibration_prevalence"],
                               rng=3652079416)


def unexpected_fit(*args, **kwargs):
    pytest.fail("Unexpected optimizer path")


def test_newton_nonsaturated_point_and_batch(counts, monkeypatch):
    t, c = counts
    assert mle_saturated_fit(t, c) is None
    monkeypatch.setattr(newton, "mle_estimate", unexpected_fit)
    result = estimate_prevalence(t, c, method="mle", population="label_shift",
                                 mle_solver="newton", interval=None)
    assert result.status == "ok" and result.settings["mle_solver"] == "newton"
    # Independent numerical check in validation/check_k20_mle.py.
    expected = [
        .031623271084, .039618793838, .009278342408, .015463329960, .001496939512,
        0, .015488612359, .119040910895, .006908898652, .068856098550,
        0, .156016359596, .116022371965, .032778791232, .041436392775,
        .007595941882, .060095110322, .131301366449, .037549983927, .109428484593,
    ]
    np.testing.assert_allclose(result.estimate, expected, rtol=0, atol=2e-7)

    # The second item is the original dataset, with a different fit on either side.
    v, a = _paired_bootstrap_draws(t, c, 1500, np.random.default_rng(2532609184))
    batch = newton.mle_estimate_many([v[0], t, v[1]], [a[0], c, a[1]])
    assert len(batch) == 3
    np.testing.assert_allclose(batch[1][0], result.estimate, rtol=0, atol=2e-7)
    for (point, matrix), target, calibration, value in zip(
        batch, [v[0], t, v[1]], [a[0], c, a[1]],
        [-2.695205271225152, -2.703246185440479, -2.689793560158785],
    ):
        actual = mle_log_likelihood(target, calibration, point, matrix) / 21000
        assert actual == pytest.approx(value, rel=0, abs=1e-10)


def test_saturated_tie_and_invalid_target_do_not_trigger_newton(monkeypatch):
    # The first two classes predict identically. Only their total mass is identified.
    c = 50 * np.eye(20, dtype=int)
    c[1] = c[0]
    t = np.full(20, 1000)
    t[:2] = [2000, 0]
    monkeypatch.setattr(newton, "_mle_newton_candidates", unexpected_fit)
    bad, tied = newton.mle_estimate_many([np.zeros_like(t), t], [c, c])
    assert isinstance(bad, ValueError)
    point, matrix = tied
    np.testing.assert_allclose(point, .05, atol=1e-12, rtol=0)
    np.testing.assert_allclose(matrix.T @ point, t / t.sum(), atol=1e-12, rtol=0)


def test_failed_newton_batch_falls_back_on_each_original_table(counts, monkeypatch):
    t, c = counts
    v, a = _paired_bootstrap_draws(t, c, 1500, np.random.default_rng(2532609184))
    seen = []

    def failed_batch(targets, calibrations):
        raise np.linalg.LinAlgError("Test singularity")

    def fallback(target, calibration):
        seen.append((target, calibration))
        if len(seen) == 1:
            raise ArithmeticError("First refit failed")
        return target / target.sum(), np.eye(20)

    monkeypatch.setattr(newton, "_mle_newton_candidates", failed_batch)
    monkeypatch.setattr(newton, "mle_estimate", fallback)
    with pytest.warns(RuntimeWarning, match="SLSQP"):
        failed, recovered = newton.mle_estimate_many(v[:2], a[:2])
    assert isinstance(failed, ArithmeticError)
    np.testing.assert_array_equal(recovered[0], v[1] / v[1].sum())
    assert len(seen) == 2
    for i, (target, calibration) in enumerate(seen):
        np.testing.assert_array_equal(target, v[i])
        np.testing.assert_array_equal(calibration, a[i])
