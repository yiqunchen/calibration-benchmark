"""K=5 fit and bootstrap failure policies through the public multiclass API."""
import numpy as np
import pytest

from calibration_benchmark import multiclass


TARGET = np.array([19, 21, 20, 18, 22])
CALIBRATION = 12 * np.eye(5, dtype=int) + 1
POINT = np.full(5, .2)


def estimate(method, **kwargs):
    return multiclass.estimate_prevalence(TARGET, CALIBRATION, method=method, **kwargs)


@pytest.mark.parametrize("method,attribute", [
    ("CCC", "estimate_ccc"), ("Shrinkage-CCC", "estimate_ccc"), ("MLE", "matched_mle_marginals"),
])
@pytest.mark.parametrize("usable", [7, 8])
def test_bootstrap_fits_count_successful_vectors_after_solver_errors(monkeypatch, method,
                                                                   attribute, usable):
    calls = []

    def fit(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            return POINT
        if len(calls) > usable + 1:
            raise ValueError("numerical backend rejected this sample")
        return TARGET / TARGET.sum()

    monkeypatch.setattr(multiclass, attribute, fit)
    result = estimate(method, n_bootstrap=10, rng=19)
    assert len(calls) == 11 and result.diagnostics["draws_usable"] == usable
    assert "ValueError:" in result.diagnostics["first_draw_failure"]
    np.testing.assert_array_equal(result.estimate, POINT)
    if usable == 8:
        assert result.status == "ok"
        np.testing.assert_allclose([result.ci_lower, result.ci_upper],
                                   [TARGET / TARGET.sum()] * 2)
    else:
        assert result.status == "bootstrap_incomplete"
        assert "7/10" in result.diagnostics["failure_reason"]
        assert np.isnan([result.ci_lower, result.ci_upper]).all()


def test_transfer_mle_discards_invalid_bootstrap_vectors_and_warns(monkeypatch):
    matrix = CALIBRATION / CALIBRATION.sum(1, keepdims=True)
    # Two unusable draws leave exactly 80%. Roundoff on draw three is small
    # enough to pass the feasibility check, and its coordinates are retained.
    draws = iter([np.array([-.2, .3, .3, .3, .3]), POINT[:-1],
                  np.array([-1e-12, .25 + 1e-12, .25, .25, .25]), *([POINT] * 7)])

    def fit(target, calibration, initial=None, **opts):
        if initial is None:
            return POINT, matrix
        assert initial[0] is POINT and initial[1] is matrix
        return next(draws), matrix

    monkeypatch.setattr(multiclass, "mle_estimate", fit)
    with pytest.warns(RuntimeWarning, match="8/10 usable"):
        result = estimate("MLE", population="label_shift", n_bootstrap=10, rng=19)
    assert result.status == "ok" and result.diagnostics["draws_usable"] == 8
    assert result.ci_lower[0] == pytest.approx(-1e-12 + .175 * (.2 + 1e-12), abs=1e-15)


@pytest.mark.parametrize("usable", [6, 7])
def test_bmp_attempts_all_draws_and_requires_strictly_more_than_three_quarters(
        monkeypatch, usable):
    calls = []

    def fit(q, matrix):
        calls.append(None)
        if len(calls) == 8:
            return [np.nan] * 5
        if len(calls) > usable:
            raise TypeError("solver could not fit component draw")
        return POINT

    monkeypatch.setattr(multiclass, "ccc_constrained_correction", fit)
    result = estimate("BMP", n_draws=8, rng=2)
    assert len(calls) == 8 and result.diagnostics["draws_usable"] == usable
    if usable == 7:
        assert result.status == "ok"
        np.testing.assert_allclose([result.estimate, result.ci_lower, result.ci_upper], .2)
    else:
        assert result.status == "component_incomplete"
        assert np.isnan([result.estimate, result.ci_lower, result.ci_upper]).all()
        assert "TypeError" in result.diagnostics["failure_reason"]


@pytest.mark.parametrize("method", ["CCC", "PPI", "MLE", "Shrinkage-CCC"])
def test_bootstrap_summary_errors_preserve_point(monkeypatch, method):
    def broken_quantile(*args, **kwargs):
        raise IndexError("percentile calculation failed")

    no_interval = estimate(method, interval=None)
    monkeypatch.setattr(multiclass.np, "quantile", broken_quantile)
    result = estimate(method, n_bootstrap=5, rng=3)
    assert result.status == "bootstrap_incomplete"
    assert "IndexError: percentile calculation failed" in result.diagnostics["failure_reason"]
    np.testing.assert_array_equal(no_interval.estimate, result.estimate)
    assert np.isnan([result.ci_lower, result.ci_upper]).all()


def test_original_point_failure_keeps_research_method_prefix(monkeypatch):
    monkeypatch.setattr(multiclass, "estimate_ccc", lambda *args, **kwargs: np.full(5, np.nan))
    result = estimate("CCC", n_bootstrap=5, rng=19)
    assert result.status == "fit_failed" and result.diagnostics["draws_requested"] == 0
    assert result.diagnostics["failure_reason"] == (
        "Point correction: ArithmeticError: Solver returned a nonfinite point estimate.")
    assert np.isnan([result.estimate, result.ci_lower, result.ci_upper]).all()


def test_wrong_original_vector_shape_is_a_method_output_error(monkeypatch):
    monkeypatch.setattr(multiclass, "estimate_ccc", lambda *args, **kwargs: np.full(4, .25))
    with pytest.raises(ValueError, match="Method results must contain K components"):
        estimate("CCC", n_bootstrap=5, rng=19)


@pytest.mark.parametrize("method", ["PPI", "CCC", "BMP"])
def test_short_draw_batches_are_unavailable(monkeypatch, method):
    class ShortStream(np.random.Generator):
        def multinomial(self, n, pvals, size=None):
            draws = super().multinomial(n, pvals, size=size)
            return draws[:-1] if len(pvals) == 5 else draws

        def dirichlet(self, alpha, size=None):
            return super().dirichlet(alpha, size=size)[:-1]

    result = estimate(method, n_bootstrap=5, n_draws=5, rng=ShortStream(np.random.PCG64(2)))
    assert result.status in ("component_incomplete", "bootstrap_incomplete")
    required = "all 5 draws" if method == "BMP" else "all 5 paired draws"
    assert required in result.diagnostics["failure_reason"]
    assert np.isnan([result.ci_lower, result.ci_upper]).all()


def test_keyboard_interrupt_propagates_from_individual_fit(monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(multiclass, "estimate_ccc", interrupted)
    with pytest.raises(KeyboardInterrupt):
        estimate("CCC", n_bootstrap=8, rng=7)


def test_projected_ppi_distinguishes_point_and_bootstrap_projection_errors(monkeypatch):
    original = multiclass.project_to_simplex
    message = "test projection failure"

    def projection(vector):
        if vector.ndim == 1:
            raise ValueError(message)
        return original(vector)

    monkeypatch.setattr(multiclass, "project_to_simplex", projection)
    with pytest.raises(ValueError, match=message):
        estimate("PPI", n_bootstrap=5, rng=3)

    def bootstrap_projection(vector):
        if vector.ndim == 2:
            raise ValueError(message)
        return original(vector)

    monkeypatch.setattr(multiclass, "project_to_simplex", bootstrap_projection)
    result = estimate("PPI", n_bootstrap=5, rng=3)
    assert result.status == "bootstrap_incomplete"
    assert result.diagnostics["failure_reason"] == "ValueError: " + message
    assert np.isfinite(result.estimate).all() and np.isnan(result.ci_lower).all()


def test_generic_bootstrap_uses_k_class_buffer_broadcasting(monkeypatch):
    calls = []

    def fit(*args, **kwargs):
        calls.append(None)
        return POINT if len(calls) == 1 else np.array([.2])

    monkeypatch.setattr(multiclass, "estimate_ccc", fit)
    result = estimate("CCC", n_bootstrap=5, rng=3)
    assert result.status == "ok" and result.diagnostics["draws_usable"] == 5
    np.testing.assert_array_equal(result.ci_lower, POINT)


@pytest.mark.parametrize("method", ["PPI", "MLE", "CCC", "Shrinkage-CCC"])
def test_bootstrap_endpoint_vectors_are_validated_outside_percentile_fit(monkeypatch, method):
    monkeypatch.setattr(multiclass.np, "quantile", lambda *args, **kwargs: np.ones((2, 4)))
    with pytest.raises(ValueError, match="Method results must contain K components"):
        estimate(method, n_bootstrap=5, rng=3)


@pytest.mark.parametrize("method", ["CC", "Labels", "BMP"])
def test_count_and_bmp_result_shape_errors_are_isolated(monkeypatch, method):
    if method == "BMP":
        monkeypatch.setattr(multiclass.np, "quantile", lambda *args, **kwargs: np.ones((2, 4)))
    else:
        monkeypatch.setattr(multiclass, "_count_interval", lambda *args, **kwargs: np.ones((2, 4)))
    result = estimate(method, n_draws=5, rng=3)
    assert result.status != "ok"
    assert result.diagnostics["failure_reason"] == "ValueError: Method results must contain K components."
    assert np.isnan([result.estimate, result.ci_lower, result.ci_upper]).all()
