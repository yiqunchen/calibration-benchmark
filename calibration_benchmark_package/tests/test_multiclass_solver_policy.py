"""Solver choices are explicit in the direct and benchmark interfaces."""
import numpy as np
import pytest

from calibration_benchmark import _multiclass_newton, multiclass
from calibration_benchmark.multiclass_simulation import (
    k20_reference_scenarios, run_multiclass_benchmark,
)


@pytest.mark.parametrize("k", [2, 5, 20])
def test_matched_mle_is_closed_form_for_point_and_bootstrap(k, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Matched MLE should not start a label-shift optimizer")

    monkeypatch.setattr(multiclass, "mle_estimate", unexpected)
    monkeypatch.setattr(_multiclass_newton, "mle_estimate_many", unexpected)
    target = np.arange(1, k + 1) * 10
    calibration = 100 * np.eye(k, dtype=int)
    fit = multiclass.estimate_prevalence(target, calibration, method="mle", n_bootstrap=6, rng=51)
    assert fit.status == "ok"
    assert fit.diagnostics["draws_usable"] == 6
    assert "mle_solver" not in fit.settings
    np.testing.assert_allclose(fit.estimate, (target + 100) / (target.sum() + 100 * k))


@pytest.mark.parametrize("k", [2, 5, 20])
def test_label_shift_mle_defaults_to_slsqp_for_point_and_bootstrap(k, monkeypatch):
    calls = []

    def solve(target, calibration, initial_fit=None, *, alternating=False):
        calls.append((initial_fit is not None, alternating))
        return target / target.sum(), np.eye(k)

    monkeypatch.setattr(multiclass, "mle_estimate", solve)
    fit = multiclass.estimate_prevalence(
        np.full(k, 30), np.eye(k), method="mle", population="label_shift",
        n_bootstrap=6, rng=17,
    )
    assert fit.status == "ok" and fit.settings["mle_solver"] == "slsqp"
    assert calls == [(False, False)] + [(True, False)] * 6
    if k != 20:
        with pytest.raises(ValueError, match="20-class"):
            multiclass.estimate_prevalence(np.ones(k), np.eye(k), method="mle",
                                           population="label_shift", mle_solver="newton")


def test_k20_preset_changes_solver_only_on_request(monkeypatch):
    calls = []

    def solve(target, calibration, *args, **kwargs):
        calls.append(("slsqp", 1))
        return target / target.sum(), np.eye(20)

    def batch(targets, calibrations):
        calls.append(("newton", len(targets)))
        return [(v / v.sum(), np.eye(20)) for v in targets]

    monkeypatch.setattr(multiclass, "mle_estimate", solve)
    monkeypatch.setattr(_multiclass_newton, "mle_estimate_many", batch)
    case = k20_reference_scenarios()["label_shift"]
    for options, expected in [
        ({}, [("slsqp", 1)] * 5),
        ({"mle_solver": "newton"}, [("newton", 1), ("newton", 4)]),
    ]:
        calls.clear()
        result = run_multiclass_benchmark(
            **case, n_target=20000, n_calibration=1000, n_reps=1, methods=["mle"],
            method_options={"mle": {"n_bootstrap": 4, **options}},
        )
        assert calls == expected
        assert result.diagnostics.status.tolist() == ["ok"]
        assert result.diagnostics.draws_usable.tolist() == [4]
