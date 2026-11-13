"""K=5 scenario construction, paired simulation, and replication-level metrics."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from calibration_benchmark import multiclass_simulation
from calibration_benchmark.multiclass_simulation import (
    K5_SAMPLE_SIZE_SETTINGS, k5_reference_scenarios, multiclass_replication_metrics,
    run_multiclass_benchmark, summarize_multiclass,
)


def test_k5_paper_design_is_complete_and_each_scenario_can_be_modified_independently():
    scenarios = k5_reference_scenarios()
    assert len(scenarios) == 10 and len(K5_SAMPLE_SIZE_SETTINGS) == 5
    assert {key for key, case in scenarios.items() if "calibration_prevalence" not in case} == {
        "balanced_good", "skewed_good", "sparse_good", "skewed_weak", "sparse_weak",
        "skewed_asymmetric", "sparse_asymmetric",
    }
    for classifier in ("good", "weak", "asymmetric"):
        shifted = scenarios[f"sparse_and_skewed_{classifier}"]
        matched = scenarios[f"sparse_{classifier}"]
        np.testing.assert_array_equal(shifted["confusion"], matched["confusion"])
        np.testing.assert_array_equal(shifted["prevalence"], matched["prevalence"])
        np.testing.assert_array_equal(shifted["calibration_prevalence"], [.5, .2, .15, .1, .05])
        assert not np.shares_memory(shifted["confusion"], matched["confusion"])
    scenarios["balanced_good"]["confusion"][:] = 0
    assert k5_reference_scenarios()["balanced_good"]["confusion"][0, 0] == .85


@pytest.mark.parametrize("scenario", ["skewed_good", "sparse_and_skewed_asymmetric"])
def test_preset_replays_k5_count_generation_and_shared_ppi_stream(scenario):
    spec = k5_reference_scenarios()[scenario]
    opts = {"ppi": {"n_bootstrap": 12, "confidence_level": .8}}
    common = dict(n_target=500, n_calibration=100, n_reps=2, rep_start=3, method_options=opts)
    study = run_multiclass_benchmark(**spec, methods=["classify_count", "ppi"], **common)
    single = run_multiclass_benchmark(**spec, methods=["ppi"], **common)
    fits = study.replicates.query("method == 'ppi'").reset_index(drop=True)
    pd.testing.assert_frame_equal(fits, single.replicates)
    assert set(fits["confidence_level"]) == {.8}
    assert set(fits["interval_kind"]) == {"percentile"}
    for table in (study.replicates, study.counts, study.diagnostics):
        assert set(table.scenario) == {scenario}
    row = study.counts.iloc[0]
    # Replay the paper's two independent multinomial draws from its first stream.
    data_seed = np.random.SeedSequence([2026, 500, 100, 3]).spawn(5)[0].generate_state(1)[0]
    rng = np.random.default_rng(data_seed)
    rho = spec.get("calibration_prevalence", spec["prevalence"])
    np.testing.assert_array_equal(row.target_counts, rng.multinomial(500, spec["confusion"].T @ spec["prevalence"]))
    np.testing.assert_array_equal(row.calibration_counts,
                                  rng.multinomial(100, (rho[:, None] * spec["confusion"]).ravel()).reshape(5, 5))


def test_replication_metrics_keep_distinct_point_and_interval_denominators():
    spec = k5_reference_scenarios()["sparse_and_skewed_weak"]
    study = run_multiclass_benchmark(**spec, methods=["labels"], n_target=100, n_calibration=100,
                                     n_reps=3, method_options={"labels": {"confidence_level": .9}})
    rows = study.replicates.copy()
    rows["estimate"] = rows["rho_true"]
    rows["ci_lower"], rows["ci_upper"] = 0., 1.
    rows.loc[(rows.rep == 0) & (rows.class_id == 0), "ci_lower"] = np.nan
    rows.loc[(rows.rep == 1) & (rows.class_id == 0), "estimate"] = np.nan
    rows.loc[(rows.rep == 2) & (rows.class_id == 0), "ci_upper"] = .1
    study = replace(study, replicates=rows.sample(frac=1., random_state=5))

    metrics = multiclass_replication_metrics(study, truth="estimand")
    assert metrics.rep.tolist() == [0, 1, 2]
    assert set(metrics.truth) == {"rho_true"}
    np.testing.assert_allclose(metrics.l1_error, [0, np.nan, 0], equal_nan=True)
    np.testing.assert_allclose(metrics.coverage, [np.nan, 1, .8], equal_nan=True)
    np.testing.assert_allclose(metrics.mean_width, [np.nan, 1, .82], equal_nan=True)
    summary = summarize_multiclass(study, truth="estimand").iloc[0]
    assert summary.valid_points == summary.valid_intervals == 2
    assert summary.vector_rmse == 0
    assert summary.coverage == pytest.approx(.9)
    assert summary.coverage_mcse == pytest.approx(.1)
    assert summarize_multiclass(study).iloc[0].l1_error == pytest.approx(.6)

    # A saved availability flag can also exclude finite, ordered bounds.
    rows.loc[(rows.rep == 2) & (rows.class_id == 2), "interval_available"] = False
    assert summarize_multiclass(replace(study, replicates=rows)).iloc[0].valid_intervals == 1
    legacy = replace(study, replicates=rows.drop(columns=["confidence_level", "interval_kind",
                                                         "interval_available"]))
    metrics = multiclass_replication_metrics(legacy)
    assert set(metrics.confidence_level) == {.9} and metrics.interval_available.sum() == 2


def test_bootstrap_batch_failure_is_shared_and_other_methods_keep_their_results(monkeypatch):
    methods = ["constrained_bootstrap", "ppi", "mle", "shrinkage_bootstrap", "labels",
               "classify_count", "moment_propagation"]
    # Once a common set of paired resamples fails, every method using it keeps
    # its original-data estimate and records the same cause on each class row.
    original = multiclass_simulation._paired_bootstrap_draws
    attempted = []

    def resample(target, calibration, count, rng):
        attempted.append(count)
        if count == 10 and len(attempted) == 1:
            raise OSError("sampling interrupted")
        return original(target, calibration, count, rng)

    monkeypatch.setattr(multiclass_simulation, "_paired_bootstrap_draws", resample)
    study = run_multiclass_benchmark(
        **k5_reference_scenarios()["balanced_good"], methods=methods, n_target=500, n_calibration=500,
        n_reps=1, method_options={**{method: {"n_bootstrap": 10} for method in methods[:3]},
                                  "shrinkage_bootstrap": {"n_bootstrap": 12},
                                  "moment_propagation": {"n_draws": 10}},
    )
    assert attempted == [10, 12]
    failed = study.replicates.method.isin(methods[:3])
    assert study.replicates.point_available.all()
    assert not study.replicates.loc[failed, "interval_available"].any()
    assert study.replicates.loc[~failed, "interval_available"].all()
    assert set(study.replicates.loc[failed, "failure_reason"]) == {
        "Bootstrap resampling: OSError: sampling interrupted"
    }
    assert set(study.replicates.loc[~failed, "failure_reason"]) == {""}


def test_stan_warnings_are_reported_once_per_fit_and_remain_in_diagnostics(monkeypatch, capsys):
    from calibration_benchmark import _multiclass_stan
    expected_reason = "Stan Bayes: RuntimeError: sampler unavailable"
    warning = "Sampling diagnostics unavailable: AttributeError: missing counter"

    def failed_sample(target, calibration, eta, population, probs, seed, settings, directory, *, source_label):
        assert source_label == "Bayes"
        missing = np.full(len(target), np.nan)
        diag = dict(draws_requested=4, draws_usable=0, failure_reason=expected_reason,
                    warnings=(warning,))
        return missing, missing, missing, "sampler_failure", diag

    monkeypatch.setattr(_multiclass_stan, "sample", failed_sample)
    study = run_multiclass_benchmark(
        **k5_reference_scenarios()["balanced_good"], methods=["bayes_weak", "labels"],
        n_target=500, n_calibration=100, n_reps=2,
    )
    assert capsys.readouterr().err.splitlines() == [
        f"Stan warning: balanced_good, N=500, m=100, rep={rep}, Bayes: {warning}" for rep in range(2)
    ]
    bayes = study.replicates.query("method == 'bayes_weak'")
    assert not bayes.point_available.any() and not bayes.interval_available.any()
    assert set(bayes.failure_reason) == {expected_reason}
    assert study.replicates.query("method == 'labels'").interval_available.all()
    assert study.diagnostics.query("method == 'bayes_weak'").warnings.tolist() == [(warning,)] * 2


def test_invalid_bootstrap_setting_stops_study_without_becoming_a_fit_failure():
    with pytest.raises(ValueError, match="n_bootstrap"):
        run_multiclass_benchmark(
            **k5_reference_scenarios()["skewed_good"], n_target=500, n_calibration=500, n_reps=1,
            methods=["ppi"], method_options={"ppi": {"n_bootstrap": 0}},
        )
