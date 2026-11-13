"""Simulation-law, paired-RNG, schema, and export contract checks."""

import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from calibration_benchmark import binary
from calibration_benchmark._result import BenchmarkResult
from calibration_benchmark.evaluation import summarize_sampler_diagnostics
from calibration_benchmark.simulation import (
    binary_reference_config,
    run_binary_benchmark,
    save_benchmark,
    simulate_binary,
)


SCENARIOS = {"reference": {"pi": 0.2, "f": 0.1, "t": 0.8}}


def study(**kwargs):
    options = dict(
        scenarios=SCENARIOS, n_target=100, n_calibration=200,
        methods=["classify_count", "labels", "ppi"], n_reps=3, seed=123,
    )
    options.update(kwargs)
    return run_binary_benchmark(**options)


def test_random_calibration_has_random_row_totals_and_correct_joint_law():
    rng = np.random.default_rng(83)
    draws = [simulate_binary(pi=.2, f=.1, t=.8, n_target=500, n_calibration=100, rng=rng) for _ in range(3000)]
    target_positive = np.array([draw["target_counts"][1] for draw in draws])
    counts = np.array([draw["calibration_counts"] for draw in draws])
    row_positive = counts[:, 1].sum(axis=1)
    assert np.all(counts.sum(axis=(1, 2)) == 100)
    assert np.all([draw["target_counts"].sum() == 500 for draw in draws])
    assert counts.dtype.kind in "iu"
    # A random calibration sample has Binomial(m, pi) class totals, not quotas.
    assert abs(row_positive.mean() - 20) < 4 * np.sqrt(16 / len(draws))
    assert 14 < row_positive.var(ddof=1) < 18
    np.testing.assert_allclose(counts.mean(axis=0) / 100, [[.72, .08], [.04, .16]], atol=.003)
    assert abs(target_positive.mean() / 500 - .24) < .002
    assert abs(np.corrcoef(target_positive, row_positive)[0, 1]) < .06


def test_seeded_generation_and_generator_advancement():
    kwargs = dict(pi=.3, f=.1, t=.9, n_target=40, n_calibration=30)
    first, second = simulate_binary(**kwargs, rng=12), simulate_binary(**kwargs, rng=12)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    rng = np.random.default_rng(12)
    advanced = [simulate_binary(**kwargs, rng=rng) for _ in range(2)]
    assert not np.array_equal(advanced[0]["calibration_counts"], advanced[1]["calibration_counts"])


@pytest.mark.parametrize("pi,f,t,expected", [(0, 0, 1, [[7, 0], [0, 0]]), (1, 0, 1, [[0, 0], [0, 7]])])
def test_boundary_generation(pi, f, t, expected):
    result = simulate_binary(pi=pi, f=f, t=t, n_target=9, n_calibration=7, rng=1)
    np.testing.assert_array_equal(result["calibration_counts"], expected)
    np.testing.assert_array_equal(result["target_counts"], [9 * (1 - pi), 9 * pi])


@pytest.mark.parametrize("name,value", [
    ("pi", -0.1), ("pi", np.nan), ("pi", True), ("pi", "0.2"),
    ("f", 1.1), ("t", np.inf), ("n_target", 0), ("n_target", 1.5),
    ("n_target", True), ("n_calibration", -1),
])
def test_generator_rejects_invalid_values(name, value):
    arguments = dict(pi=.2, f=.1, t=.8, n_target=100, n_calibration=50)
    arguments[name] = value
    with pytest.raises(ValueError, match=name):
        simulate_binary(**arguments)


@pytest.mark.parametrize("policy", [None, "auto", "omit", "fail"])
def test_benchmark_records_resolved_bootstrap_policy(policy):
    methods = ["constrained_bootstrap", "shrinkage_bootstrap"]
    options = {method: {"n_bootstrap": 20} for method in methods}
    if policy is not None:
        for values in options.values():
            values["bootstrap_invalid"] = policy
    result = study(methods=methods, method_options=options)
    expected = "min_80pct" if policy in (None, "auto") else policy
    for method in methods:
        assert result.config["method_options"][method]["bootstrap_invalid"] == expected
        assert options[method].get("bootstrap_invalid") == policy


def test_benchmark_schema_and_direct_fit_replay():
    result = study()
    assert isinstance(result, BenchmarkResult)
    assert len(result.replicates) == 9
    assert len(result.counts) == 3
    assert len(result.diagnostics) == 9
    assert result.counts.dataset_id.is_unique
    assert result.replicates.class_id.eq(1).all()
    assert result.replicates.groupby("dataset_id").data_seed.nunique().eq(1).all()
    for row in result.counts.itertuples():
        target = [row.target_0, row.target_1]
        calibration = [[row.calibration_00, row.calibration_01], [row.calibration_10, row.calibration_11]]
        assert sum(target) == row.n_target
        assert np.sum(calibration) == row.n_calibration
        recorded = result.replicates.query("dataset_id == @row.dataset_id and method == 'ppi'").iloc[0]
        replayed = binary.estimate_prevalence(target, calibration, method="ppi", rng=int(recorded.method_seed))
        assert recorded.estimate == replayed.estimate
        assert recorded.ci_lower == replayed.ci_lower
    assert result.config["calibration_design"] == "random"
    assert result.config["n_target"] == [100]
    assert set(result.config["software"]) == {"calibration_benchmark", "python", "numpy", "scipy", "pandas"}
    recorded_settings = json.loads(result.diagnostics.iloc[0].settings)
    assert recorded_settings["n_target"] == 100
    assert recorded_settings["n_calibration"] == 200
    assert recorded_settings["seed"] == int(result.diagnostics.iloc[0].method_seed)


def test_method_list_and_order_do_not_change_existing_fits():
    options = {"constrained_bootstrap": {"n_bootstrap": 40}}
    full = study(methods=["labels", "constrained_bootstrap", "ppi"], method_options=options)
    subset = study(methods=["constrained_bootstrap", "labels"], method_options=options)
    keys = ["dataset_id", "method"]
    expected = full.replicates[full.replicates.method.isin(subset.replicates.method)]
    assert_frame_equal(expected.sort_values(keys).reset_index(drop=True), subset.replicates.sort_values(keys).reset_index(drop=True))
    assert_frame_equal(full.counts, subset.counts)


def test_scenario_and_grid_order_do_not_change_datasets():
    scenarios = {**SCENARIOS, "second": {"pi": .4, "f": .2, "t": .7}}
    first = study(scenarios=scenarios, n_target=[100, 200], n_calibration=[50, 100])
    second = study(scenarios=dict(reversed(list(scenarios.items()))), n_target=[200, 100], n_calibration=[100, 50])
    for component, keys in [("counts", ["dataset_id"]), ("replicates", ["dataset_id", "method"])]:
        assert_frame_equal(getattr(first, component).sort_values(keys).reset_index(drop=True), getattr(second, component).sort_values(keys).reset_index(drop=True))
    assert len(first.counts) == 2 * 2 * 2 * 3


def test_bootstrap_methods_use_identical_resamples_when_shrinkage_zero():
    result = study(
        methods=["constrained_bootstrap", "shrinkage_bootstrap"],
        method_options={"constrained_bootstrap": {"n_bootstrap": 80}, "shrinkage_bootstrap": {"n_bootstrap": 80, "strength": 0}},
    )
    pairs = result.replicates.groupby("dataset_id")
    for _, rows in pairs:
        assert rows.method_seed.nunique() == 1
        assert rows.estimate.nunique() == 1
        assert rows.ci_lower.nunique() == 1
        assert rows.ci_upper.nunique() == 1


def test_recorded_failures_are_retained():
    result = study(scenarios={"absent": {"pi": 0, "f": .1, "t": .8}}, methods=["corrected_count", "labels"])
    corrected = result.replicates[result.replicates.method.eq("corrected_count")]
    assert len(corrected) == 3
    assert corrected.estimate.isna().all()
    assert corrected.status.eq("empty_calibration_class").all()


def test_nested_sampler_diagnostics_are_retained_and_exposed_for_summary():
    result = study(
        methods=["bayes_weak"], n_reps=1,
        method_options={"bayes_weak": {"iterations": 100, "burn_in": 50, "chains": 2, "bayes_backend": "gibbs"}},
    )
    row = result.diagnostics.iloc[0]
    parameters = json.loads(row.parameters)
    assert row.pi_rhat == parameters["pi"]["rhat"]
    assert row.f_ess_bulk == parameters["f"]["ess_bulk"]
    assert json.loads(row.settings)["iterations"] == 100
    summary = summarize_sampler_diagnostics(result).iloc[0]
    assert summary.pi_rhat_n_finite == 1
    assert summary.pi_rhat_mean == row.pi_rhat


def test_unexpected_estimation_errors_are_not_silenced(monkeypatch):
    import calibration_benchmark.simulation as simulation

    def error(*args, **kwargs):
        raise ArithmeticError("numerical bug")

    monkeypatch.setattr(simulation, "estimate_prevalence", error)
    with pytest.raises(ArithmeticError, match="numerical bug"):
        study()


@pytest.mark.parametrize("updates", [
    {"scenarios": {}}, {"scenarios": []}, {"scenarios": {"": dict(pi=.2, f=.1, t=.9)}},
    {"scenarios": {"a": dict(pi=.2, f=.1, t=.9, rho=.2)}},
    {"n_target": []}, {"n_target": [100, 100]}, {"n_target": "100"}, {"n_target": None},
    {"n_calibration": [False]}, {"n_reps": 0}, {"seed": -1}, {"seed": True},
    {"confidence_level": 0}, {"confidence_level": 1},
    {"methods": "labels"}, {"methods": None}, {"methods": []}, {"methods": ["not_a_method"]},
    {"methods": ["labels", "labels"]},
    {"method_options": []}, {"method_options": {"labels": []}},
    {"method_options": {"bayes_weak": {}}},
    {"method_options": {"labels": {"rng": 1}}},
    {"method_options": {"labels": {"misspelled": 1}}},
    {"method_options": {"labels": {"strength": np.nan}}},
    {"method_options": {"labels": {"component_prior": [1., np.inf]}}},
    {"n_target": 2**53},
])
def test_benchmark_rejects_invalid_configuration(updates):
    with pytest.raises(ValueError):
        study(**updates)


@pytest.mark.parametrize("seed", [True, "42", -1, 2.5])
def test_generator_rejects_invalid_rng_seeds(seed):
    with pytest.raises((ValueError, TypeError)):
        simulate_binary(pi=.2, f=.1, t=.8, n_target=100, n_calibration=50, rng=seed)


def test_reference_config_has_total_budgets_and_is_independent():
    full, quick = binary_reference_config("full"), binary_reference_config("quick")
    assert full["n_calibration"] == [500, 1000]
    assert full["n_target"] == [500, 5000]
    assert full["n_reps"] == 2000
    assert full["scenarios"]["R3"] == {"pi": .1, "f": .15, "t": .85}
    assert quick["n_reps"] < full["n_reps"]
    quick["scenarios"]["R1"]["pi"] = .99
    assert binary_reference_config()["scenarios"]["R1"]["pi"] == .5
    with pytest.raises(ValueError, match="mode"):
        binary_reference_config("unsupported")


def test_save_exports_roundtrip_and_overwrite_protection(tmp_path):
    result = study()
    summary = pd.DataFrame({"method": ["ppi"], "rmse": [.1]})
    result.config["extra"] = {"array": np.array([1, 2]), "scalar": np.float64(.2), "failed": np.nan, "path": tmp_path}
    output = tmp_path / "study"
    paths = save_benchmark(result, output, summary=summary)
    assert set(paths) == {"replicates", "counts", "diagnostics", "summary", "config"}
    assert len(pd.read_csv(paths["replicates"])) == len(result.replicates)
    assert_frame_equal(pd.read_csv(paths["summary"]), summary)
    saved_config = json.loads(paths["config"].read_text())
    assert saved_config["extra"] == {"array": [1, 2], "scalar": .2, "failed": None, "path": str(tmp_path)}
    original = {name: path.read_bytes() for name, path in paths.items()}
    with pytest.raises(FileExistsError):
        save_benchmark(result, output)
    assert original == {name: path.read_bytes() for name, path in paths.items()}
    save_benchmark(result, output, summary=summary, overwrite=True)
    assert not list(output.glob(".benchmark-*"))


def test_export_preserves_unrelated_files(tmp_path):
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep")
    save_benchmark(study(), tmp_path)
    assert unrelated.read_text() == "keep"


def test_export_refuses_broken_symlinks(tmp_path):
    destination = tmp_path / "replicates.csv"
    destination.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        save_benchmark(study(), tmp_path)
    assert destination.is_symlink()


def test_export_validation_and_serialization_failure_are_safe(tmp_path):
    result = study()
    with pytest.raises(TypeError):
        save_benchmark({}, tmp_path)
    with pytest.raises(TypeError):
        save_benchmark(result, tmp_path, summary=[])
    with pytest.raises(TypeError):
        save_benchmark(result, tmp_path, overwrite="yes")
    file = tmp_path / "file"
    file.write_text("original")
    with pytest.raises(NotADirectoryError):
        save_benchmark(result, file)
    result.config["invalid"] = object()
    with pytest.raises(TypeError):
        save_benchmark(result, tmp_path / "new")
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("backend", [{}, {"bayes_backend": "auto"}, {"bayes_backend": "stan"}])
def test_stan_benchmark_records_replayable_uint32_seeds(monkeypatch, tmp_path, backend):
    """The runner's normal 64-bit seeds must fit the optional Stan interface."""
    from calibration_benchmark import _stan
    from calibration_benchmark.simulation import _seed_for

    received = []

    def sample(V, C, **options):
        received.append(options["seed"])
        assert 0 < options["seed"] < 2**32
        return np.full((options["chains"], 4), .2), {"diagnostics_ok": True}

    monkeypatch.setattr(_stan, "_sample_stan_posterior", sample)
    spec = {"pi": .2, "f": .1, "t": .8}
    result = run_binary_benchmark(
        {"test": spec}, 50, 30, methods=["bayes_weak"], n_reps=2, seed=7,
        method_options={"bayes_weak": {**backend, "stan_directory": tmp_path}},
    )
    expected = [(_seed_for(7, "test", spec, 50, 30, rep, "bayes_weak") % 2**32) or 1
                for rep in range(2)]
    assert received == expected == result.replicates.method_seed.tolist()
    assert result.config["stan_seed_mapping"] == "nonzero uint32 remainder of the method seed"
