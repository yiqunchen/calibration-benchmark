"""K=20 source inputs, class alignment, deterministic sampling and public workflow."""
import csv
import hashlib
from importlib.resources import files
import io
import json

import numpy as np
import pandas as pd
import pytest

from calibration_benchmark.multiclass import estimate_prevalence
from calibration_benchmark.multiclass_simulation import (
    K20_SAMPLE_SIZE_SETTINGS, _k20_matrix, k20_reference_metadata,
    k20_reference_scenarios, run_multiclass_benchmark, simulate_multiclass,
    summarize_multiclass,
)
from calibration_benchmark.simulation import save_benchmark


def matrix_bytes():
    return files("calibration_benchmark").joinpath("data", "k20", "va_k20_ml.csv").read_bytes()


def independent_projection(raw):
    """Bisection reference, independent of the package's sorted-threshold solver."""
    raw = np.atleast_2d(raw)
    low, high = raw.min(axis=1) - 1., raw.max(axis=1)
    for _ in range(70):
        threshold = (low + high) / 2.
        mass = np.maximum(raw - threshold[:, None], 0.).sum(axis=1)
        low = np.where(mass > 1., threshold, low)
        high = np.where(mass > 1., high, threshold)
    return np.maximum(raw - ((low + high) / 2.)[:, None], 0.)


def test_reference_inputs_and_metadata_are_independent():
    metadata = k20_reference_metadata()
    scenarios = k20_reference_scenarios()
    assert set(scenarios) == {"matched", "label_shift"}
    assert K20_SAMPLE_SIZE_SETTINGS == ((20000, 1000),)
    assert set(metadata) == {
        "schema_version", "matrix", "class_labels", "prevalence", "calibration_prevalence",
        "sample_size_settings", "source_settings", "usage_note", "source_seed_rule",
        "package_seed_rule",
    }
    assert metadata["matrix"]["sha256"] == hashlib.sha256(matrix_bytes()).hexdigest()
    assert len(metadata["class_labels"]) == 20
    assert metadata["class_labels"][0] == "Road traffic"
    assert metadata["class_labels"][-1] == "COPD/chronic respiratory"
    assert metadata["source_settings"]["matched"]["n_reps"] == 1000
    assert metadata["source_settings"]["label_shift"]["n_reps"] == 500
    assert metadata["source_seed_rule"] == metadata["package_seed_rule"]
    for settings in metadata["source_settings"].values():
        assert (settings["bootstrap_draws"], settings["ccc_minimum_usable"]) == (1500, 1200)
    matched, shift = scenarios["matched"], scenarios["label_shift"]
    assert "calibration_prevalence" not in matched
    np.testing.assert_array_equal(matched["prevalence"], shift["prevalence"])
    np.testing.assert_array_equal(matched["confusion"], shift["confusion"])
    np.testing.assert_allclose(matched["confusion"].sum(axis=1), 1., rtol=0, atol=1e-15)
    assert not np.array_equal(shift["calibration_prevalence"], shift["prevalence"])
    original = shift["confusion"].copy()
    matched["confusion"][:] = 0
    matched["prevalence"][:] = 0
    matched["reference_metadata"]["class_labels"][0] = "changed"
    metadata["source_settings"]["matched"]["n_reps"] = 1
    np.testing.assert_array_equal(shift["confusion"], original)
    np.testing.assert_array_equal(k20_reference_scenarios()["matched"]["confusion"], original)
    assert shift["reference_metadata"]["class_labels"][0] == "Road traffic"
    assert k20_reference_metadata()["source_settings"]["matched"]["n_reps"] == 1000


def test_matrix_alignment_is_by_label_and_corrupt_bytes_are_rejected():
    content = matrix_bytes()
    metadata = k20_reference_metadata()
    expected = _k20_matrix(content, metadata)
    # The source may put prediction columns in a different order to true classes.
    rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    permutation = [0] + list(range(20, 0, -1))
    stream = io.StringIO()
    csv.writer(stream).writerows([[row[i] for i in permutation] for row in rows])
    reordered = stream.getvalue().encode()
    metadata["matrix"]["sha256"] = hashlib.sha256(reordered).hexdigest()
    np.testing.assert_array_equal(_k20_matrix(reordered, metadata), expected)
    with pytest.raises(ValueError, match="checksum"):
        _k20_matrix(reordered + b"\n", metadata)
    rows[1][0] = "wrong class"
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    mislabeled = stream.getvalue().encode()
    metadata["matrix"]["sha256"] = hashlib.sha256(mislabeled).hexdigest()
    with pytest.raises(ValueError, match="class order"):
        _k20_matrix(mislabeled, metadata)


@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_source_seed_replay_and_projected_ppi(population):
    spec = k20_reference_scenarios()[population]
    n, m, rep, seed = 20000, 1000, 3, 2026
    # Reproduce the explicit reference rule, which includes K.
    children = np.random.SeedSequence([seed, 20, n, m, rep]).spawn(5)
    data_seed, bootstrap_seed = [int(s.generate_state(1, dtype=np.uint32)[0]) or 1
                                 for s in children[:2]]
    p, matrix = spec["prevalence"], spec["confusion"]
    rho = spec.get("calibration_prevalence", p)
    reference_rng = np.random.default_rng(data_seed)
    v_ref = reference_rng.multinomial(n, matrix.T @ p)
    c_ref = reference_rng.multinomial(m, (rho[:, None] * matrix).ravel()).reshape(20, 20)
    v, c = simulate_multiclass(p, matrix, n_target=n, n_calibration=m,
                               calibration_prevalence=spec.get("calibration_prevalence"),
                               rng=data_seed)
    np.testing.assert_array_equal(v, v_ref)
    np.testing.assert_array_equal(c, c_ref)
    draws = 24
    bootstrap_rng = np.random.default_rng(bootstrap_seed)
    vb = bootstrap_rng.multinomial(n, v / n, size=draws)
    cb = bootstrap_rng.multinomial(m, (c / m).ravel(), size=draws).reshape(draws, 20, 20)
    raw = v / n + (c.sum(axis=1) - c.sum(axis=0)) / m
    raw_bootstrap = vb / n + (cb.sum(axis=2) - cb.sum(axis=1)) / m
    expected = independent_projection(raw)[0]
    intervals = np.quantile(independent_projection(raw_bootstrap), [.025, .975], axis=0)
    fit = estimate_prevalence(v, c, population=population, method="ppi",
                              n_bootstrap=draws, rng=bootstrap_seed)
    np.testing.assert_allclose(fit.estimate, expected, rtol=0, atol=5e-16)
    np.testing.assert_allclose([fit.ci_lower, fit.ci_upper], intervals, rtol=0, atol=5e-16)
    assert all(fit.interval_available)


@pytest.mark.parametrize("population", ["matched", "label_shift"])
def test_public_workflow_preserves_class_labels_and_study_streams(population, tmp_path):
    spec = k20_reference_scenarios()[population]
    options = dict(n_target=20000, n_calibration=1000, n_reps=2, rep_start=7,
                   seed=2026, method_options={"ppi": {"n_bootstrap": 24}})
    study = run_multiclass_benchmark(**spec, methods=["labels", "ppi", "classify_count"],
                                     **options)
    single = run_multiclass_benchmark(**spec, methods=["ppi"], **options)
    pd.testing.assert_frame_equal(study.replicates.query("method == 'ppi'").reset_index(drop=True),
                                  single.replicates)
    assert study.config["K"] == 20
    assert study.config["population"] == population
    assert study.config["reference_metadata"]["scenario_key"] == population
    expected_seed = int(np.random.SeedSequence([2026, 20, 20000, 1000, 7]).spawn(5)[0]
                        .generate_state(1)[0]) or 1
    assert study.counts.iloc[0]["data"] == expected_seed
    assert study.config["seed_includes_k"] is True
    generic = run_multiclass_benchmark(**dict(spec, seed_includes_k=False), methods=["ppi"], **options)
    expected = np.random.SeedSequence([2026, 20000, 1000, 7]).spawn(5)[0]
    assert generic.counts.iloc[0]["data"] == int(expected.generate_state(1)[0])
    with pytest.raises(TypeError, match="seed_includes_k"):
        run_multiclass_benchmark(**dict(spec, seed_includes_k=1), methods=["ppi"], **options)
    spec["reference_metadata"]["class_labels"][0] = "changed"
    assert study.config["reference_metadata"]["class_labels"][0] == "Road traffic"
    summary = summarize_multiclass(study)
    assert set(summary.method) == {"labels", "ppi", "classify_count"}
    assert (summary.valid_points == 2).all()
    paths = save_benchmark(study, tmp_path / population, summary=summary)
    restored = json.loads(paths["config"].read_text())
    assert restored["reference_metadata"] == study.config["reference_metadata"]
    assert restored["method_options"] == options["method_options"]


@pytest.mark.parametrize("metadata", [[], {"value": {1, 2}}, {"value": float("nan")}])
def test_invalid_reference_metadata_fails_before_simulation(metadata):
    with pytest.raises(ValueError, match="JSON-serializable mapping"):
        run_multiclass_benchmark([.5, .5], np.eye(2), n_target=10, n_calibration=5,
                                 n_reps=1, methods=["labels"], reference_metadata=metadata)
