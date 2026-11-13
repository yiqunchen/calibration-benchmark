"""K-class figures use the same complete replications as the numerical summary."""
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from calibration_benchmark.multiclass import estimate_prevalence
from calibration_benchmark.multiclass_plotting import plot_multiclass_estimate, plot_multiclass_performance
from calibration_benchmark.multiclass_simulation import run_multiclass_benchmark, summarize_multiclass


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_estimate_preserves_input_order_and_quantiles_outside_point():
    fit = estimate_prevalence([5, 10, 15], method="classify_count")
    # Percentile intervals need not contain the point. Draw the actual endpoints.
    fit = replace(fit, ci_lower=(.2, np.nan, .4), ci_upper=(.3, np.nan, .6))
    fig = plot_multiclass_estimate(fit)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.collections[0].get_segments(),
                               [[[0, .2], [0, .3]], [[2, .4], [2, .6]]])
    np.testing.assert_allclose(ax.collections[1].get_offsets()[:, 1], fit.estimate)
    assert [label.get_text() for label in ax.get_xticklabels()] == ["0", "1", "2"]
    fig.canvas.draw()
    point_only = plot_multiclass_estimate(replace(fit, ci_lower=None, ci_upper=None), title="Example")
    assert len(point_only.axes[0].collections) == 1 and point_only.axes[0].get_title() == "Example"


@pytest.mark.parametrize("truth", ["target", "estimand"])
def test_replication_figure_matches_summary_and_recorded_level(tmp_path, monkeypatch, truth):
    monkeypatch.chdir(tmp_path)
    study = run_multiclass_benchmark(
        [.8, .2], [[.75, .25], [.1, .9]], calibration_prevalence=[.1, .9],
        n_target=30, n_calibration=20, n_reps=6, methods=["labels", "ppi"], seed=9,
        method_options={"labels": {"confidence_level": .9},
                        "ppi": {"confidence_level": .9, "n_bootstrap": 20}},
    )
    # One missing endpoint removes the whole replication from interval metrics only.
    study.replicates.loc[(study.replicates.rep == 0) & (study.replicates.class_id == 0), "ci_lower"] = np.nan
    summary = summarize_multiclass(study, truth=truth)
    assert (summary.valid_points == 6).all() and (summary.valid_intervals == 5).all()
    figure = plot_multiclass_performance(study, truth=truth, title="Label shift")
    for ax, metric in zip(figure.axes, ["l1_error", "coverage", "mean_width"]):
        means = [line.get_ydata()[0] for line in ax.lines if line.get_marker() == "D"]
        np.testing.assert_allclose(means, summary[metric])
    coverage = figure.axes[1]
    np.testing.assert_allclose(coverage.lines[-1].get_ydata(), [.9, .9])
    figure.canvas.draw()
    assert not list(tmp_path.iterdir())


def test_mixed_levels_and_point_only_methods():
    study = run_multiclass_benchmark(
        [.5, .5], [[1., 0.], [0., 1.]], n_target=10, n_calibration=8, n_reps=2,
        methods=["labels", "classify_count", "ppi"],
        method_options={"labels": {"confidence_level": .8}, "ppi": {"interval": None}},
    )
    figure = plot_multiclass_performance(study)
    coverage = figure.axes[1]
    assert [t.get_text() for t in coverage.texts] == ["n/a"]
    references = coverage.lines[-1]
    np.testing.assert_allclose(references.get_ydata()[:2], [.8, .95])
    figure.canvas.draw()
