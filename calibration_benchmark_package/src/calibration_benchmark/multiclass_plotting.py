"""Figures for K-class estimates and simulation replicates."""
from __future__ import annotations

from textwrap import fill
from typing import TYPE_CHECKING

import numpy as np

from ._result import BenchmarkResult, MulticlassResult
from .multiclass_simulation import multiclass_replication_metrics
from .plotting import _pyplot

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["plot_multiclass_estimate", "plot_multiclass_performance"]

_LABELS = {
    "classify_count": "Classify and count", "labels": "Calibration proportions",
    "ppi": "Projected PPI", "constrained_bootstrap": "GAC",
    "shrinkage_bootstrap": "GAC with shrinkage", "moment_propagation": "GAC with posterior propagation",
    "mle": "MLE", "bayes_weak": "Bayesian", "bayes_shrinkage": "Bayesian with shrinkage",
}


def plot_multiclass_estimate(fit: MulticlassResult, *, title: str | None = None) -> Figure:
    """Show point estimates and available marginal intervals in input class order."""
    plt = _pyplot()
    figure, ax = plt.subplots(figsize=(max(5, .4 * len(fit.classes)), 3.6), layout="constrained")
    positions = np.arange(len(fit.classes))
    if fit.ci_lower is not None:
        low, high = np.asarray(fit.ci_lower), np.asarray(fit.ci_upper)
        valid = np.asarray(fit.interval_available)
        if valid.any():
            # The bootstrap quantiles can both lie on the same side of the point estimate.
            ax.vlines(positions[valid], low[valid], high[valid], color="C0", linewidth=2,
                      label=f"{100 * fit.confidence_level:g}% marginal interval")
    ax.scatter(positions, fit.estimate, color="C0", label="Point estimate", zorder=3)
    ax.set_xticks(positions, fit.classes)
    ax.set(xlabel="Class", ylabel=fit.estimand.replace("_", " ").capitalize())
    ax.set_title(title if title is not None else _LABELS[fit.method])
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    return figure


def plot_multiclass_performance(study: BenchmarkResult, *, truth: str = "target",
                                title: str | None = None) -> Figure:
    """Compare methods within one study cell, using the K=5 replication metrics.

    Boxes show quartiles with 5th and 95th percentile whiskers. Diamonds mark
    means. Coverage is the mean fraction of classes covered per replication.
    Point and interval panels each use their own set of complete replications.
    """
    metrics = multiclass_replication_metrics(study, truth=truth)
    methods = list(metrics["method"].unique())
    plt = _pyplot()
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(max(6, 1.4 * len(methods)), 7),
                                layout="constrained")
    for ax, column, label in zip(axes, ("l1_error", "coverage", "mean_width"),
                                 ("L1 error", "Marginal coverage", "Mean interval width")):
        minima = []
        for position, (_, rows) in enumerate(metrics.groupby("method", sort=False)):
            values = rows[column].dropna().to_numpy()
            if not len(values):
                ax.text(position, .04, "n/a", ha="center", transform=ax.get_xaxis_transform())
                continue
            minima.append(values.min())
            if column != "coverage":
                # Use the paper's empirical quantiles, including for small simulations.
                low, q1, median, q3, high = np.quantile(values, [.05, .25, .5, .75, .95])
                ax.bxp([dict(whislo=low, q1=q1, med=median, q3=q3, whishi=high)],
                       positions=[position], widths=.42, manage_ticks=False, showfliers=False,
                       patch_artist=True, boxprops={"facecolor": "#DAE8F2"})
            ax.plot(position, values.mean(), "D", color="#176087", markersize=5)
        if column == "l1_error" and minima and min(minima) > 0:
            ax.set_yscale("log")
        if column == "coverage":
            ax.set_ylim(-.04, 1.04)
            complete = metrics[metrics["interval_available"]]
            levels = complete.groupby("method", sort=False)["confidence_level"].first().dropna()
            if len(levels) and levels.nunique() == 1:
                ax.axhline(levels.iloc[0], color=".4", linestyle="--", label="Nominal coverage")
                ax.legend(loc="lower right")
            elif len(levels):
                ax.plot([methods.index(name) for name in levels.index], levels, "_", color=".4",
                        markersize=14, label="Nominal coverage")
                ax.legend(loc="lower right")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
    axes[-1].set_xticks(np.arange(len(methods)), [fill(_LABELS[name], width=13) for name in methods])
    axes[-1].set_xlim(-.6, len(methods) - .4)
    if title:
        figure.suptitle(title)
    return figure
