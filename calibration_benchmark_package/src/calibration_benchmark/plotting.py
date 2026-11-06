"""Small plotting helpers """

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["plot_metric", "plot_coverage_width", "render_repository_figures"]


def render_repository_figures(tables: dict[str, pd.DataFrame]) -> dict[str, "Figure"]:
    """Create the repository's binary figures from archived or recomputed tables.

    Return a dictionary mapping relative PNG filenames to Matplotlib figures;
    nothing is displayed or written. Save figures in any supported format and
    close them when finished. This function preserves global plotting settings.

    ``tables`` accepts any subset of these keys and their original CSV schemas:
    ``e3_summary`` (E3 bootstrap/asymptotic cell summary),
    ``representative_metrics`` (four representative conditions, E0--E7),
    ``representative_pairs`` (right-minus-left method comparisons),
    ``shrinkage_cells`` (E4/E7 cell metrics at lambda 5, 20, and 50),
    ``shrinkage_deltas`` (cell differences against lambda 20), and
    ``random_summary`` (random-calibration method metrics by scenario/condition).
    All six tables produce seventeen figures. Unknown table names, duplicate
    coordinates, and missing required cells raise errors instead of silently
    aggregating or dropping study settings.
    """
    from ._repository_plots import _render_repository_figures

    return _render_repository_figures(tables)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError("Plotting requires matplotlib; install calibration-benchmark[plot].") from error
    return plt


def _validate(summary: pd.DataFrame, columns: list[str]) -> None:
    if not isinstance(summary, pd.DataFrame):
        raise TypeError("summary must be a pandas DataFrame")
    missing = sorted(set(columns) - set(summary.columns))
    if missing:
        raise ValueError(f"missing summary columns: {missing}")
    if summary.empty:
        raise ValueError("summary must contain at least one row")


def _panels(summary: pd.DataFrame, facet: str | None):
    if facet is None:
        return [(None, summary)]
    return list(summary.groupby(facet, sort=False, dropna=False, observed=True))


def plot_metric(
    summary: pd.DataFrame,
    metric: str = "rmse",
    *,
    x: str = "n_calibration",
    hue: str = "method",
    facet: str | None = None,
    title: str | None = None,
) -> "Figure":
    """Plot a summary metric by sample size and return a Matplotlib figure.

    One curve is drawn per ``hue`` value in each optional facet. There must be
    at most one row per (facet, hue, x) combination: filter other experimental
    settings first, or facet them, rather than silently averaging study cells.
    Nonfinite metric values appear as gaps. Figures are not shown or saved.
    """
    columns = [metric, x, hue] + ([facet] if facet else [])
    _validate(summary, columns)
    keys = [hue, x] + ([facet] if facet else [])
    if summary.duplicated(keys).any():
        raise ValueError("multiple summary rows share a plotting coordinate; filter other settings or use facet")
    try:
        pd.to_numeric(summary[metric], errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{metric} must be numeric") from error
    plt = _pyplot()
    panels = _panels(summary, facet)
    figure, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), squeeze=False, layout="constrained")
    labels = list(pd.unique(summary[hue]))
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    for ax, (panel, frame) in zip(axes[0], panels):
        for label, rows in frame.groupby(hue, sort=False, dropna=False, observed=True):
            rows = rows.sort_values(x, kind="stable")
            values = pd.to_numeric(rows[metric]).to_numpy(dtype=float, na_value=np.nan, copy=True)
            values[~np.isfinite(values)] = np.nan
            ax.plot(rows[x], values, marker="o", label=str(label), color=colors[label])
        ax.set(xlabel=x.replace("_", " "), ylabel=metric.replace("_", " "))
        if facet:
            ax.set_title(f"{facet}: {panel}")
        ax.grid(alpha=0.2)
        ax.legend()
    if title:
        figure.suptitle(title)
    return figure


def plot_coverage_width(
    summary: pd.DataFrame,
    *,
    hue: str = "method",
    facet: str | None = None,
    coverage: str = "coverage_conditional",
    width: str = "mean_width",
    nominal: float | None = None,
    title: str | None = None,
) -> "Figure":
    """Plot interval coverage against width and return a Matplotlib figure.

    Coverage is conditional on an available interval by default. Set
    ``coverage='coverage_unconditional'`` to count failed requested intervals
    as misses. Inspect failure rates alongside this figure. ``nominal=None``
    uses the unique recorded confidence level, or 0.95 if none was recorded.
    Multiple recorded levels require an explicit nominal reference line.
    """
    columns = [coverage, width, hue] + ([facet] if facet else [])
    _validate(summary, columns)
    if nominal is None:
        levels = summary["confidence_level"].dropna().unique() if "confidence_level" in summary else []
        if len(levels) > 1:
            raise ValueError("multiple confidence levels: filter the summary or set nominal explicitly")
        nominal = float(levels[0]) if len(levels) else 0.95
    if isinstance(nominal, (bool, np.bool_)) or not np.isscalar(nominal):
        raise ValueError("nominal must be a finite probability strictly between 0 and 1")
    try:
        nominal = float(nominal)
    except (TypeError, ValueError) as error:
        raise ValueError("nominal must be a finite probability strictly between 0 and 1") from error
    if not np.isfinite(nominal) or not 0 < nominal < 1:
        raise ValueError("nominal must be a finite probability strictly between 0 and 1")
    for name in (coverage, width):
        try:
            pd.to_numeric(summary[name], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be numeric") from error
    plt = _pyplot()
    panels = _panels(summary, facet)
    figure, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), squeeze=False, layout="constrained")
    labels = list(pd.unique(summary[hue]))
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    for ax, (panel, frame) in zip(axes[0], panels):
        for label, rows in frame.groupby(hue, sort=False, dropna=False, observed=True):
            widths = pd.to_numeric(rows[width]).to_numpy(dtype=float, na_value=np.nan)
            coverages = pd.to_numeric(rows[coverage]).to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(widths) & np.isfinite(coverages)
            ax.scatter(widths[finite], coverages[finite], label=str(label), color=colors[label])
        ax.axhline(nominal, linestyle="--", color="0.45", label=f"nominal {nominal:g}")
        ax.set(xlabel=width.replace("_", " "), ylabel=coverage.replace("_", " "))
        if facet:
            ax.set_title(f"{facet}: {panel}")
        ax.grid(alpha=0.2)
        ax.legend()
    if title:
        figure.suptitle(title)
    return figure
