"""Re-render archived research figures from their numeric tables.

These private helpers do not simulate, show, or save anything. The archived B
experiments used class-stratified calibration and are historical comparisons;
rendering them does not enable that sampling design in the package estimators.
The four representative-cell panels are reconstructed from the original PNG
layout because their generating source was not included in the repository.
The E3, trade-off, pairwise, and shrinkage layouts follow the notebook code.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .plotting import _pyplot

if TYPE_CHECKING:
    from matplotlib.figure import Figure


_SCENARIOS = ("B1", "B2", "B3", "B4")
_METHODS = ("E0", "E1/E2", "E3", "E4", "E5", "E6", "E7")
_CONDITIONS = (
    ("Sufficient", 5000, 200, "S"),
    ("Calibration-limited", 5000, 100, "C"),
    ("Target-limited", 500, 200, "T"),
    ("Middle", 1500, 150, "M"),
)
_COMPARISONS = (
    "E1/E2 vs E3", "E3 vs E4", "E4 vs E7",
    "E6 vs E7", "E5 vs E6", "E3 vs E6",
)
_DELTA_COLUMNS = (
    "delta_rmse_vs_lambda20", "delta_coverage_vs_lambda20",
    "delta_abs_bias_vs_lambda20", "delta_mean_width_vs_lambda20",
)


def _checked(table, name, coordinates, numeric):
    """Copy, validate, and index without changing the caller's saved data."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = sorted(set(coordinates + numeric) - set(table.columns))
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")
    if table.empty:
        raise ValueError(f"{name} must contain rows")
    if table.duplicated(coordinates).any():
        raise ValueError(f"{name} has duplicate plotting coordinates: {coordinates}")
    if table[coordinates].isna().any().any():
        raise ValueError(f"{name} has missing plotting coordinates")
    result = table.copy()
    for column in numeric:
        try:
            result[column] = pd.to_numeric(result[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name}.{column} must be numeric") from error
        if np.isinf(result[column].to_numpy(dtype=float)).any():
            raise ValueError(f"{name}.{column} cannot contain infinite values")
    return result.set_index(coordinates)


def _matrix(indexed, keys, metric, name):
    """Require every requested cell; NaN metrics remain visible as blank cells."""
    flat = [key for row in keys for key in row]
    absent = [key for key in flat if key not in indexed.index]
    if absent:
        raise ValueError(f"{name} is missing plotting coordinates: {absent[:3]}")
    return np.array([[indexed.loc[key, metric] for key in row] for row in keys], dtype=float)


def _bound(values):
    finite = np.abs(values[np.isfinite(values)])
    # Equal-to-reference matrices are legitimate; TwoSlopeNorm needs a range.
    return max(float(finite.max()), np.finfo(float).eps) if finite.size else 1.0


def _label_color(image, value):
    """Choose black or white from the cell's actual displayed color."""
    if not np.isfinite(value):
        return "black"
    rgb = np.asarray(image.cmap(image.norm(value))[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = float(linear @ np.array([.2126, .7152, .0722]))
    # This threshold selects the larger contrast ratio of white versus black.
    return "black" if luminance >= np.sqrt(1.05 * .05) - .05 else "white"


def _annotate(ax, values, *, signed=False, precision=4, contrast=False, image=None):
    bound = _bound(values)
    for row, column in np.ndindex(values.shape):
        value = values[row, column]
        label = (format(value, f"{'+' if signed else ''}.{precision}f")
                 if np.isfinite(value) else "--")
        color = (_label_color(image, value) if image is not None else
                 "white" if contrast and np.isfinite(value) and abs(value) > .55 * bound else "black")
        ax.text(column, row, label, ha="center", va="center", fontsize=8, color=color)


def _grid(ax, row_labels, column_labels):
    ax.set_xticks(np.arange(len(column_labels)), column_labels, fontsize=9)
    ax.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=9)
    ax.set_xticks(np.arange(-.5, len(column_labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="both", length=0)


def _e3_figures(table):
    plt = _pyplot()
    methods = ("E3 bootstrap CI", "E3 asymptotic CI")
    data = _checked(table, "e3_summary", ["scenario", "ncal", "method", "N"],
                    ["coverage", "mean_width", "reps", "N", "ncal"])
    sizes = sorted(table["N"].unique())
    calibrations = sorted(table["ncal"].unique())
    if any(value <= 0 for value in sizes + calibrations) or (table["reps"] <= 0).any():
        raise ValueError("e3_summary sample sizes and reps must be positive")
    styles = ({"color": "#0072B2", "marker": "o", "linestyle": "-"},
              {"color": "#D55E00", "marker": "s", "linestyle": "--"})
    figures = {}
    for metric, ylabel, suffix in (("coverage", "Coverage", "coverage"),
                                   ("mean_width", "Mean CI width", "width")):
        name = f"e3_bootstrap_asymptotic_mc_{suffix}"
        figure, axes = plt.subplots(4, len(calibrations), figsize=(13, 9.5),
                                   sharex=True, squeeze=False)
        figures[f"{name}.png"] = figure
        for i, scenario in enumerate(_SCENARIOS):
            for j, calibration in enumerate(calibrations):
                ax = axes[i, j]
                keys = [[(scenario, calibration, method, size) for size in sizes]
                        for method in methods]
                values = _matrix(data, keys, metric, "e3_summary")
                if metric == "coverage":
                    reps = _matrix(data, keys, "reps", "e3_summary")
                    if not np.isfinite(reps).all() or not np.all(reps == reps[0, 0]):
                        raise ValueError("e3_summary coverage band requires equal finite reps per panel")
                    mcse = np.sqrt(.95 * .05 / reps[0, 0])
                    ax.axhspan(.95 - 1.959963984540054 * mcse,
                               .95 + 1.959963984540054 * mcse, color=".9", zorder=0)
                    ax.axhline(.95, color=".45", linewidth=1, linestyle=":")
                    ax.set_ylim(.80, 1.01)
                for method, values_row, style in zip(methods, values, styles):
                    ax.plot(sizes, values_row, label=method, **style)
                ax.set_xscale("log")
                ax.set_xticks(sizes, [str(size) for size in sizes])
                if i == 0:
                    ax.set_title(f"ncal={calibration}")
                if j == 0:
                    ax.set_ylabel(f"{scenario}\n{ylabel}")
                ax.grid(alpha=.22, linewidth=.6)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .015),
                      ncol=2, frameon=False)
        figure.supxlabel("Target sample size N", y=.075)
        figure.suptitle(name.replace("_", " "), y=.995)
        figure.tight_layout(rect=[0, .12, 1, .97])
    return figures


def _representative_figures(table):
    from matplotlib.colors import TwoSlopeNorm

    plt = _pyplot()
    metrics = ["bias", "rmse", "coverage", "mean_width"]
    data = _checked(table, "representative_metrics", ["scenario", "condition", "method"],
                    metrics + ["N", "ncal", "rows"])
    figures = {}
    columns = [f"{name}\nN={size}, ncal={calibration}"
               for name, size, calibration, _ in _CONDITIONS]
    for scenario in _SCENARIOS:
        keys = [[(scenario, condition, method) for condition, *_ in _CONDITIONS]
                for method in _METHODS]
        # Sample-size labels are part of the scientific result, not cosmetic.
        expected_sizes = np.tile([row[1] for row in _CONDITIONS], (len(_METHODS), 1))
        expected_cal = np.tile([row[2] for row in _CONDITIONS], (len(_METHODS), 1))
        if (not np.array_equal(_matrix(data, keys, "N", "representative_metrics"), expected_sizes)
                or not np.array_equal(_matrix(data, keys, "ncal", "representative_metrics"), expected_cal)):
            raise ValueError("representative_metrics has unexpected condition sample sizes")
        reps = _matrix(data, keys, "rows", "representative_metrics")
        if not np.isfinite(reps).all() or (reps <= 0).any():
            raise ValueError("representative_metrics rows must be finite and positive")
        figure, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
        figures[f"prevalence_binary_e0_e7_cimh_v2/representative_cell_metrics_{scenario}.png"] = figure
        specifications = (
            ("bias", "Bias", "coolwarm", "Bias"),
            ("rmse", "RMSE", "Blues", "RMSE"),
            ("coverage", "Coverage (down / in / up relative to MC band)", "PiYG", "Coverage"),
            ("mean_width", "Mean interval width", "YlOrBr", "Width"),
        )
        for ax, (metric, title, cmap, colorbar) in zip(axes.ravel(), specifications):
            values = _matrix(data, keys, metric, "representative_metrics")
            if metric == "bias":
                norm = TwoSlopeNorm(vmin=-_bound(values), vcenter=0, vmax=_bound(values))
                image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
            elif metric == "coverage":
                # Reconstruct the archived diverging scale with half-point
                # padding and keep the nominal coverage at its center.
                finite = values[np.isfinite(values)]
                low = min(float(finite.min()) - .005, .945) if finite.size else .945
                high = max(float(finite.max()) + .005, .955) if finite.size else .955
                norm = TwoSlopeNorm(vmin=low, vcenter=.95, vmax=high)
                image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
            else:
                image = ax.imshow(values, cmap=cmap, vmin=0, vmax=_bound(values), aspect="auto")
            _grid(ax, _METHODS, columns)
            ax.set_title(title)
            if metric == "coverage":
                for row, column in np.ndindex(values.shape):
                    value = values[row, column]
                    radius = 1.959963984540054 * np.sqrt(.95 * .05 / reps[row, column])
                    category = "down" if value < .95 - radius else "up" if value > .95 + radius else "in"
                    label = f"{value:.3f} {category}" if np.isfinite(value) else "--"
                    ax.text(column, row, label, ha="center", va="center", fontsize=8,
                            color=_label_color(image, value))
            else:
                _annotate(ax, values, signed=metric == "bias", image=image)
            figure.colorbar(image, ax=ax, shrink=.82, pad=.04, label=colorbar)
        figure.suptitle(f"{scenario}: cell-specific performance in four representative conditions", fontsize=16)
    return figures


def _tradeoff_figure(table):
    plt = _pyplot()
    selected = table.loc[(table["N"] == 5000) & (table["ncal"] == 200)]
    data = _checked(selected, "representative_metrics", ["scenario", "method"],
                    ["coverage", "mean_width"])
    offsets = {
        "B1": ((5, -11), (5, 5), (5, 5), (5, 7), (5, -12), (5, 5)),
        "B2": ((5, 6), (-24, 9), (5, -10), (5, -11), (5, 8), (5, 5)),
        "B3": ((5, 5), (-20, -12), (5, 5), (5, 8), (5, -12), (5, 5)),
        "B4": ((5, 5), (5, 7), (5, 5), (5, -12), (5, 5), (5, 5)),
    }
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)
    for ax, scenario in zip(axes.ravel(), _SCENARIOS):
        keys = [[(scenario, method) for method in _METHODS[1:]]]
        coverage = _matrix(data, keys, "coverage", "representative_metrics")[0]
        width = _matrix(data, keys, "mean_width", "representative_metrics")[0]
        ax.axvspan(.9404, .9596, color=".90")
        ax.axvline(.95, color=".35", linewidth=1, linestyle="--")
        for i, (method, x, y) in enumerate(zip(_METHODS[1:], coverage, width)):
            ax.scatter(x, y, s=48, color=plt.get_cmap("tab10").colors[i], zorder=3)
            ax.annotate(method, (x, y), xytext=offsets[scenario][i], textcoords="offset points", fontsize=9)
        ax.set(title=scenario, xlabel="Empirical coverage", ylabel="Mean interval width")
        ax.margins(x=.12, y=.10)
        ax.grid(alpha=.20)
    figure.suptitle("Coverage--width trade-off by scenario\nN=5000, ncal=200", fontsize=13)
    return figure


def _pairwise_figure(table):
    from matplotlib.colors import TwoSlopeNorm

    plt = _pyplot()
    data = _checked(table, "representative_pairs", ["scenario", "N", "ncal", "comparison"],
                    ["right_minus_left_rmse"])
    keys = [[(scenario, 5000, 200, comparison) for scenario in _SCENARIOS]
            for comparison in _COMPARISONS]
    values = _matrix(data, keys, "right_minus_left_rmse", "representative_pairs")
    figure, ax = plt.subplots(figsize=(7.7, 5.4), constrained_layout=True)
    image = ax.imshow(values, cmap="RdBu_r", aspect="auto",
                      norm=TwoSlopeNorm(vmin=-_bound(values), vcenter=0, vmax=_bound(values)))
    ax.set_xticks(range(4), _SCENARIOS)
    ax.set_yticks(range(6), _COMPARISONS)
    _annotate(ax, values, signed=True, contrast=True)
    ax.set_title("Pairwise RMSE difference (right minus left)\nN=5000, ncal=200")
    figure.colorbar(image, ax=ax, label="RMSE difference")
    return figure


def _shrinkage_figures(table):
    from matplotlib.colors import TwoSlopeNorm

    plt = _pyplot()
    data = _checked(table, "shrinkage_deltas", ["scenario", "N", "ncal", "method", "lambda"],
                    list(_DELTA_COLUMNS))
    columns = [(method, strength) for strength in (5., 50.) for method in ("E4", "E7")]
    keys = [[(scenario, size, calibration, method, strength) for method, strength in columns]
            for scenario in _SCENARIOS for _, size, calibration, _ in _CONDITIONS]
    row_labels = [f"{scenario}-{code}" for scenario in _SCENARIOS for *_, code in _CONDITIONS]
    column_labels = [f"{method}\n$\\lambda={strength:g}-20$" for method, strength in columns]
    figures = {}
    specs = (
        ("rmse_coverage", "point and interval performance",
         ((_DELTA_COLUMNS[0], r"Cell-specific $\Delta$RMSE"),
          (_DELTA_COLUMNS[1], r"Cell-specific $\Delta$coverage"))),
        ("bias_width", "bias--width mechanism",
         ((_DELTA_COLUMNS[2], r"Cell-specific $\Delta|$bias$|$"),
          (_DELTA_COLUMNS[3], r"Cell-specific $\Delta$width"))),
    )
    for suffix, title, metric_specs in specs:
        figure, axes = plt.subplots(1, 2, figsize=(13.2, 9.6), constrained_layout=True, sharey=True)
        figures[f"prevalence_binary_shrinkage_sensitivity/representative_cell_{suffix}_contrasts.png"] = figure
        for i, (ax, (metric, panel_title)) in enumerate(zip(axes, metric_specs)):
            values = _matrix(data, keys, metric, "shrinkage_deltas")
            image = ax.imshow(values, cmap="RdBu_r", aspect="auto",
                              norm=TwoSlopeNorm(vmin=-_bound(values), vcenter=0, vmax=_bound(values)))
            _grid(ax, row_labels, column_labels)
            _annotate(ax, values, signed=True, precision=3, contrast=True)
            ax.set_title(panel_title)
            figure.colorbar(image, ax=ax, shrink=.72, pad=.02)
            if i == 0:
                ax.set_ylabel("Representative cell (S=sufficient, C=calibration-limited, T=target-limited, M=middle)")
            else:
                ax.tick_params(axis="y", which="major", labelleft=False)
        figure.suptitle(r"Shrinkage sensitivity relative to $\lambda=20$: " + title, fontsize=14)
    return figures


def _shrinkage_absolute_figure(table):
    plt = _pyplot()
    data = _checked(table, "shrinkage_cells", ["scenario", "N", "ncal", "method", "lambda"],
                    ["rmse", "coverage"])
    strengths = sorted(table["lambda"].unique())
    figure, axes = plt.subplots(2, 4, figsize=(14, 6), constrained_layout=True, sharex=True)
    for column, scenario in enumerate(_SCENARIOS):
        keys = [[(scenario, 5000, 200, method, strength) for strength in strengths]
                for method in ("E4", "E7")]
        for row, metric in enumerate(("rmse", "coverage")):
            ax = axes[row, column]
            values = _matrix(data, keys, metric, "shrinkage_cells")
            for method, series in zip(("E4", "E7"), values):
                ax.plot(strengths, series, marker="o", label=method)
            if row == 1:
                ax.axhline(.95, linestyle=":", color=".4")
                ax.set_xlabel("Shrinkage strength λ")
            if column == 0:
                ax.set_ylabel(metric.upper() if metric == "rmse" else "Coverage")
            if row == 0:
                ax.set_title(scenario)
            ax.set_xticks(strengths)
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    figure.suptitle("Shrinkage sensitivity: absolute performance at N=5000, ncal=200")
    return figure


def _random_figures(table):
    from matplotlib.colors import TwoSlopeNorm

    plt = _pyplot()
    metrics = ("bias", "rmse", "coverage", "mean_width", "point_failure_rate", "interval_failure_rate")
    data = _checked(table, "random_summary", ["scenario", "method", "condition"], list(metrics))
    scenarios = sorted(table["scenario"].unique())
    methods = sorted(table["method"].unique())
    conditions = [value for value in ("Sufficient", "Cal.-limited", "Target-limited", "Limited")
                  if value in set(table["condition"])]
    conditions.extend(sorted(set(table["condition"]) - set(conditions)))
    figures = {}
    for metric in metrics:
        count_columns = min(2, len(scenarios))
        count_rows = (len(scenarios) + count_columns - 1) // count_columns
        figure, axes = plt.subplots(count_rows, count_columns,
                                   figsize=(6.4 * count_columns, 5 * count_rows),
                                   squeeze=False, constrained_layout=True)
        figures[f"extras/random_{metric}.png"] = figure
        # A shared scale permits valid comparisons across the scenario panels.
        all_values = table[metric].to_numpy(dtype=float)
        for ax, scenario in zip(axes.ravel(), scenarios):
            keys = [[(scenario, method, condition) for condition in conditions] for method in methods]
            values = _matrix(data, keys, metric, "random_summary")
            if metric == "bias":
                image = ax.imshow(values, cmap="RdBu_r", aspect="auto",
                                  norm=TwoSlopeNorm(vmin=-_bound(all_values), vcenter=0,
                                                    vmax=_bound(all_values)))
            else:
                probability = metric == "coverage" or metric.endswith("failure_rate")
                image = ax.imshow(values, cmap="Blues", aspect="auto", vmin=0,
                                  vmax=1 if probability else _bound(all_values))
            _grid(ax, methods, conditions)
            _annotate(ax, values, signed=metric == "bias", precision=3, image=image)
            ax.set_title(scenario)
            figure.colorbar(image, ax=ax, shrink=.75, pad=.03)
        for ax in axes.ravel()[len(scenarios):]:
            ax.set_visible(False)
        note = " (conditional on valid intervals)" if metric == "coverage" else ""
        figure.suptitle("Random-calibration archive: " + metric.replace("_", " ") + note)
    return figures


def _render_repository_figures(tables: dict[str, pd.DataFrame]) -> dict[str, "Figure"]:
    """Return archived and additional figures, keyed by relative PNG filename.

    Supply any subset of ``e3_summary``, ``representative_metrics``,
    ``representative_pairs``, ``shrinkage_cells``, ``shrinkage_deltas``, and
    ``random_summary``. Supplied groups must contain the original plotting
    coordinates; incomplete/duplicate data are errors, never silently averaged.
    Callers own and must close the returned figures. No global style is changed.
    """
    if not isinstance(tables, dict):
        raise TypeError("tables must be a dictionary of pandas DataFrames")
    allowed = {"e3_summary", "representative_metrics", "representative_pairs",
               "shrinkage_cells", "shrinkage_deltas", "random_summary"}
    if set(tables) - allowed:
        raise ValueError(f"unknown repository figure tables: {sorted(set(tables) - allowed)}")
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            level = table.attrs.get("confidence_level", .95)
            if isinstance(level, (bool, np.bool_)) or not np.isscalar(level) or level != .95:
                raise ValueError(
                    f"{name}: historical figure layouts require 95% confidence; "
                    "use plot_metric or plot_coverage_width for other levels"
                )
    plt = _pyplot()
    figures = {}
    before = set(plt.get_fignums())
    # Pin the visual defaults to make notebook rendering independent of any
    # custom plotting styles previously selected by the caller.
    defaults = {key: value for key, value in plt.rcParamsDefault.items() if key != "backend"}
    with plt.rc_context({**defaults, "figure.dpi": 130, "savefig.dpi": 300}):
        try:
            if "e3_summary" in tables:
                with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
                    figures.update(_e3_figures(tables["e3_summary"]))
            if "representative_metrics" in tables:
                figures.update(_representative_figures(tables["representative_metrics"]))
                figures["prevalence_binary_e0_e7_cimh_v2/coverage_width_tradeoff_N5000_ncal200.png"] = _tradeoff_figure(tables["representative_metrics"])
            if "representative_pairs" in tables:
                figures["prevalence_binary_e0_e7_cimh_v2/pairwise_rmse_difference_N5000_ncal200.png"] = _pairwise_figure(tables["representative_pairs"])
            if "shrinkage_deltas" in tables:
                figures.update(_shrinkage_figures(tables["shrinkage_deltas"]))
            if "shrinkage_cells" in tables:
                figures["extras/shrinkage_absolute_performance.png"] = _shrinkage_absolute_figure(tables["shrinkage_cells"])
            if "random_summary" in tables:
                figures.update(_random_figures(tables["random_summary"]))
        except Exception:
            # A failed group must not leak already-created GUI resources.
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
            raise
    return figures
