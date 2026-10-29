"""Plot sparse-good matched results for N=5000 and three calibration sizes.

Boxes use available replication-level point estimates and intervals; coverage
is read from the overall summary. Axis limits clip display only.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
from pathlib import Path
from typing import cast

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cbook import boxplot_stats
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

METHODS = ("Labels", "PPI", "CCC", "MLE", "BMP", "Bayes")
COLORS = {"Labels": "#7A7A7A", "PPI": "#CC79A7", "CCC": "#D55E00",
          "MLE": "#0072B2", "BMP": "#8C6BB1", "Bayes": "#009E73"}
MARKERS = {"Labels": "s", "PPI": "v", "CCC": "^", "MLE": "o", "BMP": "s", "Bayes": "D"}
LINESTYLES = {method: "--" if method == "PPI" else "-" for method in METHODS}
CONFIGS = ((100, "C3"), (500, "C2"), (1000, "C1"))
CENTERS = np.arange(3, dtype=float)
OFFSETS = dict(zip(METHODS, np.linspace(-.36, .36, len(METHODS))))

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(input_path: Path, summary_path: Path):
    data = pd.read_csv(input_path)
    summary = pd.read_csv(summary_path)
    common = lambda frame: (frame.scenario.eq("sparse_good") & frame.N.eq(5000)
                            & frame.m_calibration.isin([100, 500, 1000])
                            & frame.method.isin(METHODS))
    data = data.loc[common(data)].copy()
    summary = summary.loc[common(summary)].copy()
    if (data.duplicated(["m_calibration", "method", "rep"]).any() or
            summary.duplicated(["m_calibration", "method"]).any()):
        raise ValueError("Duplicate semantic keys")
    summary = summary.rename(columns={"m_calibration": "m", "l1_mean": "L1_mean",
                                      "mean_width": "width_mean"})
    summary["coverage_pct"] = 100 * summary["coverage"]
    lookup = summary.set_index(["m", "method"])
    cells, audit = {}, []
    for m, config in CONFIGS:
        for method in METHODS:
            cell = data.loc[data.m_calibration.eq(m) & data.method.eq(method)].copy()
            if cell.empty or (m, method) not in lookup.index or cell.rep.isna().any():
                raise ValueError(f"Missing data: {config}/{method}")
            row = lookup.loc[(m, method)]
            for flag in ("point_available", "interval_available"):
                cell[flag] = cell[flag].astype("boolean")
                if cell[flag].isna().any():
                    raise ValueError(f"Missing {flag}: {config}/{method}")
            point = pd.to_numeric(cell.loc[cell.point_available, "l1_error"], errors="raise")
            width = pd.to_numeric(cell.loc[cell.interval_available, "mean_width"], errors="raise")
            if (len(cell) != int(row.n_rep) or len(point) != int(row.n_point_rep) or
                    len(width) != int(row.n_interval_rep) or not len(point) or not len(width) or
                    not np.isfinite(point).all() or not np.isfinite(width).all() or
                    (point < 0).any() or (width < 0).any() or
                    not np.isclose(point.mean(), row.L1_mean, rtol=1e-8, atol=1e-12) or
                    not np.isclose(width.mean(), row.width_mean, rtol=1e-8, atol=1e-12) or
                    not np.isfinite(row.coverage_pct) or not 0 <= row.coverage_pct <= 100):
                raise ValueError(f"Invalid or inconsistent data: {config}/{method}")
            cells[(m, method)] = {"L1_error": point, "mean_interval_width": width}
            audit.append(dict(configuration=config, method=method, n=len(cell),
                              n_point=len(point), n_interval=len(width), L1_mean=row.L1_mean,
                              coverage_pct=row.coverage_pct, width_mean=row.width_mean))
    return data, lookup, cells, audit


def format_axis(ax):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#555555")
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(colors="#333333", labelsize=8.5, width=.65, length=3)
    ax.set_xlim(-.68, 2.52)
    ax.set_xticks(CENTERS, ["100", "500", "1000"])


def draw_boxes(ax, metric, mean_field, cells, summary):
    artists = []
    for method in METHODS:
        arrays = [cells[(m, method)][metric].to_numpy() for m, _ in CONFIGS]
        color = COLORS[method]
        boxes = ax.boxplot(arrays, positions=CENTERS + OFFSETS[method], widths=.105,
            whis=1.5, showfliers=True, patch_artist=True, manage_ticks=False,
            flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": color,
                        "markeredgecolor": color, "alpha": .28, "markeredgewidth": .2},
            medianprops={"color": color, "linewidth": 1.15},
            whiskerprops={"color": color, "linewidth": .8},
            capprops={"color": color, "linewidth": .8},
            boxprops={"edgecolor": color, "linewidth": .9,
                      "facecolor": tuple(.22 + .78 * np.array(matplotlib.colors.to_rgb(color)))})
        for artist in boxes["boxes"]:
            artist.set_edgecolor(color)
        for artist in boxes["medians"]:
            artist.set_color(color)
        for artist in boxes["whiskers"]:
            artist.set_color(color)
        for artist in boxes["caps"]:
            artist.set_color(color)
        for i, values in enumerate(arrays):
            expected = boxplot_stats(values, whis=1.5)[0]["fliers"]
            np.testing.assert_array_equal(boxes["fliers"][i].get_ydata(), expected)
        means = [summary.loc[(m, method), mean_field] for m, _ in CONFIGS]
        ax.scatter(CENTERS + OFFSETS[method], means, marker="+", s=15,
                   color="#111111", linewidths=.75, zorder=6)
        artists.append(boxes)
    return artists


def mean_labels(ax, metric, mean_field, cells, summary):
    labels = []
    # Stagger labels when necessary; offsets are in screen points.
    # The anchors remain at the full-data upper quartile.
    ax.figure.canvas.draw()
    renderer = cast(FigureCanvasAgg, ax.figure.canvas).get_renderer()
    candidates = []
    for method in METHODS:
        x = OFFSETS[method]
        mean = summary.loc[(100, method), mean_field]
        q3 = float(np.quantile(cells[(100, method)][metric].to_numpy(), .75))
        label = ax.annotate(f"{mean:.3f}", xy=(x, q3), xytext=(0, 5),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=8, color=COLORS[method],
            bbox={"boxstyle": "square,pad=0.08", "facecolor": "white", "edgecolor": "none"},
            zorder=8)
        choices = []
        for dx, dy in product((0, -3, 3), (5, 15, 25)):
            label.set_position((dx, dy))
            label.update_positions(renderer)
            bound = Text.get_window_extent(label, renderer).expanded(1.07, 1.12)
            choices.append(((dx, dy), bound, dy ** 2 + 2 * dx ** 2))
        labels.append(label)
        candidates.append(choices)
    # Joint placement avoids pushing later labels unnecessarily far above Q3.
    best, best_cost = None, float("inf")
    for choices in product(*candidates):
        cost = sum(choice[2] for choice in choices)
        if cost >= best_cost:
            continue
        if any(choices[i][1].overlaps(choices[j][1])
               for i in range(len(choices)) for j in range(i + 1, len(choices))):
            continue
        best, best_cost = choices, cost
    if best is None:
        raise ValueError("Could not place mean labels without overlap")
    for label, choice in zip(labels, best):
        label.set_position(choice[0])
    return labels


def make_figure(input_path: Path, summary_path: Path, output_path: Path):
    hashes = {str(p.resolve()): sha256(p) for p in (input_path, summary_path)}
    data, summary, cells, audit = load_data(input_path, summary_path)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    # Full-width three-row design. Coverage is deliberately taller to retain
    # vertical separation among the five curves, especially near m=1000.
    fig = plt.figure(figsize=(180 / 25.4, 165 / 25.4), dpi=150, facecolor="white")
    grid = fig.add_gridspec(3, 1, height_ratios=(1, 1.45, 1),
                           left=.115, right=.975, top=.925, bottom=.085, hspace=.31)
    ax_error = fig.add_subplot(grid[0, 0])
    ax_coverage = fig.add_subplot(grid[1, 0], sharex=ax_error)
    ax_width = fig.add_subplot(grid[2, 0], sharex=ax_error)
    axes = [ax_error, ax_coverage, ax_width]
    for ax, letter, ylabel in zip(axes, "ABC", (r"$L_1$ error", "Coverage (%)", "Interval width")):
        format_axis(ax)
        ax.set_ylabel(ylabel, labelpad=6)
        ax.annotate(f"({letter})", xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 4), textcoords="offset points", ha="left",
                    fontsize=10, fontweight="bold", va="bottom", color="#222222")
    for ax in (ax_error, ax_coverage):
        ax.tick_params(axis="x", labelbottom=False, length=0)
    ax_width.set_xlabel(r"Calibration sample size $m$", labelpad=6)
    fig.align_ylabels(axes)
    handles = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], linestyle=LINESTYLES[m],
                      linewidth=1, markersize=4.2, label=m) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.50, .997),
               ncol=6, frameon=False, fontsize=8.5, handletextpad=.4, columnspacing=1.2)

    draw_boxes(axes[0], "L1_error", "L1_mean", cells, summary)
    a_upper = .40
    axes[0].set_ylim(0, a_upper)
    axes[0].set_yticks(np.arange(0, .401, .10))
    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    labels = mean_labels(axes[0], "L1_error", "L1_mean", cells, summary)
    for method in METHODS:
        values = [summary.loc[(m, method), "coverage_pct"] for m, _ in CONFIGS]
        axes[1].plot(CENTERS, values, color=COLORS[method], marker=MARKERS[method],
                     markersize=4.2, linewidth=1, linestyle=LINESTYLES[method], zorder=4)
    axes[1].axhline(95, color="#555555", linewidth=.8, linestyle=(0, (4, 3)), zorder=1)
    # Slightly tighter coverage range, with automatic expansion if future
    # summary values fall outside the nominal display range (no clipping).
    coverage_values = np.array([summary.loc[(m, method), "coverage_pct"]
                                for m, _ in CONFIGS for method in METHODS])
    axes[1].set_ylim(min(91.5, coverage_values.min() - .4),
                     max(98.5, coverage_values.max() + .4))
    axes[1].set_yticks([92, 94, 95, 96, 98])
    # Separate endpoint labels in physical points while retaining true coordinates.
    fig.canvas.draw()
    ordered = sorted(METHODS, key=lambda m: summary.loc[(100, m), "coverage_pct"])
    y_pixels = np.array([axes[1].transData.transform((0, summary.loc[(100, m), "coverage_pct"]))[1]
                         for m in ordered])
    gap = 10.5 * fig.dpi / 72
    # Resolve each nearby cluster symmetrically around its original centroid.
    # This moves labels only; the line and marker coordinates remain untouched.
    boundaries = [0] + (np.flatnonzero(np.diff(y_pixels) >= gap) + 1).tolist() + [len(y_pixels)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        original_center = y_pixels[start:stop].mean()
        for i in range(start + 1, stop):
            y_pixels[i] = max(y_pixels[i], y_pixels[i - 1] + gap)
        y_pixels[start:stop] += original_center - y_pixels[start:stop].mean()
    for method, y_pixel in zip(ordered, y_pixels):
        value = summary.loc[(100, method), "coverage_pct"]
        point_pixel = axes[1].transData.transform((0, value))[1]
        labels.append(axes[1].annotate(f"{value:.1f}", xy=(0, value),
            xytext=(-9, (y_pixel - point_pixel) * 72 / fig.dpi), textcoords="offset points",
            ha="right", va="center", fontsize=8, color=COLORS[method],
            zorder=8))

    draw_boxes(axes[2], "mean_interval_width", "width_mean", cells, summary)
    c_upper = .30
    axes[2].set_ylim(0, c_upper)
    axes[2].set_yticks(np.arange(0, .301, .05))
    labels += mean_labels(axes[2], "mean_interval_width", "width_mean", cells, summary)
    fig.canvas.draw()
    renderer = cast(FigureCanvasAgg, fig.canvas).get_renderer()
    # All numerical annotations are compact and have no leader lines.
    text_bounds = [Text.get_window_extent(label, renderer) for label in labels]
    figure_bbox = fig.get_window_extent(renderer)
    for i, bound in enumerate(text_bounds):
        if not figure_bbox.contains(bound.x0, bound.y0) or not figure_bbox.contains(bound.x1, bound.y1):
            raise ValueError("Annotation clipped by the canvas")
        if any(bound.overlaps(other) for other in text_bounds[i + 1:]):
            raise ValueError("Numerical annotation overlap")
    assert all(label.arrow_patch is None for label in labels)
    assert all(ax.get_xlim() == axes[0].get_xlim() for ax in axes)
    # Three aligned full-width rows, with coverage as the middle panel.
    x_left = [ax.get_position().x0 for ax in axes]
    x_right = [ax.get_position().x1 for ax in axes]
    assert np.allclose(x_left, x_left[0]) and np.allclose(x_right, x_right[0])
    assert ax_error.get_position().y0 > ax_coverage.get_position().y1
    assert ax_coverage.get_position().y0 > ax_width.get_position().y1
    assert ax_coverage.get_position().height > 1.35 * ax_error.get_position().height
    assert len(fig.axes) == 3 and not any(getattr(ax, "child_axes", ()) for ax in axes)
    for ax in axes:
        label_box = ax.yaxis.label.get_window_extent(renderer)
        assert figure_bbox.contains(label_box.x0, label_box.y0)
        assert figure_bbox.contains(label_box.x1, label_box.y1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(str(pdf_path), facecolor="white", metadata={"Title": "Calibration sample size: matched-sparse"})
    fig.savefig(str(output_path.with_suffix(".jpg")), dpi=300, facecolor="white")
    for path, before in hashes.items():
        assert sha256(Path(path)) == before, "Source file changed"
    plt.close(fig)
    print(pd.DataFrame(audit)[["configuration", "method", "n", "L1_mean", "coverage_pct", "width_mean"]].to_string(index=False))
    print(f"Saved {pdf_path} and 300 dpi JPG; available point and interval results retained.")


def main():
    root = Path(__file__).resolve().parent
    package = root / "matched_setting_results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=package / "spar_good_by_rep.csv")
    parser.add_argument("--summary", type=Path, default=package / "spar_good_overall_summary.csv")
    parser.add_argument("--output", type=Path,
                        default=root / "figures" / "sparse_good_calibration_size.pdf")
    args = parser.parse_args()
    make_figure(args.input, args.summary, args.output)


if __name__ == "__main__":
    main()
