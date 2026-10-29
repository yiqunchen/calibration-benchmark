"""Plot sparse matched-setting results for N=5000 and m=1000."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

METHODS = ("CC", "Labels", "PPI", "CCC", "MLE", "BMP", "Bayes")
POSITIONS = dict(zip(METHODS, (0, 1, 2, 3, 4, 5.25, 6.25)))
COLORS = {"CC": "#666666", "Labels": "#E6AB02", "PPI": "#CC79A7",
          "CCC": "#D55E00", "MLE": "#0072B2", "BMP": "#8C6BB1", "Bayes": "#009E73"}
MARKERS = {"CC": "o", "Labels": "P", "PPI": "v", "CCC": "^", "MLE": "o", "BMP": "s", "Bayes": "D"}
SCENARIOS = (("good", "sparse_good", r"$M^{\mathrm{good}}$"),
             ("weak", "sparse_weak", r"$M^{\mathrm{weak}}$"),
             ("asym", "sparse_asymmetric", r"$M^{\mathrm{asym}}$"))


def load_data(results_dir: Path):
    data = {}
    for suffix, scenario, _ in SCENARIOS:
        summary = pd.read_csv(results_dir / f"spar_{suffix}_overall_summary.csv")
        reps = pd.read_csv(results_dir / f"spar_{suffix}_by_rep.csv")
        for frame in (summary, reps):
            frame.drop(frame.index[~(frame.scenario.eq(scenario) & frame.N.eq(5000)
                                     & frame.m_calibration.eq(1000))], inplace=True)
        for method in METHODS:
            row = summary.loc[summary.method.eq(method)]
            cell = reps.loc[reps.method.eq(method)].copy()
            key = (scenario, method)
            if len(row) != 1 or cell.empty or cell.rep.isna().any() or cell.rep.duplicated().any():
                raise ValueError(f"Missing or duplicate data for {key}")
            row = row.iloc[0]
            values = {}
            for metric, flag, count, mean in (
                ("l1_error", "point_available", "n_point_rep", "l1_mean"),
                ("mean_width", "interval_available", "n_interval_rep", "mean_width"),
            ):
                available = cell[flag].astype("boolean")
                if available.isna().any():
                    raise ValueError(f"Missing availability flag for {key}: {flag}")
                selected = pd.to_numeric(cell.loc[available, metric], errors="raise").to_numpy(dtype=float)
                if (not len(selected) or not np.isfinite(selected).all() or
                        len(selected) != int(row[count]) or
                        not np.isclose(selected.mean(), float(row[mean]), rtol=1e-8, atol=1e-12)):
                    raise ValueError(f"Invalid or inconsistent {metric} for {key}")
                values[metric] = selected
            coverage = float(row.coverage)
            if not np.isfinite(coverage) or not 0 <= coverage <= 1:
                raise ValueError(f"Invalid coverage for {key}")
            values.update(l1_mean=float(row.l1_mean), coverage=100 * coverage,
                          width_mean=float(row.mean_width))
            data[key] = values
    return data


def format_axis(ax, show_y, methods):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#555555")
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(colors="#333333", labelsize=7.2, width=.65, length=3)
    ax.tick_params(axis="y", left=show_y, labelleft=show_y)
    ax.tick_params(axis="x", bottom=True, labelbottom=True)
    ax.set_xlim(-.6, 6.85)
    ax.set_xticks([POSITIONS[m] for m in methods], methods)


def place_labels(fig, axes, labels):
    """Place labels near their data while avoiding plotted marks and axes."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = fig.dpi / 72
    obstacles = {}
    for key, ax in axes.items():
        boxes = [patch.get_window_extent(renderer).padded(scale) for patch in ax.patches]
        for line in ax.lines:
            points = line.get_transform().transform(line.get_xydata())
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) == 0:
                continue
            if line.get_linestyle() not in ("None", "none", "", " "):
                boxes.append(Bbox.from_extents(points[:, 0].min(), points[:, 1].min(),
                                               points[:, 0].max(), points[:, 1].max()).padded(scale))
            if line.get_marker() not in ("None", "none", "", " "):
                radius = (line.get_markersize() / 2 + 1) * scale
                boxes.extend(Bbox.from_extents(x-radius, y-radius, x+radius, y+radius)
                             for x, y in points)
        for collection in ax.collections:
            points = collection.get_offset_transform().transform(collection.get_offsets())
            radius = 4 * scale
            boxes.extend(Bbox.from_extents(x-radius, y-radius, x+radius, y+radius)
                         for x, y in points if np.isfinite([x, y]).all())
        obstacles[key] = boxes
    occupied = {key: [] for key in axes}
    # Small offsets first; allow a larger displacement in crowded panels.
    candidates = [(dx, dy) for dx in range(-42, 43, 6) for dy in range(-54, 55, 6)
                  if dx or dy]
    candidates.sort(key=lambda offset: offset[0]**2 + offset[1]**2)
    for key, x, y, label, color in labels:
        ax = axes[key]
        annotation = ax.annotate(label, (x, y), xytext=(0, 6), textcoords="offset points",
            ha="center", va="center", fontsize=6.5, color=color, annotation_clip=True,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": .25})
        for dx, dy in candidates:
            annotation.set_position((dx, dy))
            annotation.update_positions(renderer)
            annotation.update_bbox_position_size(renderer)
            bounds = annotation.get_bbox_patch().get_window_extent(renderer).padded(scale)
            inner = Bbox.from_extents(ax.bbox.x0 + 2*scale, ax.bbox.y0 + 2*scale,
                                      ax.bbox.x1 - 2*scale, ax.bbox.y1 - 2*scale)
            if (inner.contains(*bounds.p0) and inner.contains(*bounds.p1)
                    and not any(bounds.overlaps(b) for b in obstacles[key] + occupied[key])):
                occupied[key].append(bounds)
                break
        else:
            plt.close(fig)
            raise RuntimeError(f"Cannot place {key} label {label} without overlap")


def make_figure(results_dir: Path, output_stem: Path, dpi: int):
    data = load_data(results_dir)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(210 / 25.4, 165 / 25.4), dpi=150, facecolor="white")
    grid = fig.add_gridspec(3, 3, height_ratios=(1.2, 1, 1), left=.085, right=.985,
                            top=.95, bottom=.12, hspace=.55, wspace=.18)
    axes = {}
    for row, panel in enumerate(("A", "B", "C")):
        for col, (_, scenario, title) in enumerate(SCENARIOS):
            ax = fig.add_subplot(grid[row, col], sharey=axes.get((panel, 0)))
            axes[panel, col] = ax
            format_axis(ax, col == 0, METHODS[1:] if panel == "B" else METHODS)
            if panel == "A":
                ax.set_title(title, pad=6, fontsize=9.5, color="#333333")
            if panel == "B":
                ax.set_xlim(.4, 6.85)
                ax.set_ylim(90, 102)
                ax.set_yticks([90, 92, 94, 96, 98, 100])
                ax.axhline(95, color="#555555", linewidth=.8, linestyle=(0, (4, 3)), zorder=1)
    for panel, label in (("A", r"$L_1$ error"), ("B", "Coverage (%)"), ("C", "Interval width")):
        ax = axes[panel, 0]
        ax.set_ylabel(label, labelpad=5)
        ax.text(0, 1.045, f"({panel})", transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", color="#222222")
    # Use a common linear L1 scale covering every non-CC observation.
    non_cc_max = max(np.max(item["l1_error"]) for (scenario, method), item in data.items()
                     if method != "CC")
    a_upper = max(.1, math.ceil(non_cc_max * 1.05 / .1) * .1)
    axes["A", 0].set_ylim(0, a_upper)
    width_max = max(np.max(item["mean_width"]) for item in data.values())
    axes["C", 0].set_ylim(0, width_max * 1.12 if width_max > 0 else 1)
    cc_notes = []
    for _, scenario, title in SCENARIOS:
        item = data[scenario, "CC"]
        above = int(np.count_nonzero(item["l1_error"] > a_upper))
        if above:
            cc_notes.append(f"{scenario}: mean {item['l1_mean']:.3f}, {above}/{len(item['l1_error'])} above range")
    if cc_notes:
        fig.text(.085, .015, f"Panel A: CC above {a_upper:.2f}; " + "; ".join(cc_notes) + ".",
                 ha="left", va="bottom", fontsize=7, color="#333333")
    labels = []
    for col, (_, scenario, _) in enumerate(SCENARIOS):
        for method in METHODS:
            item, x, color = data[scenario, method], POSITIONS[method], COLORS[method]
            rgb = np.array(matplotlib.colors.to_rgb(color))
            for panel, metric, mean in (("A", "l1_error", "l1_mean"), ("C", "mean_width", "width_mean")):
                axes[panel, col].boxplot([item[metric]], positions=[x], widths=.40, whis=1.5,
                    showfliers=True, patch_artist=True, manage_ticks=False,
                    flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": color,
                                "markeredgecolor": color, "alpha": .28, "markeredgewidth": .2},
                    medianprops={"color": color, "linewidth": 1.15},
                    whiskerprops={"color": color, "linewidth": .8},
                    capprops={"color": color, "linewidth": .8},
                    boxprops={"edgecolor": color, "linewidth": .9, "facecolor": tuple(.22 + .78 * rgb)})
                axes[panel, col].scatter(x, item[mean], marker="+", s=24, color="#111111", linewidths=.9, zorder=6)
                if panel != "A" or item[mean] <= a_upper:
                    labels.append(((panel, col), x, item[mean], f"{item[mean]:.3f}", color))
            if method != "CC":
                axes["B", col].plot(x, item["coverage"], linestyle="None", color=color,
                                    marker=MARKERS[method], markersize=4.8, zorder=4)
                labels.append((("B", col), x, item["coverage"], f"{item['coverage']:.1f}", color))
    place_labels(fig, axes, labels)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_stem.with_suffix(".pdf")), format="pdf", facecolor="white", bbox_inches="tight", pad_inches=.06,
                metadata={"Title": "Sparse matched-setting results"})
    fig.savefig(str(output_stem.with_suffix(".jpg")), format="jpeg", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=.06)
    plt.close(fig)
    print(f"Saved: {output_stem.with_suffix('.pdf').resolve()}")
    print(f"Saved: {output_stem.with_suffix('.jpg').resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=root / "matched_setting_results")
    parser.add_argument("--output-stem", type=Path, default=root / "figures" / "sparse_matched_C1")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    make_figure(args.results_dir, args.output_stem, args.dpi)


if __name__ == "__main__":
    main()
