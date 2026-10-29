"""Compare good and asymmetric classifiers in matched and label-shift settings at C3."""
from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import wrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

METHODS = ("CCC", "MLE", "BMP", "Bayes")
COLORS = {"CCC": "#D55E00", "MLE": "#0072B2", "BMP": "#8C6BB1", "Bayes": "#009E73"}
MARKERS = {"CCC": "^", "MLE": "o", "BMP": "s", "Bayes": "D"}
SETTINGS = (("Matched good", "sparse_good"), ("Matched asym", "sparse_asymmetric"),
            ("Shift good", "sparse_and_skewed_good"), ("Shift asym", "sparse_and_skewed_asymmetric"))
COLUMNS = (("Matched", ("Matched good", "Matched asym")),
           ("Label shift", ("Shift good", "Shift asym")))
POSITIONS = np.array([-.54, -.18, .18, .54])
N, M = 5000, 100
L1_LIMIT = .45
WIDTH_LIMIT = .40


def load_data(paths):
    cells = {}
    for setting, scenario in SETTINGS:
        summary_path, rep_path = paths[setting]
        summary, reps = pd.read_csv(summary_path), pd.read_csv(rep_path)
        for method in METHODS:
            def select(frame):
                return frame.loc[frame.scenario.eq(scenario) & frame.N.eq(N)
                                 & frame.m_calibration.eq(M) & frame.method.eq(method)]
            row, cell = select(summary), select(reps).copy()
            key = (setting, method)
            if len(row) != 1 or cell.empty or cell.rep.isna().any() or cell.rep.duplicated().any():
                raise ValueError(f"Missing or duplicate records: {key}")
            row = row.iloc[0]
            item = {}
            for metric, flag, count, mean in (("l1_error", "point_available", "n_point_rep", "l1_mean"),
                                              ("mean_width", "interval_available", "n_interval_rep", "mean_width")):
                available = cell[flag].astype("boolean")
                if available.isna().any():
                    raise ValueError(f"Missing availability flag: {key}/{flag}")
                values = pd.to_numeric(cell.loc[available, metric], errors="raise").to_numpy(dtype=float)
                if (not len(values) or len(values) != int(row[count]) or not np.isfinite(values).all()
                        or (values < 0).any() or not np.isclose(values.mean(), row[mean], rtol=1e-8, atol=1e-12)):
                    raise ValueError(f"Invalid or inconsistent data: {key}/{metric}")
                item[metric] = values
            coverage = float(row.coverage)
            if len(cell) != int(row.n_rep) or not np.isfinite(coverage) or not 0 <= coverage <= 1:
                raise ValueError(f"Invalid replication count or coverage: {key}")
            item.update(l1_mean=float(row.l1_mean), coverage=100 * coverage, width_mean=float(row.mean_width))
            cells[key] = item
    return cells


def format_axis(ax, show_xlabels):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#555555")
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(colors="#333333", labelsize=8.5, width=.65, length=3)
    ax.set_xlim(-.8, 3.0)
    ax.set_xticks([0, 2.2], ["Good", "Asymmetric"])
    ax.axvspan(1.4, 3.0, facecolor="#F5F5F5", zorder=0)
    ax.tick_params(axis="x", labelbottom=show_xlabels, bottom=show_xlabels)


def make_figure(paths, output_stem, dpi):
    cells = load_data(paths)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(190 / 25.4, 195 / 25.4), facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.2, 1, 1), left=.095, right=.985,
                            top=.83, bottom=.24, hspace=.33, wspace=.24)
    axes = {}
    for row, panel in enumerate(("A", "B", "C")):
        for col, (setting, _) in enumerate(COLUMNS):
            ax = fig.add_subplot(grid[row, col], sharex=axes.get(("A", col)), sharey=axes.get((panel, 0)))
            axes[panel, col] = ax
            format_axis(ax, panel == "C")
            if panel == "A":
                ax.set_title(setting, fontsize=10, fontweight="bold", color="#333333", pad=8)
            if col == 0:
                ax.set_ylabel({"A": r"$L_1$ error", "B": "Coverage (%)", "C": "Mean interval width"}[panel], labelpad=5)
                ax.text(0, 1.04, f"({panel})", transform=ax.transAxes, fontsize=10,
                        fontweight="bold", va="bottom", color="#222222")
    fig.text(.5, .977, "Performance under asymmetric misclassification", ha="center", va="top", fontsize=13, color="#1E1E1E")
    fig.text(.5, .942, "Sparse target prevalence · N = 5,000 · m = 100",
             ha="center", va="top", fontsize=9.5, color="#4A4A4A")
    fig.legend(handles=[Line2D([0], [0], marker=MARKERS[m], color=COLORS[m], linestyle="None", label=m)
                        for m in METHODS], loc="upper center", bbox_to_anchor=(.5, .915), ncol=4,
               frameon=False, fontsize=9, columnspacing=1.5)
    axes["A", 0].set_ylim(0, L1_LIMIT)
    axes["B", 0].set_ylim(85, 103)
    axes["B", 0].set_yticks([85, 90, 95, 100])
    axes["C", 0].set_ylim(0, WIDTH_LIMIT)
    for col, (_, group_names) in enumerate(COLUMNS):
        axes["B", col].axhline(95, color="#666666", linewidth=.8, linestyle=(0, (4, 3)), zorder=1)
        for group_index, setting in enumerate(group_names):
            center = 2.2 * group_index
            for index, method in enumerate(METHODS):
                x = center + POSITIONS[index]
                item, color = cells[setting, method], COLORS[method]
                rgb = np.array(matplotlib.colors.to_rgb(color))
                for panel, metric, mean in (("A", "l1_error", "l1_mean"),
                                             ("C", "mean_width", "width_mean")):
                    axes[panel, col].boxplot([item[metric]], positions=[x], widths=.23, whis=1.5,
                        showfliers=True, patch_artist=True, manage_ticks=False,
                        flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": color,
                                    "markeredgecolor": color, "alpha": .30, "markeredgewidth": .2},
                        medianprops={"color": color, "linewidth": 1.15},
                        whiskerprops={"color": color, "linewidth": .8}, capprops={"color": color, "linewidth": .8},
                        boxprops={"edgecolor": color, "linewidth": .9, "facecolor": tuple(.22 + .78 * rgb)})
                    axes[panel, col].scatter(x, item[mean], marker=MarkerStyle("+"), s=24,
                                             color="#111111", linewidths=.9, zorder=6)
                axes["B", col].plot(x, item["coverage"], linestyle="None", marker=MARKERS[method],
                                     markersize=5, color=color, markerfacecolor=color, zorder=4)
                for panel, key, digits in (("A", "l1_mean", 3), ("B", "coverage", 1), ("C", "width_mean", 3)):
                    value = item[key]
                    if axes[panel, col].get_ylim()[0] <= value <= axes[panel, col].get_ylim()[1]:
                        label = f"{value:.{digits}f}" + ("%" if panel == "B" else "")
                        axes[panel, col].annotate(label, (x, value), xytext=(0, 7 if index % 2 == 0 else -8),
                            textcoords="offset points", ha="center", va="center", fontsize=7, color=color,
                            annotation_clip=True,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .2})
    caption_parts = []
    for panel, metric, mean, limit in (("A", "l1_error", "l1_mean", L1_LIMIT),
                                        ("C", "mean_width", "width_mean", WIDTH_LIMIT)):
        entries = []
        for setting, _ in SETTINGS:
            for method in METHODS:
                item = cells[setting, method]
                count = int(np.count_nonzero(item[metric] > limit))
                if count:
                    entries.append(f"{setting} {method}: {count}/{len(item[metric])} (mean {item[mean]:.3f})")
        if entries:
            caption_parts.append(f"{panel}, values above {limit:.2f}: " + "; ".join(entries) + ".")
    caption_parts.append("Black plus signs mark means; box statistics use all available results. Coverage uses available intervals.")
    fig.text(.095, .015, "\n".join(line for part in caption_parts for line in wrap(part, width=110)),
             ha="left", va="bottom", fontsize=6.5, color="#555555")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_stem.with_suffix(".pdf")), format="pdf", facecolor="white",
                metadata={"Title": "Performance under asymmetric misclassification"})
    fig.savefig(str(output_stem.with_suffix(".jpg")), format="jpeg", dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_stem.with_suffix('.pdf').resolve()}")
    print(f"Saved: {output_stem.with_suffix('.jpg').resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-good-summary", type=Path, default=root / "matched_setting_results" / "spar_good_overall_summary.csv")
    parser.add_argument("--matched-good-rep", type=Path, default=root / "matched_setting_results" / "spar_good_by_rep.csv")
    parser.add_argument("--shift-good-summary", type=Path, default=root / "label_shift_results" / "spar_skew_good_overall_summary.csv")
    parser.add_argument("--shift-good-rep", type=Path, default=root / "label_shift_results" / "spar_skew_good_by_rep.csv")
    parser.add_argument("--matched-summary", type=Path, default=root / "matched_setting_results" / "spar_asym_overall_summary.csv")
    parser.add_argument("--matched-rep", type=Path, default=root / "matched_setting_results" / "spar_asym_by_rep.csv")
    parser.add_argument("--shift-summary", type=Path, default=root / "label_shift_results" / "spar_skew_asym_overall_summary.csv")
    parser.add_argument("--shift-rep", type=Path, default=root / "label_shift_results" / "spar_skew_asym_by_rep.csv")
    parser.add_argument("--output-stem", type=Path, default=root / "figures" / "asymmetric_misclassification")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    make_figure({"Matched good": (args.matched_good_summary, args.matched_good_rep),
                 "Matched asym": (args.matched_summary, args.matched_rep),
                 "Shift good": (args.shift_good_summary, args.shift_good_rep),
                 "Shift asym": (args.shift_summary, args.shift_rep)}, args.output_stem, args.dpi)


if __name__ == "__main__":
    main()
