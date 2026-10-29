"""Compare shrinkage methods for sparse asymmetric matched and label-shift results."""
from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import wrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
import numpy as np
import pandas as pd

METHODS = ("CCC", "S-CCC", "Bayes", "S-Bayes")
DATA_NAMES = {"CCC": "CCC", "S-CCC": "Shrinkage-CCC", "Bayes": "Bayes", "S-Bayes": "Shrinkage-Bayes"}
COLORS = {"CCC": "#D55E00", "S-CCC": "#E69F00", "Bayes": "#009E73", "S-Bayes": "#66C2A5"}
MARKERS = {"CCC": "^", "S-CCC": "^", "Bayes": "D", "S-Bayes": "D"}
GROUPS = (("Matched", 1000, 1.0), ("Matched", 100, 2.3),
          ("Label shift", 1000, 4.2), ("Label shift", 100, 5.5))
OFFSETS = dict(zip(METHODS, (-.30, -.14, .14, .30)))
SOURCES = {"Matched": "sparse_asymmetric", "Label shift": "sparse_and_skewed_asymmetric"}
L1_LIMIT, WIDTH_LIMIT = .45, .40


def load_data(paths):
    cells = {}
    for setting, scenario in SOURCES.items():
        summary_path, rep_path = paths[setting]
        summary, reps = pd.read_csv(summary_path), pd.read_csv(rep_path)
        for m in (1000, 100):
            for method in METHODS:
                def select(frame):
                    return frame.loc[frame.scenario.eq(scenario) & frame.N.eq(5000)
                                     & frame.m_calibration.eq(m) & frame.method.eq(DATA_NAMES[method])]
                row, cell = select(summary), select(reps).copy()
                key = (setting, m, method)
                if len(row) != 1 or cell.empty or cell.rep.isna().any() or cell.rep.duplicated().any():
                    raise ValueError(f"Missing or duplicate data: {key}")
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


def format_axis(ax):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#555555")
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(colors="#333333", labelsize=8, width=.65, length=3)
    ax.set_xlim(.38, 6.12)
    ax.set_xticks([group[2] for group in GROUPS], ["m = 1,000", "m = 100"] * 2)
    for center in (2.3, 5.5):
        ax.axvspan(center-.48, center+.48, facecolor="#F5F5F5", zorder=0)
    for center, text in ((1.65, "Matched"), (4.85, "Label shift")):
        ax.annotate(text, xy=(center, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -24), textcoords="offset points", ha="center", va="top",
                    fontsize=8, color="#444444", annotation_clip=False)


def make_figure(paths, output_stem, dpi):
    cells = load_data(paths)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(190 / 25.4, 190 / 25.4), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.02, 1), left=.095, right=.985,
                            top=.84, bottom=.22, hspace=.55, wspace=.30)
    axes = {"A": fig.add_subplot(grid[0, :]), "B": fig.add_subplot(grid[1, 0]),
            "C": fig.add_subplot(grid[1, 1])}
    fig.text(.5, .975, "Effect of shrinkage", ha="center", va="top", fontsize=13, color="#1E1E1E")
    fig.text(.5, .94, "Sparse target prevalence · Asymmetric classifier · N = 5,000",
             ha="center", va="top", fontsize=9.5, color="#4A4A4A")
    handles = [Line2D([0], [0], linestyle="None", marker=MARKERS[m], color=COLORS[m],
                      markerfacecolor="white" if m.startswith("S-") else COLORS[m],
                      markeredgecolor=COLORS[m], markeredgewidth=1.2, markersize=5.5, label=m) for m in METHODS]
    handles.append(Line2D([0], [0], linestyle="None", color="#111111", marker="+", markersize=5.5, label="Mean"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91), ncol=5,
               frameon=False, fontsize=9, handletextpad=.45, columnspacing=1.5)
    for panel, ax in axes.items():
        format_axis(ax)
        ax.set_ylabel({"A": r"$L_1$ error", "B": "Coverage (%)", "C": "Interval width"}[panel], labelpad=5)
        ax.text(0, 1.035, f"({panel})", transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="bottom", color="#222222")
    axes["A"].set_ylim(0, L1_LIMIT)
    axes["B"].set_ylim(84, 103)
    axes["B"].set_yticks([85, 90, 95, 100])
    axes["B"].axhline(95, color="#555555", linewidth=.8, linestyle=(0, (4, 3)), zorder=1)
    axes["C"].set_ylim(0, WIDTH_LIMIT)
    for setting, m, center in GROUPS:
        for index, method in enumerate(METHODS):
            x, color, item = center + OFFSETS[method], COLORS[method], cells[setting, m, method]
            rgb = np.array(matplotlib.colors.to_rgb(color))
            for panel, metric, mean in (("A", "l1_error", "l1_mean"), ("C", "mean_width", "width_mean")):
                axes[panel].boxplot([item[metric]], positions=[x], widths=.125, whis=1.5,
                    showfliers=True, patch_artist=True, manage_ticks=False,
                    flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": color,
                                "markeredgecolor": color, "alpha": .25, "markeredgewidth": .2},
                    medianprops={"color": color, "linewidth": 1.15},
                    whiskerprops={"color": color, "linewidth": .8}, capprops={"color": color, "linewidth": .8},
                    boxprops={"edgecolor": color, "linewidth": .9, "facecolor": tuple(.22 + .78 * rgb)})
                axes[panel].scatter(x, item[mean], marker=MarkerStyle("+"), s=24,
                                    color="#111111", linewidths=.9, zorder=6)
            axes["B"].plot(x, item["coverage"], linestyle="None", marker=MARKERS[method], markersize=4.6,
                           color=color, markerfacecolor="white" if method.startswith("S-") else color,
                           markeredgecolor=color, markeredgewidth=1.2, zorder=4)
            if m == 100:
                for panel, key, digits in (("A", "l1_mean", 3), ("B", "coverage", 1), ("C", "width_mean", 3)):
                    value = item[key]
                    if axes[panel].get_ylim()[0] <= value <= axes[panel].get_ylim()[1]:
                        label = f"{value:.{digits}f}" + ("%" if panel == "B" else "")
                        axes[panel].annotate(label, (x, value), xytext=(0, 7 if index % 2 == 0 else -8),
                            textcoords="offset points", ha="center", va="center", fontsize=7, color=color,
                            annotation_clip=True,
                            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .2})
    caption_parts = []
    for panel, metric, mean, limit in (("A", "l1_error", "l1_mean", L1_LIMIT),
                                        ("C", "mean_width", "width_mean", WIDTH_LIMIT)):
        entries = []
        for setting, m, _ in GROUPS:
            for method in METHODS:
                item = cells[setting, m, method]
                count = int(np.count_nonzero(item[metric] > limit))
                if count:
                    entries.append(f"{setting} m={m} {method}: {count}/{len(item[metric])} (mean {item[mean]:.3f})")
        if entries:
            caption_parts.append(f"{panel}, values above {limit:.2f}: " + "; ".join(entries) + ".")
    caption_parts.append("Box statistics use all available results; coverage uses available intervals.")
    fig.text(.095, .015, "\n".join(line for part in caption_parts for line in wrap(part, width=110)),
             ha="left", va="bottom", fontsize=6.5, color="#555555")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_stem.with_suffix(".pdf")), format="pdf", facecolor="white",
                metadata={"Title": "Effect of shrinkage"})
    fig.savefig(str(output_stem.with_suffix(".jpg")), format="jpeg", dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"Saved: {output_stem.with_suffix('.pdf').resolve()}")
    print(f"Saved: {output_stem.with_suffix('.jpg').resolve()}")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-summary", type=Path, default=root / "matched_setting_results" / "spar_asym_overall_summary.csv")
    parser.add_argument("--matched-rep", type=Path, default=root / "matched_setting_results" / "spar_asym_by_rep.csv")
    parser.add_argument("--shift-summary", type=Path, default=root / "label_shift_results" / "spar_skew_asym_overall_summary.csv")
    parser.add_argument("--shift-rep", type=Path, default=root / "label_shift_results" / "spar_skew_asym_by_rep.csv")
    parser.add_argument("--output-stem", type=Path, default=root / "figures" / "sparse_asym_effect_of_shrinkage")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    make_figure({"Matched": (args.matched_summary, args.matched_rep),
                 "Label shift": (args.shift_summary, args.shift_rep)}, args.output_stem, args.dpi)


if __name__ == "__main__":
    main()
