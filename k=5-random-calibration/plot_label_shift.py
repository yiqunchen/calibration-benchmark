"""Compare matched and label-shift results for sparse prevalence and an asymmetric classifier."""
from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import wrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

METHODS = ("Labels", "PPI", "CCC", "MLE", "BMP", "Bayes")
COLORS = {"Labels": "#7A7A7A", "PPI": "#CC79A7", "CCC": "#D55E00",
          "MLE": "#0072B2", "BMP": "#8C6BB1", "Bayes": "#009E73"}
MARKERS = {"Labels": "s", "PPI": "v", "CCC": "^", "MLE": "o", "BMP": "s", "Bayes": "D"}
OFFSETS = dict(zip(METHODS, np.linspace(-.72, .72, len(METHODS))))
GROUPS = (("S3", "C1", 1000, 1.0), ("T1", "C1", 1000, 2.9),
          ("S3", "C3", 100, 4.9), ("T1", "C3", 100, 6.8))


def load_data(paths):
    cells = {}
    for group, source in (("S3", "sparse_asymmetric"), ("T1", "sparse_and_skewed_asymmetric")):
        summary_path, rep_path = paths[group]
        summary, reps = pd.read_csv(summary_path), pd.read_csv(rep_path)
        for config, m in (("C1", 1000), ("C3", 100)):
            for method in METHODS:
                def select(frame):
                    return frame.loc[frame.scenario.eq(source) & frame.N.eq(5000)
                                     & frame.m_calibration.eq(m) & frame.method.eq(method)]
                row, cell = select(summary), select(reps).copy()
                key = (group, config, method)
                if len(row) != 1 or cell.empty or cell.rep.isna().any() or cell.rep.duplicated().any():
                    raise ValueError(f"Missing or duplicate records: {key}")
                row = row.iloc[0]
                values = {}
                for metric, flag, count, mean in (("l1_error", "point_available", "n_point_rep", "l1_mean"),
                                                  ("mean_width", "interval_available", "n_interval_rep", "mean_width")):
                    available = cell[flag].astype("boolean")
                    if available.isna().any():
                        raise ValueError(f"Missing availability flag: {key}/{flag}")
                    result = pd.to_numeric(cell.loc[available, metric], errors="raise").to_numpy(dtype=float)
                    if (not len(result) or len(result) != int(row[count]) or not np.isfinite(result).all()
                            or (result < 0).any() or not np.isclose(result.mean(), row[mean], rtol=1e-8, atol=1e-12)):
                        raise ValueError(f"Invalid or inconsistent data: {key}/{metric}")
                    values[metric] = result
                coverage = float(row.coverage)
                if len(cell) != int(row.n_rep) or not np.isfinite(coverage) or not 0 <= coverage <= 1:
                    raise ValueError(f"Invalid replication count or coverage: {key}")
                values.update(l1_mean=float(row.l1_mean), coverage=100 * coverage,
                              width_mean=float(row.mean_width))
                cells[key] = values
    return cells


def format_axis(ax, groups, show_xlabels=False):
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9D9D9", linewidth=.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#555555")
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(colors="#333333", labelsize=9, width=.65, length=3)
    ax.set_xlim(groups[0][3] - .92, groups[-1][3] + .92)
    ax.set_xticks([g[3] for g in groups], ["Matched", "Label shift"])
    ax.tick_params(axis="x", labelbottom=show_xlabels, bottom=show_xlabels)
    ax.axvspan(groups[1][3]-.88, groups[1][3]+.88, facecolor="#F5F5F5", zorder=0)
    if show_xlabels:
        m = groups[0][2]
        ax.annotate(f"m = {m:,}", xy=((groups[0][3] + groups[1][3]) / 2, 0),
                    xycoords=("data", "axes fraction"), xytext=(0, -33),
                    textcoords="offset points", ha="center", va="top", fontsize=9,
                    color="#444444", annotation_clip=False)


def heading(ax, letter):
    ax.text(0, 1.035, f"({letter})", transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", color="#222222")


def make_figure(cells, output_stem, dpi):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 9, "axes.labelsize": 9.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(190 / 25.4, 210 / 25.4), facecolor="white")
    grid = fig.add_gridspec(3, 2, height_ratios=(1.2, 1, 1), left=.095, right=.985,
                            top=.84, bottom=.23, hspace=.32, wspace=.25)
    fig.text(.5, .975, "Effect of label shift", ha="center", va="top", fontsize=13, color="#1E1E1E")
    fig.text(.5, .94, "Sparse target prevalence · Asymmetric classifier · N = 5,000",
             ha="center", va="top", fontsize=9.5, color="#4A4A4A")
    handles = [Line2D([0], [0], linestyle="None", marker=MARKERS[m], color=COLORS[m],
                      markerfacecolor=COLORS[m], markersize=5, label=m) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .91), ncol=6,
               frameon=False, fontsize=9, handletextpad=.45, columnspacing=1.3)
    style_handles = [Patch(facecolor="#BBBBBB", edgecolor="#555555", label="Matched: filled"),
                     Patch(facecolor="white", edgecolor="#555555", hatch="///", label="Label shift: hatched / hollow"),
                     Line2D([0], [0], linestyle="None", color="#111111", marker="+", label="Box mean")]
    fig.legend(handles=style_handles, loc="upper center", bbox_to_anchor=(.5, .875), ncol=3,
               frameon=False, fontsize=8, handletextpad=.4, columnspacing=1.4)
    caption_parts = []
    for col, (config, a_limit, c_limit) in enumerate((("C1", .22, .12), ("C3", .45, .40))):
        groups = tuple(group for group in GROUPS if group[1] == config)
        axes = {}
        for row, panel in enumerate(("A", "B", "C")):
            ax = fig.add_subplot(grid[row, col], sharex=axes.get("A"))
            axes[panel] = ax
            format_axis(ax, groups, show_xlabels=panel == "C")
            if col == 0:
                heading(ax, panel)
                ax.set_ylabel({"A": r"$L_1$ error", "B": "Coverage (%)", "C": "Interval width"}[panel], labelpad=5)
        axes["A"].set_ylim(0, a_limit)
        axes["C"].set_ylim(0, c_limit)
        axes["B"].set_ylim(85, 102)
        axes["B"].set_yticks([85, 90, 95, 100])
        axes["B"].axhline(95, color="#555555", linewidth=.8, linestyle=(0, (4, 3)), zorder=1)
        for group, _, _, center in groups:
            for index, method in enumerate(METHODS):
                x, color = center + OFFSETS[method], COLORS[method]
                item = cells[group, config, method]
                rgb = np.array(matplotlib.colors.to_rgb(color))
                for panel, metric, mean in (("A", "l1_error", "l1_mean"), ("C", "mean_width", "width_mean")):
                    axes[panel].boxplot([item[metric]], positions=[x], widths=.19, whis=1.5,
                        showfliers=True, patch_artist=True, manage_ticks=False,
                        flierprops={"marker": "o", "markersize": 1.5, "markerfacecolor": color,
                                    "markeredgecolor": color, "alpha": .3, "markeredgewidth": .2},
                        medianprops={"color": color, "linewidth": 1.15},
                        whiskerprops={"color": color, "linewidth": .8}, capprops={"color": color, "linewidth": .8},
                        boxprops={"edgecolor": color, "linewidth": .9,
                                  "facecolor": tuple(.22 + .78 * rgb) if group == "S3" else "white",
                                  "hatch": None if group == "S3" else "///"})
                    axes[panel].scatter(x, item[mean], marker=MarkerStyle("+"), s=24,
                                        color="#111111", linewidths=.9, zorder=6)
                axes["B"].plot(x, item["coverage"], linestyle="None", marker=MARKERS[method], markersize=5,
                               color=color, markerfacecolor=color if group == "S3" else "white",
                               markeredgecolor=color, markeredgewidth=1, zorder=4)
                if group == "T1":
                    for panel, value, label in (("A", item["l1_mean"], f"{item['l1_mean']:.3f}"),
                                                ("B", item["coverage"], f"{item['coverage']:.1f}%"),
                                                ("C", item["width_mean"], f"{item['width_mean']:.3f}")):
                        if axes[panel].get_ylim()[0] <= value <= axes[panel].get_ylim()[1]:
                            axes[panel].annotate(label, xy=(x, value), xytext=(0, 8 if index % 2 == 0 else -9),
                                textcoords="offset points", ha="center", va="center", fontsize=7,
                                color=color, annotation_clip=True,
                                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .2})
        for panel, metric, mean, limit in (("A", "l1_error", "l1_mean", a_limit),
                                            ("C", "mean_width", "width_mean", c_limit)):
            entries = []
            for group, _, _, _ in groups:
                for method in METHODS:
                    item = cells[group, config, method]
                    count = int(np.count_nonzero(item[metric] > limit))
                    if count:
                        entries.append(f"{'Matched' if group == 'S3' else 'Shift'} {method}: {count}/{len(item[metric])} (mean {item[mean]:.3f})")
            if entries:
                caption_parts.append(f"{config} {panel}, values above {limit:.2f}: " + "; ".join(entries) + ".")
        outside = [f"{'Matched' if group == 'S3' else 'Shift'} {method}: {cells[group, config, method]['coverage']:.1f}%"
                   for group, _, _, _ in groups for method in METHODS
                   if not 85 <= cells[group, config, method]["coverage"] <= 102]
        if outside:
            caption_parts.append(f"{config} B, coverage below 85%: " + "; ".join(outside) + ".")
    caption = "\n".join(line for part in caption_parts for line in wrap(part, width=120))
    fig.text(.095, .015, caption, ha="left", va="bottom", fontsize=6.3, color="#555555")
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_stem.with_suffix(".pdf")), format="pdf", facecolor="white",
                metadata={"Title": "Effect of label shift"})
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
    parser.add_argument("--output-stem", type=Path, default=root / "figures" / "effect_of_label_shift")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    cells = load_data({"S3": (args.matched_summary, args.matched_rep),
                       "T1": (args.shift_summary, args.shift_rep)})
    make_figure(cells, args.output_stem, args.dpi)


if __name__ == "__main__":
    main()
