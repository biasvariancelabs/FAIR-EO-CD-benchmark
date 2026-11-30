"""Figures of the paper from results/runs.csv and the profiling results.

Writes, into the output folder (PDF for the paper, PNG for a quick look):
  figure_performance   (a, b) mean mIoU and macro F1 of each model over the datasets with the standard deviation as
                       error bar, from scratch and pre-trained, and the datasets outside 1.5 times the interquartile
                       range as outliers; (c, d) mean gain from pre-training with the gain on each dataset, and an
                       asterisk where the gain is significant after Holm correction (Wilcoxon signed-rank test)
  figure_cd            critical difference diagrams of the mIoU ranks, from scratch (a) and pre-trained (b), for the
                       appendix
  compute_efficiency   average mIoU against (a) GFLOPs and (b) latency, bubble size for parameters and activation
                       memory, and the Pareto front in (b)

Usage, from the root of the repository:
    python scripts/make_figures.py --runs results/runs.csv --profiling results/profiling_results.csv --out results/figures
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import ticker, transforms  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats as sps  # noqa: E402

from results_common import MODELS, REGIMES, load_runs, matrix  # noqa: E402
from stats import Q05, holm  # noqa: E402

INK, MUTED, FRAME, GRID, SURFACE = "#0b0b0b", "#52514e", "#c3c2b7", "#e1e0d9", "#ffffff"
SCRATCH, PRETRAINED = "#eb6834", "#2a78d6"  # orange and blue, as in the first version of the paper
MODEL_COLORS = dict(zip(MODELS, plt.get_cmap("tab10").colors))  # same colours per model as before
MIOU, F1 = "iou_mean", "f1_score_macro"
DODGE = 0.12  # horizontal offset of the two regimes of one model, as in the first version
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 10, "axes.edgecolor": FRAME, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": True, "legend.edgecolor": FRAME,
    "legend.framealpha": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def panel_letter(ax, letter, x=-0.1):
    ax.text(x, 1.04, f"{letter})", transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")


# ----------------------------------------------------------------------------- Figure 3: performance and gains
def performance_panel(ax, df, metric, ylabel, order):
    """Mean over the datasets with the standard deviation as error bar, both regimes per model, and the datasets
    outside 1.5 times the interquartile range as hollow markers on the same vertical line."""
    handles = {}
    for i, model in enumerate(order):
        for regime, color, marker, offset in [("scratch", SCRATCH, "o", -DODGE), ("pretrained", PRETRAINED, "s", DODGE)]:
            vals = matrix(df, metric, regime)[model].dropna().values
            if not len(vals):
                continue
            x = i + offset
            handles[regime] = ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1), fmt=marker, color=color,
                                          markeredgecolor=INK, markeredgewidth=0.8, markersize=7, elinewidth=1.4,
                                          capsize=3, capthick=1.4, zorder=4)
            q1, q3 = np.percentile(vals, [25, 75])
            out = vals[(vals < q1 - 1.5 * (q3 - q1)) | (vals > q3 + 1.5 * (q3 - q1))]
            ax.scatter(np.full(len(out), x), out, s=20, marker=marker, facecolor=SURFACE, edgecolor=color,
                       linewidth=1.1, zorder=3)
            for v in out:
                print(f"  outlier: {metric} {MODELS[model]} {regime} {v:.4f}")
    ax.set_xticks(range(len(order)), [MODELS[m] for m in order], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks(np.arange(0.4, 1.01, 0.1))
    ax.grid(axis="x", visible=False)
    return handles


def gain_order(df):
    """Models with both regimes, ordered by the mean mIoU gain from pre-training (largest gain at the top)."""
    g = matrix(df, MIOU, "pretrained") - matrix(df, MIOU, "scratch")
    return list(g.dropna(axis=1, how="all").mean().sort_values().index)


def gain_panel(ax, df, metric, xlabel, order, names=True):
    """Mean gain from pre-training (bar), gain on each dataset (dot), asterisk if significant after Holm."""
    s, p = matrix(df, metric, "scratch"), matrix(df, metric, "pretrained")
    g = p[order] - s[order]
    pvals = holm([sps.wilcoxon(p[m], s[m]).pvalue for m in order])
    sig = dict(zip(order, pvals < 0.05))
    for y, model in enumerate(order):
        mean = g[model].mean()
        ax.barh(y, mean, height=0.62, color=PRETRAINED if mean >= 0 else SCRATCH, edgecolor=INK, linewidth=0.6, zorder=2)
        vals = np.sort(g[model].dropna().values)
        ax.scatter(vals, y + ((np.arange(len(vals)) % 3) - 1) * 0.12, s=10, color=INK, alpha=0.55, linewidth=0, zorder=3)
        ax.text(1.03, y, f"{mean:+.3f}" + ("*" if sig[model] else ""), transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.5, fontweight="bold")
    ax.axvline(0, color=INK, lw=1, ls="--", zorder=1)
    ax.set_yticks(range(len(order)), [MODELS[m] for m in order] if names else [])
    if not names:
        ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def bottom_of(fig, artists):
    """Lowest edge of the artists (with their tick labels) in figure coordinates."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return fig.transFigure.inverted().transform((0, min(a.get_tightbbox(renderer).y0 for a in artists)))[1]


def figure_performance(df, out, height=6.7, top_rows=2.0, bottom_rows=2.15):
    """Heights in inches: the whole figure, the panels a) and b), and the panels c) and d). The figure is kept short
    enough to fit on one page together with its caption."""
    fig = plt.figure(figsize=(7.2, height))
    first = 1 - 0.25 / height  # room for the panel letters
    top = fig.add_gridspec(1, 2, left=0.09, right=0.98, top=first, bottom=first - top_rows / height, wspace=0.28)
    order = list(matrix(df, MIOU, "scratch").mean().sort_values().index)  # by mean mIoU from scratch, ascending
    axes = []
    for col, (metric, label, letter) in enumerate([(MIOU, "mIoU", "a"), (F1, "Macro $F_1$-score", "b")]):
        ax = fig.add_subplot(top[col])
        handles = performance_panel(ax, df, metric, label, order)
        panel_letter(ax, letter, -0.2)
        axes.append(ax)
    outlier = Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=MUTED, markeredgewidth=1.1,
                     markersize=5)
    legend = fig.legend([handles["scratch"], handles["pretrained"], outlier],
                        ["Scratch", "Pre-trained", "Outliers"],
                        loc="upper center", bbox_to_anchor=(0.53, bottom_of(fig, axes) - 0.012), ncol=3, fontsize=8.5)
    y = bottom_of(fig, [legend]) - 0.42 / height  # room for the panel letters c) and d)
    bottom = fig.add_gridspec(1, 2, left=0.19, right=0.88, top=y, bottom=y - bottom_rows / height, wspace=0.464)
    gorder = gain_order(df)  # the same order in (c) and (d)
    for col, (metric, label, letter) in enumerate([(MIOU, r"$\Delta$ mIoU (pre-trained $-$ scratch)", "c"),
                                                   (F1, r"$\Delta$ $F_1$-score (pre-trained $-$ scratch)", "d")]):
        ax = fig.add_subplot(bottom[col])
        gain_panel(ax, df, metric, label, gorder, names=(col == 0))
        panel_letter(ax, letter, -0.5 if col == 0 else -0.08)
    save(fig, out / "figure_performance")


# ----------------------------------------------------------------------------- Critical difference diagrams
def cd_diagram(ax, avg_ranks, cd, title, max_k):
    """Critical difference diagram (Demsar, 2006): models at their average rank, a bar joins models within one CD."""
    ranks = avg_ranks.sort_values()  # best (lowest rank) first
    k = len(ranks)
    ax.set_xlim(1 - 3.6, max_k + 3.6)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=4)
    ax.plot([1, k], [0, 0], color=INK, lw=0.8)
    for r in range(1, k + 1):
        ax.plot([r, r], [0, 0.06], color=INK, lw=0.8)
        ax.text(r, 0.1, str(r), ha="center", va="bottom", color=INK)
    ax.plot([1, 1 + cd], [0.5, 0.5], color=INK, lw=0.8)
    for x in (1, 1 + cd):
        ax.plot([x, x], [0.46, 0.54], color=INK, lw=0.8)
    ax.text(1 + cd / 2, 0.58, f"CD = {cd:.2f}", ha="center", va="bottom", color=INK)
    values = ranks.values
    groups = []
    for i in range(k):
        j = max(j for j in range(i, k) if values[j] - values[i] < cd)
        if j > i and not any(a <= i and j <= b for a, b in groups):
            groups.append((i, j))
    for level, (i, j) in enumerate(groups):
        y = -0.12 - 0.09 * level
        ax.plot([values[i] - 0.05, values[j] + 0.05], [y, y], color=INK, lw=2.2, solid_capstyle="round")
    top = -0.12 - 0.09 * len(groups) - 0.12
    half = (k + 1) // 2
    for idx, (model, r) in enumerate(ranks.items()):
        left = idx < half
        row = idx if left else k - 1 - idx
        y = top - 0.2 * row
        x_end = 1 - 0.35 if left else k + 0.35
        ax.plot([r, r, x_end], [0, y, y], color=INK, lw=0.7)
        ax.text(x_end + (-0.1 if left else 0.1), y, f"{MODELS[model]} ({r:.1f})", ha="right" if left else "left",
                va="center", color=INK)
    ax.set_ylim(top - 0.2 * (half - 1) - 0.15, 0.8)


def figure_cd(df, out):
    fig = plt.figure(figsize=(7.0, 4.6))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.9], hspace=0.25)
    mats = {r: matrix(df, MIOU, r).dropna(axis=1, how="all") for r in REGIMES}
    max_k = max(m.shape[1] for m in mats.values())
    for row, (regime, title) in enumerate([("scratch", "a)"), ("pretrained", "b)")]):
        m = mats[regime]
        n, k = m.shape
        cd = Q05[k] * np.sqrt(k * (k + 1) / (6 * n))
        cd_diagram(fig.add_subplot(grid[row]), m.rank(axis=1, ascending=False).mean(), cd, title, max_k)
    save(fig, out / "figure_cd")


# ----------------------------------------------------------------------------- Figure 4: efficiency
def pareto(points):
    """Indices of the points that no other point beats in both lower x and higher y."""
    front = []
    for i, (x, y) in enumerate(points):
        if not any(x2 <= x and y2 >= y and (x2 < x or y2 > y) for j, (x2, y2) in enumerate(points) if j != i):
            front.append(i)
    return sorted(front, key=lambda i: points[i][0])


def overlap(a, b, tol=0.5):
    """True if two display boxes overlap by more than tol pixels (boxes that only touch do not count)."""
    return a.x0 < b.x1 - tol and b.x0 < a.x1 - tol and a.y0 < b.y1 - tol and b.y0 < a.y1 - tol


def place_labels(ax, labels, obstacles, lines=()):
    """Put each label next to its marker, at the first spot that covers no earlier label, marker or the front line.
    labels: (x, y, radius in points, text); obstacles: (x, y, radius in points)."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72
    taken = []
    for x, y, r in obstacles:
        cx, cy = ax.transData.transform((x, y))
        taken.append(transforms.Bbox([[cx - r * px, cy - r * px], [cx + r * px, cy + r * px]]))
    for x, y in lines:
        cx, cy = ax.transData.transform((x, y))
        taken.append(transforms.Bbox([[cx - 1.5, cy - 1.5], [cx + 1.5, cy + 1.5]]))
    axes_box = ax.get_window_extent(renderer)
    for x, y, r, text in sorted(labels, key=lambda l: -l[0]):  # right to left: labels at the right edge have fewer spots
        best = None
        spots = []
        for d in (2, 8, 16):
            e = r + d
            spots += [(e, 0, "left", "center"), (-e, 0, "right", "center"), (0, e, "center", "bottom"),
                      (0, -e, "center", "top"), (e, e, "left", "bottom"), (e, -e, "left", "top"),
                      (-e, e, "right", "bottom"), (-e, -e, "right", "top")]
        for dx, dy, ha, va in spots:
            t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5)
            box = t.get_window_extent(renderer)
            t.remove()
            inside = (axes_box.x0 <= box.x0 and box.x1 <= axes_box.x1 and axes_box.y0 <= box.y0 and box.y1 <= axes_box.y1)
            clashes = sum(overlap(box, o) for o in taken)
            if inside and (best is None or clashes < best[0]):
                best = (clashes, dx, dy, ha, va)
            if inside and clashes == 0:
                break
        clashes, dx, dy, ha, va = best if best else (0, *spots[0])
        if clashes:
            print(f"  note: the label {text} touches another label or marker")
        near = abs(dx) <= r + 2 and abs(dy) <= r + 2
        t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=7.5, color=INK,
                        arrowprops=None if near else {"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkA": 1,
                                                      "shrinkB": r})
        taken.append(t.get_window_extent(renderer))


def compute_efficiency(df, profiling, out):
    prof = pd.read_csv(profiling).set_index("model")
    avg = {r: matrix(df, MIOU, r).mean() for r in REGIMES}
    all_y = pd.concat(avg.values()).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3), sharey=True, gridspec_kw={"wspace": 0.06})
    size_legends = []
    axes[0].set_ylim(all_y.min() - 0.008, all_y.max() + 0.014)  # room above the top markers for their labels
    panels = [(axes[0], "gflops", "params_total_m", "GFLOPs (log scale)", [1, 2, 5, 10, 20, 50, 100, 200],
               "Bubble size: parameters (M)", [1, 10, 40], lambda v: 25 + 9 * v, False),
              (axes[1], "latency_ms_median", "train_mem_activations_gb", "Latency in ms, batch size 1 (log scale)",
               [5, 10, 20, 50, 100], "Bubble size: activation memory in training (GB)", [2, 10, 20],
               lambda v: 25 + 16 * v, True)]
    for (ax, col, size_col, xlabel, ticks, size_label, size_ref, size_of, with_front), letter in zip(panels, "ab"):
        points, keys, sizes = [], [], []
        for model in MODELS:
            for regime in REGIMES:
                if not np.isnan(avg[regime][model]):
                    points.append((prof.loc[model, col], avg[regime][model]))
                    keys.append((model, regime))
                    sizes.append(size_of(prof.loc[model, size_col]))
        for i in np.argsort(sizes)[::-1]:  # large bubbles first, so small ones stay visible on top
            model, regime = keys[i]
            ax.scatter(*points[i], s=sizes[i], marker="o" if regime == "scratch" else "s", color=MODEL_COLORS[model],
                       edgecolor=INK, linewidth=0.6, alpha=0.85, zorder=3)
        radii = [np.sqrt(v) / 2 for v in sizes]
        xs = [p[0] for p in points]
        lo, hi = min(xs) / 1.8, max(xs) * 3.0
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_xticks([t for t in ticks if lo <= t <= hi])
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel(xlabel)
        panel_letter(ax, letter, -0.02 if letter == "b" else -0.16)
        path = []
        if with_front:
            front = pareto(points)
            fx = [points[i][0] for i in front] + [hi]
            fy = [points[i][1] for i in front] + [points[front[-1]][1]]
            ax.step(fx, fy, where="post", color=MUTED, lw=1.3, ls="--", zorder=2)
            for (x0, y0), (x1, y1) in zip(zip(fx[:-1], fy[:-1]), zip(fx[1:], fy[1:])):
                path += [(x, y0) for x in np.geomspace(x0, x1, 40)] + [(x1, y) for y in np.linspace(y0, y1, 20)]
            print("Pareto front (latency, average mIoU): " + ", ".join(
                f"{MODELS[keys[i][0]]} {keys[i][1]} ({points[i][0]:.2f} ms, {points[i][1]:.4f})" for i in front))
        labels = []
        for model in MODELS:  # one label per model, at its higher point (both points of a model share the same x)
            idx = [i for i, k in enumerate(keys) if k[0] == model]
            i = max(idx, key=lambda j: points[j][1])
            labels.append((points[i][0], points[i][1], radii[i], MODELS[model]))
        place_labels(ax, labels, [(x, y, r) for (x, y), r in zip(points, radii)], path)
        handles = [Line2D([], [], marker="o", ls="", color="#9a9a9a", markeredgecolor=INK, alpha=0.85,
                          markersize=np.sqrt(size_of(v)), label=f"{v:g}") for v in size_ref]
        size_legends.append((ax, handles, size_label))
    axes[0].set_ylabel("Average mIoU")
    # bubble size legends under each panel, then the training type and the front under both
    y = bottom_of(fig, axes) - 0.015
    legends = []
    for ax, handles, size_label in size_legends:
        legends.append(ax.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
            bbox_transform=transforms.blended_transform_factory(ax.transAxes, fig.transFigure),
            ncol=len(handles), fontsize=7.5, title=size_label, title_fontsize=7.5, handletextpad=0.6,
            columnspacing=1.8, borderpad=0.45, handleheight=3.4, handlelength=2.6))
    handles = [Line2D([], [], marker="o", ls="", color="#9a9a9a", markeredgecolor=INK, markersize=7, label="Scratch"),
               Line2D([], [], marker="s", ls="", color="#9a9a9a", markeredgecolor=INK, markersize=7, label="Pre-trained"),
               Line2D([], [], color=MUTED, lw=1.3, ls="--", label="Pareto front (b)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, bottom_of(fig, legends) - 0.02), ncol=3,
               fontsize=8.5)
    save(fig, out / "compute_efficiency")


def save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}.pdf and {path}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="results/runs.csv")
    parser.add_argument("--profiling", default="results/profiling_results.csv")
    parser.add_argument("--out", default="results/figures")
    args = parser.parse_args()
    df = load_runs(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figure_performance(df, out)
    figure_cd(df, out)
    compute_efficiency(df, args.profiling, out)


if __name__ == "__main__":
    main()
