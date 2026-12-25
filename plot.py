"""Build the summary tables, experiment images and a vector PDF from measured Q values."""

import csv
import math
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize import REFERENCE, ROOT, build

DEST = ROOT / "figures"
INK, BLUE, RED = "#18384e", "#315c88", "#d33b27"
# Match the 574 by 132 px example at four pixels per millimeter.
WIDTH, HEIGHT = 143.5, 33
XLIM, YLIM = (-3.75, 16.5), (-26, 12)


def scatter(ax, points, fresh=False):
    """Use identical linear axes for the four panels and the standalone strips."""
    x = [p["q_in"] for p in points]
    y = [p["q_ood_mean"] for p in points]
    xlim, ylim = XLIM, YLIM
    if fresh:

        def extend(series, limits):
            low, high = min(min(series), limits[0]), max(max(series), limits[1])
            pad = 0.06 * (high - low)
            return min(low, min(series) - pad), max(high, max(series) + pad)

        xlim, ylim = extend(x, xlim), extend(y, ylim)
    ax.set(xlim=xlim, ylim=ylim)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # All panels share the same guide positions and linear scales.
    ax.set_xticks([xlim[0] + (xlim[1] - xlim[0]) * (35 + i * 104) / 574 for i in range(6)])
    ax.set_yticks([ylim[1] - (ylim[1] - ylim[0]) * i / 132 for i in (59, 130)])
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.set_axisbelow(True)
    scale = ax.get_position().width * ax.figure.get_figwidth() * 25.4 / WIDTH
    ax.grid(ls=(0, (1, 1.4)), lw=1.05 * scale, color="#bdcfdf", alpha=0.82)
    radius = (math.sqrt(64) + 0.35) / 2
    for series, lim, mm in [(x, xlim, WIDTH), (y, ylim, HEIGHT)]:
        margin = radius * (lim[1] - lim[0]) / (mm * 72 / 25.4)
        if min(series) <= lim[0] + margin or max(series) >= lim[1] - margin:
            raise ValueError("Widen the common limits before drawing.")
    ax.scatter(
        x,
        y,
        s=64 * scale**2,
        facecolor=BLUE,
        edgecolor="#305479",
        alpha=0.61,
        lw=0.35 * scale,
        zorder=2,
    )
    t = [max(xlim[0], ylim[0]), min(xlim[1], ylim[1])]
    ax.plot(t, t, color=RED, lw=2.65 * scale, ls=(0, (3.35, 1.65)), dash_capstyle="butt", zorder=3)


def compare_with_paper(groups, dest):
    """Draw the paper's digitized SOLAR points next to the unselected seed average."""
    with (ROOT / "reference/figure3_paper.csv").open(encoding="utf-8") as f:
        paper = [(float(r["q_in"]), float(r["q_ood_mean"])) for r in csv.DictReader(f)]
    if len(paper) != 200 or not math.isclose(
        mean(x - y for x, y in paper), REFERENCE, abs_tol=1e-9
    ):
        raise ValueError("Unexpected Figure 3 reference data")
    ((stats, points),) = [(s, p) for s, p in groups if s["selection_target"] is None]
    measured = [(p["q_in"], p["q_ood_mean"]) for p in points]
    if len(measured) != 200 or not math.isclose(
        mean(x - y for x, y in measured), stats["gap"], abs_tol=1e-9
    ):
        raise ValueError("Full-run coordinates disagree with the reported gap")

    # Leave room around every marker, including values outside the paper's axes.
    xs, ys = zip(*(paper + measured))

    def limits(values, low, high):
        start, end = min(low, min(values)), max(high, max(values))
        pad = 0.04 * (end - start)
        return min(start, min(values) - pad), max(end, max(values) + pad)

    xlim, ylim = limits(xs, -5, 27), limits(ys, -24, 12)
    line = [max(xlim[0], ylim[0]), min(xlim[1], ylim[1])]

    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 83 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.979, top=0.788, bottom=0.185, wspace=0.11)
    n = stats["n"]
    panels = [
        ("Paper · Figure 3 (right)", paper),
        (f"Reproduction · {n} run" + ("s" if n != 1 else ""), measured),
    ]
    for ax, (title, data) in zip(axes, panels):
        gap = mean(x - y for x, y in data)
        below = sum(x > y for x, y in data)
        ax.text(0, 1.205, title, transform=ax.transAxes, color=INK, fontsize=9.2, weight="bold")
        ax.text(
            0,
            1.065,
            f"Mean gap {gap:.3f}     ·     {below}/{len(data)} below y = x",
            transform=ax.transAxes,
            color=INK,
            fontsize=7.6,
        )
        ax.set(xlim=xlim, ylim=ylim)
        ax.tick_params(colors=INK, length=2.5, width=0.6, labelsize=7.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set(color="#7792a8", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.grid(ls=(0, (1, 1.5)), lw=0.7, color="#bdcfdf", alpha=0.8)
        ax.scatter(*zip(*data), s=13, facecolor=BLUE, edgecolor="#305479", alpha=0.61, lw=0.2)
        ax.plot(line, line, color=RED, lw=1.3, ls=(0, (3.6, 2)))
    axes[0].set_ylabel("Mean Q of 10 unseen actions", fontsize=8.2, color=INK)
    fig.text(0.54, 0.035, "Q of the logged joint action", ha="center", color=INK, fontsize=8.2)
    fig.savefig(dest / "figure3_comparison.png", dpi=220)
    fig.savefig(
        dest / "figure3_comparison.pdf",
        metadata={"CreationDate": None, "Title": "SOLAR | Figure 3 comparison"},
    )
    plt.close(fig)


def render(groups, dest=DEST, *, fresh=False):
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "figure.autolayout": False,
            "savefig.bbox": None,
            "savefig.facecolor": "white",
        }
    )
    # Keep the plot aspect ratio unchanged when placing all four panels on one row.
    width = 154 if fresh else 183
    margin, gutter = 4, 4
    strip_w = (width - 2 * margin - gutter * (len(groups) - 1)) / len(groups)
    strip_h = strip_w * HEIGHT / WIDTH
    height = strip_h + 33
    overview = plt.figure(figsize=(width / 25.4, height / 25.4), layout="none")

    def label(x, y, text, size, align="left", bold=False):
        overview.text(
            x / width,
            1 - y / height,
            text,
            ha=align,
            va="center",
            color=INK,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(margin, 4, "SOLAR   /   Figure 3", 9, bold=True)
    label(
        width - margin, 4, "5m_vs_6m · Local training" if fresh else "5m_vs_6m Medium", 8, "right"
    )
    for i, (stats, points) in enumerate(groups):
        left = margin + i * (strip_w + gutter)
        mid = left + strip_w / 2
        n = stats["n"]
        label(mid, 11, f"{n} run" if n == 1 else f"{n} runs", 8.5, "center", True)
        ax = overview.add_axes([left / width, 18 / height, strip_w / width, strip_h / height])
        scatter(ax, points, fresh)
        value = f"{stats['gap']:.3f}"
        if stats["sample_sd"] is not None:
            value += f" ± {stats['sample_sd']:.3f}"
        label(mid, height - 13.5, value, 8.3, "center")
        individual = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), layout="none")
        scatter(individual.add_axes([0, 0, 1, 1]), points, fresh)
        individual.savefig(
            dest / f"runs_{n}.png", dpi=304.8, metadata={"Software": "SOLAR Figure 3"}
        )
        plt.close(individual)
    label(
        margin,
        height - 7.5,
        "Each dot compares the logged action’s Q value (x) with the mean Q of ten unseen actions (y).",
        7.25,
    )
    note = (
        "All supplied runs are included."
        if fresh
        else "The first three groups are subsets selected by mean Q gap."
    )
    label(margin, height - 3, "Mean Q gap ± sample SD across runs. " + note, 7.25)
    overview.savefig(
        dest / "figure3.pdf",
        metadata={
            "CreationDate": None,
            "Title": "SOLAR Figure 3 | Local training"
            if fresh
            else "SOLAR Figure 3 | Seed selection",
        },
    )
    overview.savefig(dest / "overview.png", dpi=203.2, metadata={"Software": "SOLAR Figure 3"})
    plt.close(overview)
    compare_with_paper(groups, dest)


if __name__ == "__main__":
    render(build())
