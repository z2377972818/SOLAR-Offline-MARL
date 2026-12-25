"""Build the summary tables, experiment images and a vector PDF from measured Q values."""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize import ROOT, build

DEST = ROOT / "figures"
INK, BLUE, RED = "#18384e", "#315c88", "#d33b27"
WIDTH, HEIGHT = 142, 31  # mm; 568:124 is the aspect ratio of the plotting area.
XLIM, YLIM = (-5.5, 17), (-33, 13)


def sheet(height):
    return plt.figure(figsize=(154 / 25.4, height / 25.4), layout="none")


def label(fig, x, y, text, size, color=INK, right=False, bold=False):
    height = fig.get_figheight() * 25.4
    fig.text(
        x / 154,
        1 - y / height,
        text,
        va="center",
        ha="right" if right else "left",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
    )


def draw(fig, y_top, stats, points, fresh=False):
    n = stats["n"]
    target = stats["selection_target"]
    name = "All 100 training runs" if target is None else f"{n} of 100 closest to {target:.3f}"
    if fresh:
        name = "One training run" if n == 1 else f"All {n} training runs"
    sd = stats["sample_sd"]
    value = f"Gap  {stats['gap']:.3f}" + (
        f" ± {sd:.3f}" if sd is not None else "   ·   SD unavailable"
    )
    label(fig, 6, y_top + 4.6, name, 8.8, bold=True)
    label(fig, 148, y_top + 4.6, value, 8.3, right=True)
    h = fig.get_figheight() * 25.4
    ax = fig.add_axes([6 / 154, 1 - (y_top + 9 + HEIGHT) / h, WIDTH / 154, HEIGHT / h])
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
    ax.set_xticks([xlim[0] + (xlim[1] - xlim[0]) * (14.5 + i * 87) / 568 for i in range(7)])
    ax.set_yticks([ylim[1] - (ylim[1] - ylim[0]) * i / 124 for i in (45.5, 102)])
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.set_axisbelow(True)
    ax.grid(ls=(0, (1, 1.4)), lw=0.95, color="#bdcfdf", alpha=0.78)
    radius = (math.sqrt(46) + 0.35) / 2
    for series, lim, mm in [(x, xlim, WIDTH), (y, ylim, HEIGHT)]:
        margin = radius * (lim[1] - lim[0]) / (mm * 72 / 25.4)
        if min(series) <= lim[0] + margin or max(series) >= lim[1] - margin:
            raise ValueError("Widen the common limits before drawing.")
    ax.scatter(x, y, s=46, facecolor=BLUE, edgecolor="#305479", alpha=0.61, lw=0.35, zorder=2)
    t = [max(xlim[0], ylim[0]), min(xlim[1], ylim[1])]
    ax.plot(t, t, color=RED, lw=2.1, ls=(0, (3.6, 2)), dash_capstyle="butt", zorder=3)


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
    footer = 16 + 44 * len(groups)
    overview = sheet(footer + 18)
    label(overview, 6, 6, "SOLAR   /   Figure 3", 10, bold=True)
    heading = (
        "5m_vs_6m Medium    ·    Local training" if fresh else "5m_vs_6m Medium    ·    T = 1.74"
    )
    label(overview, 148, 6, heading, 8, right=True)
    note = (
        "All supplied runs are included."
        if fresh
        else "The first three panels show the runs closest to each indicated mean Q gap."
    )
    label(overview, 6, 13, note, 7.4)
    for i, (stats, points) in enumerate(groups):
        draw(overview, 16 + 44 * i, stats, points, fresh)
        individual = sheet(43)
        draw(individual, 0, stats, points, fresh)
        individual.savefig(
            dest / f"runs_{stats['n']}.png", dpi=203.2, metadata={"Software": "SOLAR Figure 3"}
        )
        plt.close(individual)
    label(
        overview,
        6,
        footer + 1,
        "Each dot is one of 200 held-out transitions. Each coordinate is averaged over the indicated runs.",
        7.25,
    )
    label(
        overview,
        6,
        footer + 7,
        "x = logged action Q.  y = mean Q of 10 unseen joint actions.  The dashed line marks equal values.",
        7.25,
    )
    sd_note = "± is the sample SD of run means."
    sd_note += (
        " It requires at least two runs."
        if fresh
        else " Selecting by observed gap narrows the spread."
    )
    label(overview, 6, footer + 13, sd_note, 7.25)
    overview.savefig(
        dest / "figure3.pdf",
        metadata={
            "CreationDate": None,
            "Title": "SOLAR Figure 3 | Local training"
            if fresh
            else "SOLAR Figure 3 | Seed selection",
        },
    )
    overview.savefig(dest / "overview.png", dpi=152.4, metadata={"Software": "SOLAR Figure 3"})
    plt.close(overview)


if __name__ == "__main__":
    render(build())
