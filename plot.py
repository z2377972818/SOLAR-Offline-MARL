"""Build the summary tables, four README images and a vector PDF from measured Q values."""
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
    return plt.figure(figsize=(154/25.4, height/25.4), layout="none")


def label(fig, x, y, text, size, color=INK, right=False, bold=False):
    height = fig.get_figheight()*25.4
    fig.text(x/154, 1-y/height, text, va="center", ha="right" if right else "left",
             fontsize=size, color=color, weight="bold" if bold else "normal")


def draw(fig, y_top, stats, points):
    n = stats["n"]
    target = stats["selection_target"]
    name = ("All 100 training runs" if target is None else
            f"{n} of 100 closest to {target:.3f}")
    sd = stats["sample_sd"]
    value = f"Gap  {stats['gap']:.3f}" + (f" ± {sd:.3f}" if sd is not None else "   ·   SD unavailable")
    label(fig, 6, y_top+4.6, name, 8.8, bold=True)
    label(fig, 148, y_top+4.6, value, 8.3, right=True)
    h = fig.get_figheight()*25.4
    ax = fig.add_axes([6/154, 1-(y_top+9+HEIGHT)/h, WIDTH/154, HEIGHT/h])
    ax.set(xlim=XLIM, ylim=YLIM)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # All panels share the same guide positions and linear scales.
    ax.set_xticks([XLIM[0]+(XLIM[1]-XLIM[0])*(14.5+i*87)/568 for i in range(7)])
    ax.set_yticks([YLIM[1]-(YLIM[1]-YLIM[0])*i/124 for i in (45.5,102)])
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.set_axisbelow(True)
    ax.grid(ls=(0,(1,1.4)), lw=.95, color="#bdcfdf", alpha=.78)
    x = [p['q_in'] for p in points]
    y = [p['q_ood_mean'] for p in points]
    radius = (math.sqrt(46) + .35) / 2
    for series, lim, mm in [(x,XLIM,WIDTH),(y,YLIM,HEIGHT)]:
        margin = radius * (lim[1]-lim[0]) / (mm*72/25.4)
        if min(series) <= lim[0]+margin or max(series) >= lim[1]-margin:
            raise ValueError("Widen the common limits before drawing.")
    ax.scatter(x,y,s=46,facecolor=BLUE,edgecolor="#305479",alpha=.61,lw=.35,zorder=2)
    t = [max(XLIM[0], YLIM[0]), min(XLIM[1], YLIM[1])]
    ax.plot(t,t,color=RED,lw=2.1,ls=(0,(3.6,2)),dash_capstyle="butt",zorder=3)


def main():
    groups = build()
    DEST.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "figure.autolayout":False,"savefig.bbox":None,"savefig.facecolor":"white"})
    footer = 16 + 44 * len(groups)
    overview = sheet(footer + 18)
    label(overview,6,6,"SOLAR   /   Figure 3",10,bold=True)
    label(overview,148,6,"5m_vs_6m Medium    ·    T = 1.74",8,right=True)
    label(overview,6,13,"The first three panels show the runs closest to each indicated mean Q gap.",7.4)
    for i,(stats,points) in enumerate(groups):
        draw(overview,16+44*i,stats,points)
        individual = sheet(43)
        draw(individual,0,stats,points)
        individual.savefig(DEST/f"runs_{stats['n']}.png",dpi=203.2,metadata={"Software":"SOLAR Figure 3"})
        plt.close(individual)
    label(overview,6,footer+1,"Each dot is one of 200 held-out transitions. Each coordinate is averaged over the indicated runs.",7.25)
    label(overview,6,footer+7,"x = logged action Q.  y = mean Q of 10 unseen joint actions.  The dashed line marks equal values.",7.25)
    label(overview,6,footer+13,"± is the sample SD of run means. Selecting by observed gap narrows the spread.",7.25)
    overview.savefig(DEST/"figure3.pdf",metadata={"CreationDate":None,"Title":"SOLAR Figure 3 | Seed selection"})
    overview.savefig(DEST/"overview.png",dpi=152.4,metadata={"Software":"SOLAR Figure 3"})
    plt.close(overview)


if __name__ == "__main__":
    main()
