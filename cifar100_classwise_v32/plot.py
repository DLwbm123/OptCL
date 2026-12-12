"""Render paired training curves and old/new trade-offs for the raw classifier."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

from components import ROOT, read


def draw(folder):
    diff = read(folder, "live", "raw") - read(folder, "adam", "raw")
    seed = diff.mean(axis=1)
    mean = seed.mean(axis=0)
    half = t.ppf(.975, 5) * seed.std(axis=0, ddof=1) / np.sqrt(6)
    ink, grey, blue, amber = "#162E45", "#526779", "#00766F", "#BA5319"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": grey,
                         "xtick.color": grey, "ytick.color": grey, "axes.edgecolor": "#CCD5DE",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlecolor": ink})
    fig, (ax, scatter) = plt.subplots(1, 2, figsize=(11, 4.35), gridspec_kw={"width_ratios": [1.24, 1]})
    fig.subplots_adjust(left=.075, bottom=.215, right=.977, top=.78, wspace=.31)
    fig.text(.025, .925, "CIFAR-100    /    First two tasks    /    6 paired seeds, both orders",
             fontsize=13, weight="bold")
    ax.set_title("Accuracy gain over Adam  (pp)", loc="left", pad=10, fontsize=11)
    scatter.set_title("Final gain by seed and order  (pp)", loc="left", pad=10, fontsize=11)
    for axis in (ax, scatter):
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E6EBEF", lw=.7)
        axis.axhline(0, lw=.9, c="#8193A4")
        axis.tick_params(length=0, pad=5)
    x = np.arange(1, 16)
    for i, (name, color) in enumerate((("Old", blue), ("New", amber))):
        m, h = mean[:, i], half[:, i]
        ax.fill_between(x, m-h, m+h, color=color, alpha=.12, lw=0)
        ax.plot(x, m, color=color, lw=2, marker="o", markersize=3.5)
        ax.text(15.4, m[-1], f"{name}\n{m[-1]:+.2f}", va="center", color=color, weight="bold", fontsize=9)
    ax.set(xlim=(1, 18), ylim=(-4.5, 8), xticks=[1, 3, 5, 7, 9, 11, 13, 15], xlabel="Second-task epoch")
    scatter.axhline(-1, lw=1, ls="--", color=amber)
    scatter.text(.25, -1.15, "−1 pp", fontsize=8.5, color=amber, va="top")
    for order, (name, symbol, color) in enumerate((("T1 → T2", "o", blue), ("T2 → T1", "^", "#5269AD"))):
        u, v = diff[:, order, -1].T
        scatter.scatter(u, v, s=60, color=color, marker=symbol, label=name, edgecolor="white", zorder=3)
        for index in np.where(v < -1.001)[0]:
            scatter.annotate(str(316801 + index), xy=(u[index], v[index]), xytext=(8, 3),
                             textcoords="offset points", color=grey, fontsize=8)
    scatter.scatter(*mean[-1], marker="D", color=ink, s=60, label="Mean", edgecolor="white", zorder=4)
    scatter.set(xlim=(0, 9), ylim=(-3.6, 3.2), xticks=range(0, 10, 2),
                xlabel="Old classes", ylabel="New classes")
    scatter.legend(loc="upper center", ncol=3, frameon=False, handletextpad=.25, columnspacing=1.2, fontsize=9)
    fig.text(.025, .038, "Raw 20-class predictions on the development split. Shading shows pointwise 95% t intervals over seeds. "
             "The −1 pp limit applies to the mean.", fontsize=9, color=grey)
    fig.savefig(folder / "paired.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(ROOT / "confirmation")
