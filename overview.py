"""Render the README overview with the entity links for three FTX articles."""

import json

from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path

from assets import OUT
from charts import plt, read


def draw():
    stats = json.loads((OUT / "index.json").read_text())
    rows = read("metrics.csv")
    fig = plt.figure(figsize=(12, 2.95), dpi=160, facecolor="#0e2338")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1200)
    ax.set_ylim(295, 0)
    ax.axis("off")
    white = "#f4faff"
    green = "#6ee3c9"
    gray = "#aec3d9"

    def label(x, y, t, size, color=white, bold=False, center=False):
        ax.text(
            x,
            y,
            t,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            ha="center" if center else "left",
            va="center",
            color=color,
        )

    def rect(x, y, w, h, bg, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=11",
                edgecolor=color,
                facecolor=bg,
                lw=1,
            )
        )

    def connect(y1, y2, color):
        ax.add_patch(
            PathPatch(
                Path([(854, y1), (930, y1), (926, y2), (999, y2)], [1, 4, 4, 4]),
                edgecolor=color,
                lw=1.6,
                facecolor="none",
            )
        )

    label(45, 47, "MULTIHOP-RAG     /     RETRIEVAL BENCHMARK", 11, green, True)
    label(43, 110, "GraphRAG", 43, white, True)
    label(46, 164, "Поиск по графу новостных статей", 17, gray)
    for x, num, caption in [
        (46, stats["kinds"]["Article"], "статей"),
        (208, rows[0]["n"], "вопросов"),
        (396, len(rows), "конфигураций"),
    ]:
        label(x, 220, f"{int(num):,}".replace(",", " "), 20, white, True)
        label(x, 253, caption, 12, gray)
    ax.plot([601, 601], [40, 255], color="#2a435b", lw=1)
    label(655, 40, "СТАТЬИ", 10, gray, True)
    label(1000, 40, "СУЩНОСТИ", 10, gray, True)
    for y, src, doc, links in [
        (90, "TechCrunch", 11, [0, 1]),
        (161, "CNBC", 226, [0, 1, 2]),
        (232, "The Verge", 121, [1, 2]),
    ]:
        for idx in links:
            connect(y, 90 + idx * 71, green if idx == 1 else "#547c9e")
        rect(654, y - 23, 200, 46, "#162f48", "#345371")
        label(669, y, str(doc).zfill(3), 11, gray)
        label(718, y, src, 12, white, True)
    for j, key in enumerate(["SBF", "FTX", "Bahamas"]):
        y = 90 + 71 * j
        rect(
            999,
            y - 23,
            152,
            46,
            green if j == 1 else "#163b47",
            green if j == 1 else "#226163",
        )
        label(1075, y, key, 13, "#0e2338" if j == 1 else green, True, True)
    fig.savefig(OUT / "overview.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    draw()
