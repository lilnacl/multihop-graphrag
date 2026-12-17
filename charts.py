"""Generate both Pareto frontiers from raw measurements."""

import csv
import os

from assets import OUT

os.environ.setdefault("MPLCONFIGDIR", str(OUT.parent.resolve() / ".cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter

NAVY = "#132D46"
TEAL = "#007B71"
AMBER = "#B05216"
BLUE = "#305B9C"


def read(name):
    with (OUT / name).open() as fp:
        return [
            {
                k: (
                    v
                    if k in ["method", "left", "right", "type", "fold"]
                    else float(v)
                    if v
                    else None
                )
                for k, v in row.items()
            }
            for row in csv.DictReader(fp)
        ]


def scatter(key, labels, limits):
    rows = read("metrics.csv")
    front = read("pareto_" + key + ".csv")
    fig, ax = plt.subplots(figsize=(8, 3.55))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.18, top=0.88)
    ax.set_xscale("log")
    ax.set_xlim(95, 2080)
    ax.set_xticks([100, 150, 200, 300, 500, 750, 1000, 1500, 2000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(*limits)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#dfe6ed", linewidth=0.65)
    ax.tick_params(which="both", length=0, labelsize=9, colors=NAVY, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.scatter(
        [r["prompt"] for r in rows],
        [r[key] for r in rows],
        s=22,
        color="#a3afbf",
        edgecolor="white",
        linewidth=0.4,
        label="Все конфигурации",
    )
    ax.plot(
        [r["prompt"] for r in front],
        [r[key] for r in front],
        "-o",
        color=TEAL,
        label="Граница Парето",
        markersize=4,
        lw=1.6,
    )
    for method, k, dx, dy in labels:
        r = next(r for r in rows if r["method"] == method and r["k"] == k)
        color = TEAL if r in front else AMBER
        xy = r["prompt"], r[key]
        ax.scatter(
            *xy,
            s=34,
            color=color,
            marker="o" if color == TEAL else "D",
            zorder=4,
            edgecolor="white",
            linewidth=0.6,
        )
        ax.annotate(
            f"{method} · {k}",
            xy,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            weight="bold",
            color=color,
            arrowprops={"arrowstyle": "-", "lw": 0.8, "color": color, "shrinkB": 4},
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 1},
        )
    ax.legend(loc="lower right", fontsize=8.5, ncol=2, frameon=False)
    ax.set_title(
        "Recall@k по статьям" if key == "recall" else "Доля фактов в контексте",
        loc="left",
        fontsize=11,
        color=NAVY,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel(
        "Средняя длина промпта, токены  ·  логарифмическая шкала",
        fontsize=9,
        color=NAVY,
        labelpad=7,
    )
    fig.savefig(OUT / f"{key}.png", dpi=240)
    plt.close(fig)


def recall_chart():
    rows = read("metrics.csv")
    front = read("pareto_recall.csv")
    fig, ax = plt.subplots(figsize=(11, 4.35))
    fig.subplots_adjust(left=0.077, right=0.984, bottom=0.18, top=0.858)
    ax.set_xscale("log")
    ax.set_xlim(95, 2100)
    ax.set_ylim(0.17, 1.10)
    ticks = [100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000]
    ax.set_xticks(ticks, labels=list(map(str, ticks)))
    ax.minorticks_off()
    ax.set_yticks([i / 10 for i in range(2, 11)])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_axisbelow(True)
    ax.grid(color="#dde4ea", lw=0.75)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=11)
    ax.set_ylabel("Recall@k", fontsize=12)
    ax.set_xlabel(
        "Средняя длина промпта, токены (логарифмическая шкала)", fontsize=11, labelpad=7
    )
    for k, color, shape in zip(
        [1, 2, 3, 5, 10],
        ["#8b64b3", "#2889af", "#4562ba", "#d76316", "#ad406d"],
        ["o", "s", "^", "D", "v"],
        strict=True,
    ):
        group = [r for r in rows if r["k"] == k]
        ax.scatter(
            [r["prompt"] for r in group],
            [r["recall"] for r in group],
            s=40,
            color=color,
            marker=shape,
            edgecolor="white",
            lw=0.5,
            label=f"k = {k}",
            zorder=3,
        )
    ax.plot(
        [r["prompt"] for r in front],
        [r["recall"] for r in front],
        lw=2.3,
        color=TEAL,
        label="Граница Парето",
    )
    ax.legend(
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        fontsize=11,
        columnspacing=1.5,
    )
    for method, k, title, x, y, color in [
        ("Transfer compact", 5, "Transfer compact · 95,49% / 273", 130, 1.054, TEAL),
        ("Transfer compact", 10, "Transfer compact · 98,72% / 478", 635, 1.054, TEAL),
        ("Transfer compact", 3, "k=3 · 87,86% / 190", 105, 0.816, TEAL),
        ("Hybrid", 5, "Гибрид · 80,73% / 315", 410, 0.798, AMBER),
        ("BM25", 5, "BM25 · 72,33% / 321", 410, 0.72, AMBER),
        ("BGE chunk", 5, "BGE · 67,42% / 957", 840, 0.51, AMBER),
        ("BGE", 5, "BGE со сжатием · 67,42% / 316", 350, 0.425, AMBER),
    ]:
        r = next(r for r in rows if r["method"] == method and r["k"] == k)
        ax.annotate(
            title,
            (r["prompt"], r["recall"]),
            xytext=(x, y),
            color=color,
            weight="bold",
            fontsize=10.4,
            va="center",
            bbox={"fc": "white", "ec": "none", "pad": 1},
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1},
        )
    fig.savefig(OUT / "recall.png", dpi=220)
    fig.savefig("report/pareto.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def draw():
    recall_chart()
    scatter(
        "fact",
        [
            ("Full adaptive", 5, -100, 12),
            ("Full filtered 3", 10, -70, -21),
            ("Focus auto", 10, -75, 10),
            ("Full chunk", 5, -54, -20),
            ("BGE chunk", 5, 6, -14),
        ],
        (0.04, 0.67),
    )


if __name__ == "__main__":
    draw()
