"""Generate native TikZ charts and a standalone XeLaTeX project."""

import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from assets import OUT
from charts import draw, read
from overview import draw as overview

ROOT = Path("report")


def chart(metric):
    rows = read("metrics.csv")
    front = read(f"pareto_{metric}.csv")
    recall = metric == "recall"

    def x(cost):
        return 13 + 149 * math.log(cost / 100) / math.log(2000 / 100)

    def y(ratio):
        return 11 + 44 * (ratio - (0.2 if recall else 0)) / (0.8 if recall else 0.64)

    def point(r):
        return f"({x(r['prompt']):.2f},{y(r[metric]):.2f})"

    lines = [
        r"\begin{tikzpicture}[x=1mm,y=1mm,every node/.style={font=\fontsize{8}{10}\selectfont,text=muted}]",
        r"\path[use as bounding box] (0,-3) rectangle (172,66);",
    ]
    for pct in range(20, 101, 20) if recall else range(0, 61, 15):
        lines.append(
            rf"\draw[border] (13,{y(pct / 100):.2f}) -- (162,{y(pct / 100):.2f});"
        )
        lines.append(rf"\node[anchor=east] at (13,{y(pct / 100):.2f}) {{{pct}\%}};")
    for value in [100, 150, 200, 300, 500, 750, 1000, 1500, 2000]:
        lines.append(rf"\draw[border] ({x(value):.2f},11) -- ({x(value):.2f},55);")
        lines.append(rf"\node at ({x(value):.2f},7) {{{value}}};")
    lines += [
        r"\node at (87,0){Средняя длина промпта, токены};",
        r"\node[anchor=west,text=navy] at (12,62){\textbf{"
        + ("Recall@k по статьям" if recall else "Доля фактов в контексте")
        + "}};",
        r"\fill[muted!55] (85,62) circle (.85mm); \node[anchor=west] at (87,62){Конфигурации};",
        r"\draw[teal,thick] (123,62) -- (130,62); \node[anchor=west] at (131,62){Граница Парето};",
    ]
    lines.extend(r"\fill[muted!43] " + point(r) + " circle (.66mm);" for r in rows)
    lines.append(
        r"\draw[teal,line width=1.1pt] " + " -- ".join(point(r) for r in front) + ";"
    )
    lines.extend(r"\fill[teal] " + point(r) + " circle (.8mm);" for r in front)
    tags = (
        [
            ("Transfer compact", 5, 48, 55),
            ("Transfer compact", 10, 119, 54),
            ("BM25", 5, 94, 37),
            ("BGE chunk", 5, 141, 31),
            ("Graph", 5, 81, 24),
        ]
        if recall
        else [
            ("Full adaptive", 5, 61, 54),
            ("Full filtered 3", 10, 144, 46),
            ("Focus auto", 10, 41, 40),
            ("BGE chunk", 5, 142, 21),
        ]
    )
    for name, k, lx, ly in tags:
        r = next(r for r in rows if r["method"] == name and r["k"] == k)
        color = "teal" if r in front else "orange"
        lines.append(rf"\draw[{color}] {point(r)} -- ({lx},{ly});")
        lines.append(rf"\fill[{color}] {point(r)} circle (1mm);")
        lines.append(
            rf"\node[text={color},fill=white,inner sep=1.4pt] at ({lx},{ly}) {{\textbf{{{name} · {k}}}}};"
        )
    lines.append(r"\end{tikzpicture}\par")
    (ROOT / "figures" / f"{metric}.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def build():
    draw()
    overview()
    chart("recall")
    chart("fact")
    with ZipFile(OUT / "overleaf.zip", "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and (
                path.suffix in {".tex", ".ttf"}
                or path.name in {"LICENSE_DEJAVU", "latexmkrc"}
            ):
                archive.write(path, path.relative_to(ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        if shutil.which("tectonic"):
            cmd = ["tectonic", "--outdir", tmp, "main.tex"]
        else:
            cmd = [
                "latexmk",
                "-xelatex",
                "-halt-on-error",
                f"-outdir={tmp}",
                "main.tex",
            ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        shutil.copyfile(Path(tmp) / "main.pdf", OUT / "report.pdf")


if __name__ == "__main__":
    build()
