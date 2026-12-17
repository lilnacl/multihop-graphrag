"""Build the report and its standalone Overleaf archive from measured results."""

import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from assets import OUT
from charts import draw
from overview import draw as overview

ROOT = Path("report")


def build():
    draw()
    overview()
    with ZipFile(OUT / "overleaf.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in ("main.tex", "pareto.pdf"):
            archive.write(ROOT / name, name)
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
