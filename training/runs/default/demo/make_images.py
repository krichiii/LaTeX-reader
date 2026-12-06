"""Build check images the model never trained on, plus a few test-split images."""

import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from PIL import Image, ImageOps

OUT = Path(__file__).parent / "images"
OUT.mkdir(exist_ok=True)

FORMULAS = {
    "quadratic": r"x=\frac{-b\pm\sqrt{b^{2}-4ac}}{2a}",
    "euler": r"e^{i\pi}+1=0",
    "gauss": r"\int_{-\infty}^{\infty}e^{-x^{2}}dx=\sqrt{\pi}",
    "sum": r"\sum_{n=1}^{\infty}\frac{1}{n^{2}}=\frac{\pi^{2}}{6}",
    "einstein": r"E=mc^{2}",
}


def render(latex, fontset, dpi, path):
    figure = plt.figure(figsize=(8, 2))
    figure.text(0.05, 0.5, f"${latex}$", fontsize=14, math_fontfamily=fontset, va="center")
    figure.savefig(path, dpi=dpi, facecolor="white")
    plt.close(figure)


truth = {}
for name, latex in FORMULAS.items():
    for fontset, dpi in (("cm", 100), ("cm", 300), ("stix", 100), ("dejavusans", 100)):
        file = OUT / f"{name}_{fontset}_{dpi}.png"
        render(latex, fontset, dpi, file)
        truth[file.name] = latex

dark = OUT / "quadratic_cm_100_dark.png"
ImageOps.invert(Image.open(OUT / "quadratic_cm_100.png").convert("RGB")).save(dark)
truth[dark.name] = FORMULAS["quadratic"]

table = pq.read_table(Path(__file__).parents[3] / "data" / "test.parquet").slice(0, 6)
for index, row in enumerate(table.to_pylist()):
    file = OUT / f"dataset_{index}.png"
    Image.open(io.BytesIO(row["image"]["bytes"])).save(file)
    truth[file.name] = row["text"]

Image.new("RGB", (300, 100), "white").save(OUT / "blank.png")
(OUT.parent / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
print(len(truth), "images")
