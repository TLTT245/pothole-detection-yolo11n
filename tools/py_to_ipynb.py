"""Convert percent-format scripts (# %% / # %% [markdown]) to .ipynb without extra dependencies.

    python tools/py_to_ipynb.py kaggle/*.py
"""
import json
import sys
from pathlib import Path


def convert(src: Path) -> Path:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
        elif text.strip():
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                          "source": text.splitlines(keepends=True)})

    for line in src.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        elif kind is not None:
            buf.append(line)
    flush()
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}}}
    dst = src.with_suffix(".ipynb")
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return dst


if __name__ == "__main__":
    for a in sys.argv[1:]:
        for p in sorted(Path().glob(a)) if "*" in a else [Path(a)]:
            print("wrote", convert(p))
