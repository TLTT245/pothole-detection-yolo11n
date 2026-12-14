"""Kiểm tra lại rò rỉ giữa tập kiểm thử Huế 80 ảnh và mọi ảnh còn lại (368 ảnh Huế + 1.285 ảnh công khai).

    python -m tools.verify_test_leakage
-> reports/leakage_test80.md : số cặp trùng SHA-1, số cặp gần trùng dHash (Hamming ≤ 4 và ≤ 10),
   số nhóm ảnh dùng chung, và khoảng cách Hamming nhỏ nhất.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from data_tools.common import dhash_bits, dhash_hex, file_sha1, load_image

ROOT = Path(__file__).resolve().parents[1]
HUE = ROOT / "data" / "hue_clean" / "images"
PUB = ROOT / "data" / "public_clean" / "images"
TEST = ROOT / "kaggle_outputs" / "nb03" / "paper_results" / "test_set_report" / "test_set.json"
FOLDS = ROOT / "kaggle_outputs" / "05" / "20261209_0207" / "cv_prep" / "folds.csv"


def feats(paths):
    return [file_sha1(p) for p in paths], dhash_bits([dhash_hex(load_image(p)) for p in paths])


def hamming(a, b):
    return (a[:, None, :] != b[None, :, :]).sum(-1)


def main():
    test_ids = {Path(i).name for i in json.load(open(TEST, encoding="utf-8"))["image_ids"]}
    hue = sorted(HUE.glob("*.jpg")); pub = sorted(PUB.glob("*.jpg"))
    t = [p for p in hue if p.name in test_ids]; rest = [p for p in hue if p.name not in test_ids]
    st, bt = feats(t); sr, br = feats(rest); sp, bp = feats(pub)
    rows, pairs = [], []
    for name, s, b, n in (("Ảnh Huế còn lại (train/val)", sr, br, len(rest)), ("Ảnh công khai", sp, bp, len(pub))):
        h = hamming(bt, b)
        rows.append((name, n, len(set(st) & set(s)), int((h <= 4).sum()), int((h <= 10).sum()), int(h.min())))
        other = rest if b is br else pub
        for i, j in zip(*np.where(h <= 10)):
            pairs.append((t[i].name, other[j].name, int(h[i, j])))
    g = {r["image_id"].split("/")[-1]: r for r in csv.DictReader(open(FOLDS, encoding="utf-8"))}
    tg = {g[p.name]["group"] for p in t}; rg = {g[p.name]["group"] for p in rest}
    out = ["# Kiểm tra rò rỉ của tập kiểm thử 80 ảnh (tự động tạo)", "",
           f"Tập kiểm thử: {len(t)} ảnh thuộc {len(tg)} nhóm; so với {len(rest)} ảnh Huế còn lại ({len(rg)} nhóm) và {len(pub)} ảnh công khai. "
           f"Số nhóm ảnh dùng chung giữa tập kiểm thử và phần còn lại: {len(tg & rg)}.", "",
           "## Kết quả so khớp SHA-1 và dHash (64 bit)", "",
           "| So với | Số ảnh | Cặp trùng SHA-1 | Cặp dHash ≤ 4 | Cặp dHash ≤ 10 | Hamming nhỏ nhất |", "|---|---|---|---|---|---|"]
    out += [f"| {a} | {n} | {x} | {y} | {z} | {m} |" for a, n, x, y, z, m in rows]
    out += ["", "Các cặp có khoảng cách Hamming ≤ 10 (ảnh kiểm thử – ảnh khác – khoảng cách): " +
            "; ".join(f"{a} – {b} – {d}" for a, b, d in sorted(pairs, key=lambda x: x[2])) + "."]
    (ROOT / "reports" / "leakage_test80.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
