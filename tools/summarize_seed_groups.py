"""Gộp báo cáo src.analysis của nhiều seed thành bảng trung bình ± độ lệch chuẩn theo cấu hình.

Ví dụ (TN5, test 80 ảnh):
    python -m tools.summarize_seed_groups --configs TN5_0 TN5_1 TN5_2 --seeds 42 123 2026 \
        --pattern "preds/tn5/{cfg}_s{seed}_test80.json" --out reports/p3_tn5_mean.md
Chỉ đọc file dự đoán đã có; không tạo số liệu mới.
"""
from __future__ import annotations

import argparse
import statistics as st
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS_COND = ["* (tất cả)", "có nước (ướt / vũng / ổ gà đọng nước)", "mặt đường ướt", "có vũng nước",
               "ổ gà đọng nước", "khô, rõ (không gắn nhãn)", "nhòe / rung", "thiếu sáng"]


def fmt(v):
    m = st.mean(v); s = st.stdev(v) if len(v) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", required=True)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--conditions", default="data/conditions.csv")
    ap.add_argument("--bins", default="configs/size_bins.json")
    ap.add_argument("--title", default="Recall theo điều kiện ảnh và kích thước ổ gà")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    preds = [f"{c}#{s}=" + a.pattern.format(cfg=c, seed=s) for c in a.configs for s in a.seeds]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "r.md"
        subprocess.run([sys.executable, "-m", "src.analysis", "report", "--bins", a.bins, "--conditions",
                        a.conditions, "--preds", *preds, "--out", str(tmp)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
        lines = tmp.read_text(encoding="utf-8").splitlines()

    cond, size, meta = defaultdict(list), defaultdict(list), {}
    section = None
    for l in lines:
        if l.startswith("## "):
            section = "size" if "kích thước" in l else "cond"
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) != 8 or "#" not in c[0]:
            continue
        cfg = c[0].split("#")[0]
        if section == "size":   # Mô hình | Nhóm | Diện tích | Ổ gà | Tìm thấy | Recall | Hộp | Precision
            size[(cfg, c[1])].append(float(c[5].replace(",", "."))); meta[("s", c[1])] = c[3]
        else:                   # Mô hình | Điều kiện | Ảnh | Ổ gà | Recall | Precision | Ảnh nền | Báo nhầm
            cond[(cfg, c[1])].append(float(c[4].replace(",", "."))); meta[("c", c[1])] = (c[2], c[3])

    out = [f"# {a.title} (trung bình ± độ lệch chuẩn qua seed {', '.join(a.seeds)}, %)", "",
           "## Recall theo điều kiện ảnh", "",
           "| Điều kiện | Ảnh | Ổ gà | " + " | ".join(a.configs) + " |",
           "|---|---|---|" + "---|" * len(a.configs)]
    for g in GROUPS_COND:
        if ("c", g) not in meta:
            continue
        n_img, n_gt = meta[("c", g)]
        out.append(f"| {g} | {n_img} | {n_gt} | " + " | ".join(fmt(cond[(c, g)]) for c in a.configs) + " |")
    out += ["", "## Recall theo kích thước ổ gà", "",
            "| Nhóm | Ổ gà | " + " | ".join(a.configs) + " |", "|---|---|" + "---|" * len(a.configs)]
    for g in ("nhỏ", "vừa", "lớn"):
        if ("s", g) in meta:
            out.append(f"| {g} | {meta[('s', g)]} | " + " | ".join(fmt(size[(c, g)]) for c in a.configs) + " |")
    Path(ROOT / a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
