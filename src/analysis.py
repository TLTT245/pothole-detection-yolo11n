"""Phân tích theo KÍCH THƯỚC ổ gà và theo ĐIỀU KIỆN ảnh (khóa luận mục 3.9–3.10), từ file dự đoán JSON.

1) Chốt ngưỡng kích thước MỘT LẦN, chỉ từ nhãn (không nhìn kết quả mô hình):
    python -m src.analysis bins --labels data/hue_clean/labels --out configs/size_bins.json
   -> 3 nhóm nhỏ / vừa / lớn, mỗi nhóm 1/3 số ổ gà Huế (theo diện tích hộp / diện tích ảnh).

2) Báo cáo (so sánh nhiều mô hình trên cùng tập ảnh):
    python -m src.analysis report --bins configs/size_bins.json --conditions data/conditions.csv \
        --preds "TN2=results_cv/runs/yolo11n__F?_P0000_*__s42/preds_test_fold.json" \
                "R50_50=results_cv/runs/yolo11n__F?_P0130_H0130__s42/preds_test_fold.json" \
        --out results_cv/summary/analysis.md
   Mỗi --preds là TÊN=mẫu_đường_dẫn (glob); nhiều file của cùng một tên (vd. 5 fold) được gộp lại.
   File dự đoán do src.evaluate (--preds-out), notebook 05 (preds_test_fold.json) hoặc tools/dump_preds.py tạo ra.

Điều kiện ảnh: data/conditions.csv (cột key = tên file không đuôi, vd. hue_0007; tags = các nhãn cách nhau bằng ';'),
tạo bằng tools/condition_sheet.py. Ảnh không có nhãn điều kiện nào được xếp vào nhóm "khô, rõ".
"""
from __future__ import annotations

import argparse
import re
import sys
import glob
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_tools.common import parse_label_file, read_csv, read_json, write_json
from .metrics import match_gt


def img_key(image_id: str) -> str:
    """Tên ảnh không đuôi; bỏ tiền tố mã băm '0123456789_' mà bộ dữ liệu trên Kaggle thêm vào."""
    return re.sub(r"^[0-9a-f]{10}_", "", Path(image_id).stem)

BIN_NAMES = ["nhỏ", "vừa", "lớn"]
WATER_TAGS = {"wet", "puddle", "water_pothole"}
TAG_NAMES = {"wet": "mặt đường ướt", "puddle": "có vũng nước", "water_pothole": "ổ gà đọng nước",
             "blur": "nhòe / rung", "dark": "thiếu sáng", "web": "ảnh báo chí / mạng xã hội", "water_any": "có nước (ướt / vũng / ổ gà đọng nước)", "": "khô, rõ (không gắn nhãn)"}


def box_areas(xyxy) -> np.ndarray:
    b = np.asarray(xyxy, float).reshape(-1, 4)
    return np.clip(b[:, 2] - b[:, 0], 0, 1) * np.clip(b[:, 3] - b[:, 1], 0, 1)


# ------------------------------------------------------------------ bins
def make_bins(label_dirs: list[str], out: Path, ids_file: str | None = None):
    keep = None
    if ids_file:
        keep = {Path(i).stem for i in (read_json(ids_file)["image_ids"] if ids_file.endswith(".json")
                                       else [r["image_id"] for r in read_csv(ids_file)])}
    areas = []
    for d in label_dirs:
        for f in sorted(Path(d).glob("*.txt")):
            if keep is not None and f.stem not in keep:
                continue
            boxes, _ = parse_label_file(f)
            areas += [b[3] * b[4] for b in boxes]
    areas = np.asarray(areas)
    edges = np.quantile(areas, [1 / 3, 2 / 3]).tolist()
    rep = {"metric": "box area / image area", "edges": edges, "labels": BIN_NAMES, "n_boxes": int(len(areas)),
           "source": [str(d) for d in label_dirs], "ids_filter": ids_file,
           "note": "tertiles of ground-truth box areas, fixed before looking at any model result"}
    write_json(out, rep)
    return rep


def bin_of(area, edges):
    return int(np.searchsorted(edges, area, side="right"))


# ------------------------------------------------------------------ report
def load_preds(pattern: str) -> list[dict]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"không có file nào khớp {pattern}")
    ims = []
    for f in files:
        ims += read_json(f)["images"]
    return ims


def load_tags(path: str | None) -> dict:
    if not path:
        return {}
    out = {}
    for r in read_csv(path):
        tags = [t.strip() for t in (r.get("tags") or "").replace(",", ";").split(";") if t.strip()]
        tags = [t for t in tags if t not in ("normal", "water_any")]
        if WATER_TAGS & set(tags):  # nhóm gộp: ảnh có nước dưới bất kỳ dạng nào
            tags.append("water_any")
        out[r["key"].strip()] = tags
    return out


def analyse(images: list[dict], edges, tags: dict, conf: float, iou: float) -> dict:
    size = {b: defaultdict(int) for b in range(len(edges) + 1)}
    cond = defaultdict(lambda: defaultdict(int))
    for im in images:
        gt = np.asarray(im["gt"], float).reshape(-1, 4)
        p = np.asarray(im["pred"], float).reshape(-1, 5)
        hit, tp, kept = match_gt(p[:, :4], p[:, 4], gt, iou, conf)
        for a, h in zip(box_areas(gt), hit):
            s = size[bin_of(a, edges)]
            s["gt"] += 1
            s["found"] += int(h)
        for a, t in zip(box_areas(kept), tp):
            s = size[bin_of(a, edges)]
            s["pred"] += 1
            s["pred_tp"] += int(t)
        key = img_key(im["image_id"])
        for tg in (tags.get(key) or [""]) + ["*"]:
            c = cond[tg]
            c["images"] += 1
            c["gt"] += len(gt)
            c["found"] += int(hit.sum())
            c["pred"] += len(tp)
            c["pred_tp"] += int(tp.sum())
            if len(gt) == 0:
                c["neg_images"] += 1
                c["neg_fa"] += int(len(tp) > 0)
    return {"size": size, "cond": cond, "n_images": len(images)}


def _r(a, b):
    return f"{100 * a / b:.1f}".replace(".", ",") if b else "–"


def report(models: dict, edges, tags: dict, conf: float, iou: float, bins_info: dict) -> str:
    res = {name: analyse(ims, edges, tags, conf, iou) for name, ims in models.items()}
    e = [0.0] + list(edges) + [1.0]
    rng = [f"{100 * e[i]:.2f}–{100 * e[i + 1]:.2f}%".replace(".", ",") for i in range(len(e) - 1)]
    L = ["# Phân tích theo kích thước và điều kiện ảnh (tự động tạo)", "",
         f"Ngưỡng confidence {conf}, IoU ≥ {iou}. Kích thước = diện tích hộp / diện tích ảnh; ngưỡng chia nhóm cố định từ "
         f"{bins_info.get('n_boxes', '?')} ổ gà ({bins_info.get('note', '')}).", "",
         "## Theo kích thước ổ gà", "",
         "Recall = số ổ gà (nhãn) của nhóm được tìm thấy; Precision = trong các hộp dự đoán có kích thước thuộc nhóm, tỷ lệ hộp đúng.", "",
         "| Mô hình | Nhóm | Diện tích | Ổ gà | Tìm thấy | Recall | Hộp dự đoán | Precision |", "|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        for b, s in r["size"].items():
            L.append(f"| {name} | {BIN_NAMES[b] if b < len(BIN_NAMES) else b} | {rng[b]} | {s['gt']} | {s['found']} | "
                     f"{_r(s['found'], s['gt'])} | {s['pred']} | {_r(s['pred_tp'], s['pred'])} |")
    if tags:
        L += ["", "## Theo điều kiện ảnh", "",
              "Một ảnh có thể mang nhiều nhãn điều kiện (được tính ở mỗi nhóm). '*' = toàn bộ ảnh.", "",
              "| Mô hình | Điều kiện | Ảnh | Ổ gà | Recall | Precision | Ảnh nền | Ảnh nền báo nhầm |", "|---|---|---|---|---|---|---|---|"]
        order = ["*", ""] + [t for t in TAG_NAMES if t] + sorted({t for v in tags.values() for t in v} - set(TAG_NAMES))
        for name, r in res.items():
            for tg in order:
                c = r["cond"].get(tg)
                if not c:
                    continue
                L.append(f"| {name} | {TAG_NAMES.get(tg, tg) if tg != '*' else '* (tất cả)'} | {c['images']} | {c['gt']} | "
                         f"{_r(c['found'], c['gt'])} | {_r(c['pred_tp'], c['pred'])} | {c['neg_images']} | {c['neg_fa']} |")
        n_tagged = len(set(tags) & {img_key(im['image_id']) for ims in models.values() for im in ims})
        L += ["", f"Số ảnh trong tập đánh giá có trong file điều kiện: {n_tagged}."]
    return "\n".join(L) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bins")
    b.add_argument("--labels", nargs="+", required=True, help="thư mục nhãn YOLO (.txt)")
    b.add_argument("--ids", help="chỉ dùng các ảnh này (test_set.json hoặc folds.csv)")
    b.add_argument("--out", default="configs/size_bins.json")
    r = sub.add_parser("report")
    r.add_argument("--preds", nargs="+", required=True, help="TÊN=glob của file dự đoán JSON")
    r.add_argument("--bins", default="configs/size_bins.json")
    r.add_argument("--conditions", help="data/conditions.csv (key, tags)")
    r.add_argument("--conf", type=float, default=0.5)
    r.add_argument("--iou", type=float, default=0.5)
    r.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "bins":
        rep = make_bins(a.labels, Path(a.out), a.ids)
        print(f"{rep['n_boxes']} ổ gà -> ngưỡng diện tích {[round(100 * x, 3) for x in rep['edges']]} (% ảnh) -> {a.out}")
        return
    bins = read_json(a.bins)
    models = {}
    for spec in a.preds:
        name, _, pat = spec.partition("=")
        if not pat:
            name, pat = Path(spec).stem, spec
        models[name] = load_preds(pat)
    md = report(models, bins["edges"], load_tags(a.conditions), a.conf, a.iou, bins)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
