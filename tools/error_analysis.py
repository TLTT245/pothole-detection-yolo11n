"""Phân tích lỗi trên tập test Huế cho các mô hình đã huấn luyện (CPU, chỉ báo cáo – không dùng để lựa chọn).

- Recall theo kích thước ổ gà (diện tích khung ở ảnh đã thu nhỏ cạnh dài 640: nhỏ < 32², vừa 32²–96², lớn > 96²).
- FP (conf ≥ 0,5) nằm trên ảnh nền so với trên ảnh có ổ gà.
Ảnh được thu nhỏ cạnh dài 640 như khi đánh giá trên Kaggle; TP/FP tổng được in để đối chiếu với per_run_test.csv.
    python -m tools.error_analysis
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import iou_matrix, match_image, xywhn_to_xyxyn  # noqa: E402

RUNS = ROOT / "kaggle_outputs" / "nb02" / "results" / "runs"
TEST = ROOT / "kaggle_outputs" / "nb03" / "paper_results" / "test_set_report" / "test_set.json"
HUE = ROOT / "data" / "hue_clean"
CONFIGS = {"TN1_Public": "P0250_H0000", "TN2_Hue": "P0000_H0250", "TN3_50_50": "P0125_H0125",
           "S_50_50_2H": "P0250_H0250", "S_70_30_XL": "P0581_H0249"}
BINS = [("nhỏ", 0, 32 ** 2), ("vừa", 32 ** 2, 96 ** 2), ("lớn", 96 ** 2, 1e12)]
OUT = ROOT / "paper" / "error_analysis"


def load_test():
    """Tiền xử lý giống hệt notebook 01 (load_image + LANCZOS + JPEG q95) để khớp đánh giá trên Kaggle."""
    from data_tools.common import load_image
    from data_tools.make_experiment_data import _save_resized
    ids = json.loads(TEST.read_text(encoding="utf-8"))["image_ids"]
    tmp = OUT / "test_640"; tmp.mkdir(parents=True, exist_ok=True)
    items = []
    for rel in ids:
        name = Path(rel).name
        _save_resized(load_image(HUE / "images" / name), tmp / name, 640)
        img = cv2.imread(str(tmp / name))
        lp = HUE / "labels" / (Path(name).stem + ".txt")
        rows = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        gt = xywhn_to_xyxyn([[float(v) for v in r[1:5]] for r in rows]) if rows else np.zeros((0, 4))
        H, W = img.shape[:2]
        area = (gt[:, 2] - gt[:, 0]) * W * (gt[:, 3] - gt[:, 1]) * H if len(gt) else np.zeros(0)
        items.append((name, img, gt, area))
    return items


def main():
    from ultralytics import YOLO
    items = load_test()
    gt_bins = defaultdict(int)
    for _, _, gt, area in items:
        for lab, lo, hi in BINS:
            gt_bins[lab] += int(((area >= lo) & (area < hi)).sum())
    print("GT theo kích thước:", dict(gt_bins), "tổng", sum(gt_bins.values()))
    rows = []
    for cfg, did in CONFIGS.items():
        for seed in (42, 123, 2026):
            rd = RUNS / f"yolo11n__{did}__s{seed}"
            model = YOLO(str(rd / "weights" / "best.pt"))
            tp_bin, fp_neg, fp_pos, tp_all, neg_fa = defaultdict(int), 0, 0, 0, 0
            for name, img, gt, area in items:
                r = model.predict(img, imgsz=640, conf=0.5, iou=0.7, device="cpu", verbose=False)[0]
                b = r.boxes.xyxyn.numpy() if len(r.boxes) else np.zeros((0, 4))
                s = r.boxes.conf.numpy() if len(r.boxes) else np.zeros(0)
                tp, _ = match_image(b, s, gt)
                nfp = int((~tp).sum())
                if len(gt) == 0:
                    fp_neg += nfp; neg_fa += int(nfp > 0)
                else:
                    fp_pos += nfp
                tp_all += int(tp.sum())
                if len(gt) and len(b):   # gt nào được ghép (lặp lại ghép tham lam để lấy chỉ số gt)
                    order = np.argsort(-s); ious = iou_matrix(b[order], gt); used = np.zeros(len(gt), bool)
                    for k in range(len(order)):
                        c = np.where(~used & (ious[k] >= 0.5))[0]
                        if len(c):
                            used[c[np.argmax(ious[k, c])]] = True
                    for lab, lo, hi in BINS:
                        tp_bin[lab] += int((used & (area >= lo) & (area < hi)).sum())
            row = dict(config=cfg, seed=seed, TP=tp_all, FP_neg_images=fp_neg, FP_pos_images=fp_pos, neg_images_false_alarm=neg_fa)
            for lab, _, _ in BINS:
                row[f"recall_{lab}"] = round(tp_bin[lab] / max(1, gt_bins[lab]), 4)
            rows.append(row); print(row, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "error_analysis.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / "gt_size_bins.json").write_text(json.dumps(gt_bins, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
