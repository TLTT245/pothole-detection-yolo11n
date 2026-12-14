"""Suy luận (CPU) một mô hình trên tập test Huế, lưu ảnh vẽ khung + thống kê TP/FP/FN từng ảnh.

Dùng để chọn ảnh minh họa cho Hình 2 và phân tích lỗi. Không dùng để lựa chọn mô hình.
    python -m tools.test_predictions --weights models/best.pt --out paper/fig2_candidates
"""
import argparse, csv, json, sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import match_image, xywhn_to_xyxyn  # noqa: E402

GT, TP, FP, LOW = (0, 200, 0), (255, 120, 0), (0, 0, 255), (0, 165, 255)  # BGR


def draw(img, gt, preds, conf_fixed):
    h, w = img.shape[:2]
    th = max(2, round(max(h, w) / 400))
    for x1, y1, x2, y2 in gt:
        cv2.rectangle(img, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), GT, th)
    for (x1, y1, x2, y2), s, ok in preds:
        col = (TP if ok else FP) if s >= conf_fixed else LOW
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(img, p1, p2, col, th)
        fs = max(0.5, max(h, w) / 1400)
        cv2.putText(img, f"{s:.2f}", (p1[0], max(15, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--hue-root", default=str(ROOT / "data" / "hue_clean"))
    ap.add_argument("--test-set", default=str(ROOT / "kaggle_outputs/nb03/paper_results/test_set_report/test_set.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf-fixed", type=float, default=0.5)
    ap.add_argument("--conf-draw", type=float, default=0.25)
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    ids = json.loads(Path(a.test_set).read_text(encoding="utf-8"))["image_ids"]
    rows, tot = [], dict(tp=0, fp=0, fn=0)
    for rel in ids:
        name = Path(rel).name
        ip = Path(a.hue_root) / "images" / name
        lp = Path(a.hue_root) / "labels" / (Path(name).stem + ".txt")
        lines = [l.split() for l in lp.read_text().splitlines() if l.strip()] if lp.exists() else []
        gt = xywhn_to_xyxyn([[float(v) for v in l[1:5]] for l in lines]) if lines else np.zeros((0, 4))
        r = model.predict(str(ip), imgsz=640, conf=a.conf_draw, iou=0.7, device="cpu", verbose=False)[0]
        b = r.boxes.xyxyn.numpy() if len(r.boxes) else np.zeros((0, 4))
        s = r.boxes.conf.numpy() if len(r.boxes) else np.zeros(0)
        keep = s >= a.conf_fixed
        tpf, _ = match_image(b[keep], s[keep], gt)
        order = np.argsort(-s[keep])
        flags = {int(np.where(keep)[0][order[k]]): bool(tpf[k]) for k in range(len(order))}
        preds = [(b[i], float(s[i]), flags.get(i, False)) for i in range(len(s))]
        tp, fp = int(tpf.sum()), int((~tpf).sum())
        fn = len(gt) - tp
        tot["tp"] += tp; tot["fp"] += fp; tot["fn"] += fn
        img = draw(cv2.imread(str(ip)), gt, preds, a.conf_fixed)
        cv2.imwrite(str(out / "images" / name), img)
        rows.append(dict(image=name, n_gt=len(gt), tp=tp, fp=fp, fn=fn,
                         low_conf=int(((s >= a.conf_draw) & (s < a.conf_fixed)).sum()),
                         max_conf=round(float(s.max()), 3) if len(s) else 0.0))
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    p = tot["tp"] / max(1, tot["tp"] + tot["fp"]); rc = tot["tp"] / max(1, tot["tp"] + tot["fn"])
    neg_fa = sum(1 for r in rows if r["n_gt"] == 0 and r["fp"] > 0)
    summ = dict(weights=a.weights, conf_fixed=a.conf_fixed, **tot, precision=round(p, 4), recall=round(rc, 4),
                neg_images=sum(1 for r in rows if r["n_gt"] == 0), neg_false_alarm=neg_fa)
    (out / "summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(summ)


if __name__ == "__main__":
    main()
