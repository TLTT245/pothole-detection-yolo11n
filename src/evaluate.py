"""Evaluate one trained model on one YOLO dataset split.

    python -m src.evaluate --weights best.pt --data exp_data/hue_val_decision/data.yaml --split val \
                           --out eval.json [--device cpu]

Returns/stores:
  ultralytics : official mAP@50, mAP@50-95, and Ultralytics' own P/R (taken at its max-F1 confidence)
  fixed_conf  : TP/FP/FN, Precision, Recall, F1 at the fixed confidence (default 0.5), IoU>=0.5,
                plus image-level false alarms on negative images
  ap50_check  : AP50 recomputed from the same predictions (sanity check vs Ultralytics)
  best_f1_conf: threshold sweep (information only; never used to tune on the test set)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from data_tools.common import parse_label_file, write_json
from .metrics import DetectionAccumulator, xywhn_to_xyxyn

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_images(data_yaml: str | Path, split: str) -> list[Path]:
    d = yaml.safe_load(open(data_yaml, encoding="utf-8"))
    base = Path(d.get("path", Path(data_yaml).parent))
    p = Path(d[split])
    p = p if p.is_absolute() else base / p
    if p.suffix == ".txt":
        return [Path(x.strip()) for x in open(p, encoding="utf-8") if x.strip()]
    return sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_EXT)


def label_of(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def _id_map(data_yaml, split) -> dict:
    """file name -> image_id, from the listing written next to the data set (files_<split>.json), if any."""
    from data_tools.common import read_json
    root = Path(data_yaml).parent
    for name in (f"files_{split}.json", "files_val.json", "files_test.json"):
        f = root / name
        if f.exists():
            return {r["file"]: r["image_id"] for r in read_json(f)}
    return {}


def evaluate(weights, data_yaml, split="val", imgsz=640, device=None, conf_fixed=0.5, iou_match=0.5,
             nms_iou=0.7, batch=16, plots_dir=None, preds_out=None, preds_min_conf=0.01) -> dict:
    """preds_out: if given, every image's ground truth and predictions (score >= preds_min_conf, normalised xyxy)
    are written there as JSON -> pooled / bootstrap / per-size / per-condition analyses without re-running."""
    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(str(weights))
    kw = dict(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, conf=0.001, iou=nms_iou,
              verbose=False, plots=plots_dir is not None)
    if device is not None:
        kw["device"] = device
    if plots_dir is not None:
        plots_dir = Path(plots_dir).resolve()
        kw.update(project=str(plots_dir.parent), name=plots_dir.name, exist_ok=True)
    m = model.val(**kw)
    ul = {"precision_at_maxF1": float(m.box.mp), "recall_at_maxF1": float(m.box.mr),
          "map50": float(m.box.map50), "map50_95": float(m.box.map)}

    imgs = split_images(data_yaml, split)
    acc = DetectionAccumulator(iou_match)
    pkw = dict(imgsz=imgsz, conf=0.001, iou=nms_iou, max_det=300, verbose=False, stream=True)
    if device is not None:
        pkw["device"] = device
    ids = _id_map(data_yaml, split) if preds_out else {}
    per_image = []
    for k in range(0, len(imgs), batch):
        chunk = [str(p) for p in imgs[k:k + batch]]
        for path, r in zip(chunk, model.predict(chunk, **pkw)):
            boxes, _ = parse_label_file(label_of(Path(path)))
            gt = xywhn_to_xyxyn([b[1:] for b in boxes]) if boxes else np.zeros((0, 4))
            pb = r.boxes.xyxyn.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
            ps = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
            acc.add(pb, ps, gt)
            if preds_out:
                keep = ps >= preds_min_conf
                name = Path(path).name
                per_image.append({
                    "file": name, "image_id": ids.get(name, name), "hw": list(r.orig_shape),
                    "gt": np.round(gt, 5).tolist(),
                    "pred": [[*np.round(b, 5).tolist(), round(float(s), 4)] for b, s in zip(pb[keep], ps[keep])]})
    if preds_out:
        write_json(preds_out, {"weights": str(weights), "data": str(data_yaml), "split": split,
                               "iou_match": iou_match, "min_conf": preds_min_conf, "images": per_image})
    sweep = acc.sweep()
    best = max(sweep, key=lambda d: d["f1"])
    return {
        "weights": str(weights), "data": str(data_yaml), "split": split, "images": len(imgs),
        "gt_boxes": acc.n_gt, "imgsz": imgsz, "nms_iou": nms_iou, "iou_match": iou_match,
        "ultralytics": ul,
        "fixed_conf": acc.at_conf(conf_fixed),
        "ap50_check": acc.ap50(),
        "best_f1_conf": {"conf": best["conf"], "f1": best["f1"], "precision": best["precision"],
                         "recall": best["recall"]},
        "sweep": [{k: d[k] for k in ("conf", "precision", "recall", "f1", "TP", "FP", "FN")} for d in sweep],
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--out")
    ap.add_argument("--preds-out", help="also write per-image predictions (JSON) for src.analysis")
    a = ap.parse_args()
    res = evaluate(a.weights, a.data, a.split, a.imgsz, a.device, a.conf, preds_out=a.preds_out)
    if a.out:
        write_json(a.out, res)
    fc = res["fixed_conf"]
    print(f"mAP50={res['ultralytics']['map50']:.4f} (check {res['ap50_check']:.4f}) | "
          f"conf={fc['conf']}: P={fc['precision']:.4f} R={fc['recall']:.4f} F1={fc['f1']:.4f} "
          f"TP={fc['TP']} FP={fc['FP']} FN={fc['FN']}")


if __name__ == "__main__":
    main()
