"""Detection metrics computed from raw predictions, independent of Ultralytics' reporting.

Why: Ultralytics `val` reports Precision/Recall at the confidence that maximises F1 over the
validation curve, NOT at a fixed threshold. The paper states P/R/F1 at confidence 0.5, so they are
computed here explicitly:
  - a prediction (score >= conf) is TP if IoU >= iou_thr with a not-yet-matched ground-truth box;
    predictions are processed by decreasing score (greedy, standard VOC/COCO matching);
  - P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R).
mAP@50 is threshold-free (area under the P-R curve over all scores); we take the official value
from Ultralytics and also recompute AP50 here as a cross-check (101-point interpolation, same as
Ultralytics).
"""
from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between boxes a (n,4) and b (m,4) in xyxy (any consistent units)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def xywhn_to_xyxyn(boxes) -> np.ndarray:
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)


def ap_from_arrays(scores, tp, n_gt) -> float:
    """AP (101-point interpolation, as Ultralytics) from pooled prediction scores / TP flags and the GT count.
    Module-level so that bootstrap resampling can reuse per-image matches without re-matching."""
    scores, tp = np.asarray(scores, float), np.asarray(tp, bool)
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    o = np.argsort(-scores, kind="stable")
    tpc = np.cumsum(tp[o])
    fpc = np.cumsum(~tp[o])
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def prf_from_arrays(scores, tp, n_gt, conf=0.5) -> tuple[float, float, float]:
    """Precision, Recall, F1 at a fixed confidence from pooled scores / TP flags."""
    scores, tp = np.asarray(scores, float), np.asarray(tp, bool)
    keep = scores >= conf
    TP = int(tp[keep].sum())
    FP = int(keep.sum()) - TP
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / n_gt if n_gt else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def match_gt(pred_xyxy, scores, gt_xyxy, iou_thr=0.5, conf=0.5):
    """Same greedy matching as match_image, seen from the ground-truth side.

    Only predictions with score >= conf are used. Returns (gt_matched bool[n_gt], pred_tp bool[n_kept],
    kept_pred_xyxy) - needed for per-size recall (which GT boxes were found)."""
    pred_xyxy = np.asarray(pred_xyxy, float).reshape(-1, 4)
    scores = np.asarray(scores, float)
    gt_xyxy = np.asarray(gt_xyxy, float).reshape(-1, 4)
    keep = scores >= conf
    pred_xyxy, scores = pred_xyxy[keep], scores[keep]
    order = np.argsort(-scores)
    pred_xyxy = pred_xyxy[order]
    gt_hit = np.zeros(len(gt_xyxy), bool)
    tp = np.zeros(len(pred_xyxy), bool)
    if len(gt_xyxy) and len(pred_xyxy):
        ious = iou_matrix(pred_xyxy, gt_xyxy)
        for k in range(len(pred_xyxy)):
            cand = np.where(~gt_hit & (ious[k] >= iou_thr))[0]
            if len(cand):
                j = cand[np.argmax(ious[k, cand])]
                gt_hit[j] = True
                tp[k] = True
    return gt_hit, tp, pred_xyxy


def match_image(pred_xyxy, scores, gt_xyxy, iou_thr=0.5) -> np.ndarray:
    """Return TP flags for predictions sorted by decreasing score (greedy matching).

    Because matching is greedy by score, the TP flags of the top-k predictions do not depend on
    lower-scored ones, so metrics at any confidence threshold can be read from one pass.
    """
    order = np.argsort(-np.asarray(scores))
    tp = np.zeros(len(order), dtype=bool)
    if len(gt_xyxy) == 0 or len(order) == 0:
        return tp, np.asarray(scores)[order]
    ious = iou_matrix(np.asarray(pred_xyxy)[order], np.asarray(gt_xyxy))
    used = np.zeros(len(gt_xyxy), dtype=bool)
    for k in range(len(order)):
        cand = np.where(~used & (ious[k] >= iou_thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[k, cand])]
            used[j] = True
            tp[k] = True
    return tp, np.asarray(scores)[order]


class DetectionAccumulator:
    """Collects per-image matches; then metrics at any confidence threshold."""

    def __init__(self, iou_thr=0.5):
        self.iou_thr = iou_thr
        self.scores, self.tps, self.img_idx = [], [], []
        self.n_gt_per_img = []

    def add(self, pred_xyxy, scores, gt_xyxy):
        tp, sc = match_image(pred_xyxy, scores, gt_xyxy, self.iou_thr)
        i = len(self.n_gt_per_img)
        self.n_gt_per_img.append(len(gt_xyxy))
        self.scores.append(sc)
        self.tps.append(tp)
        self.img_idx.append(np.full(len(sc), i))

    def _cat(self):
        if not self.scores:
            return np.zeros(0), np.zeros(0, bool), np.zeros(0, int)
        return np.concatenate(self.scores), np.concatenate(self.tps), np.concatenate(self.img_idx)

    @property
    def n_gt(self):
        return int(sum(self.n_gt_per_img))

    def at_conf(self, conf: float) -> dict:
        s, tp, im = self._cat()
        keep = s >= conf
        TP = int(tp[keep].sum())
        FP = int((~tp[keep]).sum())
        FN = self.n_gt - TP
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / self.n_gt if self.n_gt else 0.0
        F1 = 2 * P * R / (P + R) if P + R else 0.0
        n_gt = np.asarray(self.n_gt_per_img)
        neg_imgs = np.where(n_gt == 0)[0]
        pos_imgs = np.where(n_gt > 0)[0]
        fired = set(im[keep].tolist())
        hit = set(im[keep & tp].tolist())
        return {
            "conf": conf, "TP": TP, "FP": FP, "FN": FN,
            "precision": P, "recall": R, "f1": F1,
            # image-level views (useful for the reviewer's question on negatives)
            "negative_images": int(len(neg_imgs)),
            "negative_images_with_false_alarm": int(sum(1 for i in neg_imgs if i in fired)),
            "positive_images": int(len(pos_imgs)),
            "positive_images_with_any_tp": int(sum(1 for i in pos_imgs if i in hit)),
            "fp_on_negative_images": int(sum(1 for s_, t_, i_ in zip(s[keep], tp[keep], im[keep])
                                             if not t_ and n_gt[i_] == 0)),
        }

    def ap50(self) -> float:
        s, tp, _ = self._cat()
        return ap_from_arrays(s, tp, self.n_gt)

    def sweep(self, lo=0.05, hi=0.95, step=0.05) -> list[dict]:
        return [self.at_conf(round(c, 3)) for c in np.arange(lo, hi + 1e-9, step)]
