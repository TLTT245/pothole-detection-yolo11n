"""Lọc khung hình kém trước khi nhận diện: nhòe (blur) và rung lắc mạnh.

Lý do: mô hình được huấn luyện trên ảnh tĩnh, rõ nét. Khung hình nhòe do rung/tốc độ làm vệt tối, bóng
và vết bẩn trông giống ổ gà -> báo nhầm. Bỏ qua các khung này (tracker vẫn giữ ID nhờ track_buffer).

- Độ nét  : phương sai Laplacian trên vùng mặt đường, so với trung vị của ~2 giây gần nhất
            (ngưỡng tương đối nên không phụ thuộc camera / độ phân giải).
- Rung lắc: dịch chuyển toàn khung giữa 2 khung liên tiếp (phase correlation), tính theo % chiều rộng.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


class FrameGate:
    def __init__(self, blur_ratio: float = 0.35, max_shift: float = 0.06, roi_top: float = 0.15,
                 history: int = 60, enabled: bool = True):
        self.blur_ratio, self.max_shift, self.roi_top, self.enabled = blur_ratio, max_shift, roi_top, enabled
        self.sharp_hist = deque(maxlen=history)
        self.prev = None
        self.stats = dict(total=0, blurry=0, shaky=0)
        self.last = dict(sharp=0.0, shift=0.0, ok=True, reason="")

    def _small(self, frame):
        h, w = frame.shape[:2]
        roi = frame[int(h * self.roi_top):, :]                   # chỉ xét vùng mặt đường
        k = 320 / max(roi.shape[:2])
        g = cv2.cvtColor(cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        return g

    def check(self, frame) -> bool:
        """True = khung đủ tốt để nhận diện."""
        self.stats["total"] += 1
        g = self._small(frame)
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        shift = 0.0
        if self.prev is not None and self.prev.shape == g.shape:
            (dx, dy), _ = cv2.phaseCorrelate(np.float32(self.prev), np.float32(g))
            shift = float(np.hypot(dx, dy)) / g.shape[1]
        self.prev = g
        med = float(np.median(self.sharp_hist)) if len(self.sharp_hist) >= 10 else None
        self.sharp_hist.append(sharp)
        ok, reason = True, ""
        if self.enabled:
            if med is not None and sharp < self.blur_ratio * med:
                ok, reason = False, "blur"
                self.stats["blurry"] += 1
            elif shift > self.max_shift:
                ok, reason = False, "shake"
                self.stats["shaky"] += 1
        self.last = dict(sharp=sharp, shift=shift, ok=ok, reason=reason)
        return ok

    def summary(self) -> str:
        s = self.stats
        return f"bỏ qua {s['blurry']} khung nhòe, {s['shaky']} khung rung / {s['total']} khung"


def in_roi(box, frame_h: int, roi_top: float) -> bool:
    """Ổ gà phải nằm trên mặt đường: tâm khung ở dưới đường roi_top (bỏ bầu trời, xe phía xa, chữ trên ảnh)."""
    cy = (box[1] + box[3]) / 2
    return cy >= roi_top * frame_h
