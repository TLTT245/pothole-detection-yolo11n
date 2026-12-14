"""Bộ phát hiện ổ gà dùng trọng số YOLO đã huấn luyện trên Kaggle (chạy CPU, không cần GPU NVIDIA)."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float, float]  # x1, y1, x2, y2 (pixel), score
TRACKER = Path(__file__).resolve().parent / "trackers" / "pothole_botsort.yaml"
MIN_CONF = 0.10   # dự đoán với ngưỡng thấp, lọc theo ngưỡng người dùng khi vẽ (đổi ngưỡng không cần chạy lại)


class Detector:
    def __init__(self, weights: str, imgsz: int = 640, device: str = "cpu", openvino: bool = False):
        from ultralytics import YOLO
        w = Path(weights)
        self.name = w.stem
        if not w.exists():
            raise FileNotFoundError(f"Không thấy file trọng số: {w}")
        if openvino:  # tăng tốc trên CPU/iGPU Intel; xuất một lần, lần sau dùng lại
            ov = w.with_name(w.stem + "_openvino_model")
            if not ov.exists():
                YOLO(str(w)).export(format="openvino", imgsz=imgsz)
            w = ov
        self.model = YOLO(str(w), task="detect")
        self.imgsz, self.device = imgsz, device
        self.last_ms = 0.0
        self(np.zeros((imgsz, imgsz, 3), np.uint8))  # khởi động (lần đầu chậm)

    def __call__(self, frame: np.ndarray) -> List[Box]:
        t = time.perf_counter()
        r = self.model.predict(frame, imgsz=self.imgsz, conf=MIN_CONF, iou=0.7, device=self.device, verbose=False)[0]
        self.last_ms = (time.perf_counter() - t) * 1000
        if not len(r.boxes):
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        return [(*map(float, b), float(c)) for b, c in zip(xyxy, conf)]

    def track(self, frame: np.ndarray, roi_top: float = 0.0) -> List[tuple]:
        """Phát hiện + theo dõi (BoT-SORT có bù chuyển động camera): trả về (x1, y1, x2, y2, score, track_id).

        roi_top: bỏ các khung có tâm nằm trên phần trên ảnh (bầu trời, xe phía xa) – không phải mặt đường.
        """
        t = time.perf_counter()
        r = self.model.track(frame, imgsz=self.imgsz, conf=MIN_CONF, iou=0.7, device=self.device,
                             persist=True, tracker=str(TRACKER), verbose=False)[0]
        self.last_ms = (time.perf_counter() - t) * 1000
        if not len(r.boxes):
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else [-1] * len(conf)
        h = frame.shape[0]
        return [(*map(float, b), float(c), int(i)) for b, c, i in zip(xyxy, conf, ids)
                if (b[1] + b[3]) / 2 >= roi_top * h]


class AsyncDetector:
    """Chạy phát hiện ở luồng riêng trên frame mới nhất (video trực tiếp không bị giật khi CPU chậm)."""

    def __init__(self, det: Detector, use_track: bool = False, on_result=None, gate=None, roi_top: float = 0.0):
        """use_track: dùng tracker (gán ID); on_result(frame, boxes, t): gọi sau mỗi lần phát hiện (vd. ghi ổ gà);
        gate: FrameGate – bỏ qua khung nhòe/rung; roi_top: chỉ nhận ổ gà ở vùng mặt đường."""
        self.det = det
        self.use_track = use_track
        self.on_result = on_result
        self.gate, self.roi_top = gate, roi_top
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._seq = -1
        self._time = 0.0
        self._result: Tuple[int, List[Box]] = (-1, [])
        self._stop = threading.Event()
        self._new = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def submit(self, frame: np.ndarray, seq: int, t: Optional[float] = None) -> None:
        with self._lock:
            self._frame, self._seq, self._time = frame, seq, (t if t is not None else time.time())
        self._new.set()

    def result(self) -> Tuple[int, List[Box]]:
        with self._lock:
            return self._result

    def _loop(self):
        while not self._stop.is_set():
            if not self._new.wait(0.2):
                continue
            self._new.clear()
            with self._lock:
                f, s, t = self._frame, self._seq, self._time
            if f is None:
                continue
            if self.gate is not None and not self.gate.check(f):
                with self._lock:
                    self._result = (s, [])      # khung nhòe/rung: không nhận diện, không vẽ khung cũ
                continue
            boxes = self.det.track(f, self.roi_top) if self.use_track else self.det(f)
            if self.on_result:
                self.on_result(f, boxes, t)
            with self._lock:
                self._result = (s, boxes)

    def stop(self):
        self._stop.set()
        self._t.join(2)


CONFIRMED, CANDIDATE = (0, 0, 255), (0, 165, 255)   # BGR: đỏ = ổ gà đã xác nhận, cam = phát hiện chưa xác nhận


def draw(img: np.ndarray, boxes: List[Box], conf: float, header: str = "", label_of=None) -> Tuple[np.ndarray, int]:
    """Vẽ khung ổ gà có score >= conf. Trả về (ảnh, số khung đã vẽ).

    label_of(track_id) -> "P0001" nếu ổ gà đã được xác nhận (ghi vào danh sách), None nếu chưa.
    Có label_of: ổ gà đã xác nhận = khung ĐỎ đậm + số ổ gà; phát hiện thoáng qua chưa xác nhận = khung CAM mảnh + "?".
    """
    h, w = img.shape[:2]
    th = max(2, round(max(h, w) / 500))
    n = 0
    for b in boxes:
        x1, y1, x2, y2, s = b[:5]
        tid = b[5] if len(b) > 5 else -1
        if s < conf:
            continue
        n += 1
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        pid = label_of(tid) if (label_of and tid >= 0) else None
        if label_of is None:
            col, thick, label = CONFIRMED, th, (f"ID {tid}  {s:.2f}" if tid >= 0 else f"pothole {s:.2f}")
        elif pid:
            col, thick, label = CONFIRMED, th + 1, f"{pid}  {s:.2f}"
        else:
            col, thick, label = CANDIDATE, max(1, th - 1), f"? {s:.2f}"
        cv2.rectangle(img, p1, p2, col, thick)
        fs = max(0.5, max(h, w) / 1600)
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y = max(tht + 4, p1[1])
        cv2.rectangle(img, (p1[0], y - tht - 6), (p1[0] + tw + 6, y), col, -1)
        cv2.putText(img, label, (p1[0] + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    if header:
        bar = max(28, round(h / 30))
        cv2.rectangle(img, (0, 0), (w, bar), (0, 0, 0), -1)
        cv2.putText(img, header.replace("{n}", str(n)), (8, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                    bar / 50, (0, 255, 255), 1, cv2.LINE_AA)
    return img, n
