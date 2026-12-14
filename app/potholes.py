"""Ghi nhận từng ổ gà theo ID tracking: mỗi ổ gà một dòng trong potholes_raw.csv + một ảnh.

Một track chỉ được ghi khi đã xuất hiện ít nhất `min_hits` lần với confidence >= ngưỡng (giảm báo nhầm thoáng qua)
và được "chốt" khi không còn thấy trong `lost_after` giây. Thời điểm ghi = lúc confidence cao nhất (epoch UTC),
dùng để ghép với GPS (app/make_map.py).
"""
from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

FIELDS = ["pothole_id", "track_id", "time_utc", "time_local", "epoch", "first_seen_epoch", "last_seen_epoch",
          "hits", "best_conf", "x1", "y1", "x2", "y2", "frame_w", "frame_h", "image"]


class PotholeLogger:
    def __init__(self, out_dir: Path, source: str, min_hits: int = 5, lost_after: float = 1.5, time_offset: float = 0.0,
                 min_duration: float = 0.3, min_mean_conf: float = 0.4):
        """Một track chỉ được ghi là ổ gà khi: >= min_hits lần thấy, kéo dài >= min_duration giây và độ tin cậy
        trung bình >= min_mean_conf. Báo nhầm do rung/nhòe thường chỉ lóe lên 1–2 khung với độ tin cậy thấp."""
        self.dir = Path(out_dir)
        (self.dir / "potholes").mkdir(parents=True, exist_ok=True)
        self.min_hits, self.lost_after, self.offset = min_hits, lost_after, time_offset
        self.min_duration, self.min_mean_conf = min_duration, min_mean_conf
        self.rejected = 0
        self.confirmed: dict = {}      # track_id -> số thứ tự ổ gà (cấp ngay khi đủ điều kiện)
        self.tracks: dict = {}
        self.next_id = 1
        self.count = 0
        self._lock = threading.Lock()
        self._f = open(self.dir / "potholes_raw.csv", "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()
        meta = dict(source=source, started_epoch=time.time(), started_local=datetime.now().isoformat(timespec="seconds"),
                    utc_offset_hours=round(datetime.now().astimezone().utcoffset().total_seconds() / 3600, 2),
                    min_hits=min_hits, lost_after_s=lost_after, time_offset_s=time_offset,
                    min_duration_s=min_duration, min_mean_conf=min_mean_conf)
        (self.dir / "session.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_meta(self, **kw) -> None:
        """Bổ sung thông tin phiên vào session.json (vd. giờ bắt đầu video, mô hình) để đánh giá về sau."""
        f = self.dir / "session.json"
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta.update(kw)
        f.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def update(self, frame, boxes, t: float, conf: float) -> None:
        """boxes: (x1, y1, x2, y2, score, track_id); t: epoch (giây) của frame."""
        with self._lock:
            for b in boxes:
                if len(b) < 6 or b[5] < 0 or b[4] < conf:
                    continue
                x1, y1, x2, y2, s, tid = b
                tr = self.tracks.get(tid)
                if tr is None:
                    tr = self.tracks[tid] = dict(first=t, hits=0, best=-1.0, conf_sum=0.0)
                tr["hits"] += 1
                tr["conf_sum"] += s
                tr["last"] = t
                if s > tr["best"]:
                    tr.update(best=s, best_t=t, box=(x1, y1, x2, y2), frame=frame)  # giữ tham chiếu, không copy
                if tid not in self.confirmed and self._passes(tr):   # đủ điều kiện -> cấp số ổ gà ngay
                    self.confirmed[tid] = self.next_id
                    self.next_id += 1
            for tid in [k for k, v in self.tracks.items() if t - v["last"] > self.lost_after]:
                self._finalize(tid)

    def _passes(self, tr) -> bool:
        return (tr["hits"] >= self.min_hits and tr["last"] - tr["first"] >= self.min_duration
                and tr["conf_sum"] / tr["hits"] >= self.min_mean_conf)

    def label(self, tid):
        """Số ổ gà (P0001…) nếu track đã được xác nhận, None nếu chưa (để vẽ khác màu trên video)."""
        pid = self.confirmed.get(tid)
        return f"P{pid:04d}" if pid else None

    def _finalize(self, tid) -> None:
        tr = self.tracks.pop(tid)
        if tid not in self.confirmed:
            self.rejected += 1
            return
        pid = self.confirmed[tid]
        img = tr["frame"].copy()
        x1, y1, x2, y2 = map(int, tr["box"])
        h, w = img.shape[:2]
        th = max(2, round(max(h, w) / 400))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), th)
        cv2.putText(img, f"P{pid:04d} {tr['best']:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 1200), (0, 0, 255), th, cv2.LINE_AA)
        k = min(1.0, 960 / max(h, w))
        if k < 1:
            img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        name = f"potholes/P{pid:04d}.jpg"
        cv2.imwrite(str(self.dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        te = tr["best_t"] + self.offset
        self._w.writerow(dict(
            pothole_id=f"P{pid:04d}", track_id=tid,
            time_utc=datetime.fromtimestamp(te, timezone.utc).isoformat(timespec="milliseconds"),
            time_local=datetime.fromtimestamp(te).isoformat(timespec="milliseconds"),
            epoch=round(te, 3), first_seen_epoch=round(tr["first"], 3), last_seen_epoch=round(tr["last"], 3),
            hits=tr["hits"], best_conf=round(tr["best"], 3), x1=x1, y1=y1, x2=x2, y2=y2, frame_w=w, frame_h=h, image=name))
        self._f.flush()
        self.count += 1

    def close(self) -> None:
        with self._lock:
            for tid in list(self.tracks):
                self._finalize(tid)
            self._f.close()
