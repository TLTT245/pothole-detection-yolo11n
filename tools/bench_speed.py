"""Đo tốc độ suy luận YOLO11n trên CPU (Mục 5.4.2): PyTorch so với OpenVINO, imgsz 480 / 640, cùng một đoạn video.

    python -m tools.bench_speed --weights models/yolo11n_TN4_1_s2026.pt --video Vidtest1.mp4 --frames 600
-> reports/bench_speed.md
Chỉ đo thời gian model.predict() cho từng khung (không gồm đọc video, vẽ, theo dõi); 10 khung đầu để khởi động không tính.
Bản OpenVINO được xuất tạm vào thư mục runs/bench_openvino/ (không ghi đè models/).
"""
from __future__ import annotations

import argparse
import platform
import shutil
import statistics as st
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def frames(video, n):
    cap = cv2.VideoCapture(str(video)); out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def bench(model, fr, imgsz, warm=10):
    for f in fr[:warm]:
        model.predict(f, imgsz=imgsz, conf=0.3, verbose=False, device="cpu")
    t = []
    for f in fr[warm:]:
        t0 = time.perf_counter(); model.predict(f, imgsz=imgsz, conf=0.3, verbose=False, device="cpu")
        t.append((time.perf_counter() - t0) * 1000)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/yolo11n_TN4_1_s2026.pt")
    ap.add_argument("--video", default="Vidtest1.mp4")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--out", default="reports/bench_speed.md")
    a = ap.parse_args()
    fr = frames(ROOT / a.video, a.frames + 10)
    h, w = fr[0].shape[:2]
    rows = []
    for imgsz in (480, 640):
        for backend in ("PyTorch (CPU)", "OpenVINO (CPU)"):
            if backend.startswith("PyTorch"):
                m = YOLO(str(ROOT / a.weights))
            else:
                d = ROOT / "runs" / "bench_openvino" / f"s{imgsz}"
                if not (d / "model_openvino_model").exists():
                    d.mkdir(parents=True, exist_ok=True); tmp = d / "model.pt"; shutil.copy(ROOT / a.weights, tmp)
                    YOLO(str(tmp)).export(format="openvino", imgsz=imgsz, half=False)
                m = YOLO(str(d / "model_openvino_model"), task="detect")
            t = bench(m, fr, imgsz)
            rows.append((backend, imgsz, len(t), st.mean(t), st.median(t), float(np.percentile(t, 95))))
            print(rows[-1], flush=True)
    import ultralytics, torch
    out = ["# Tốc độ suy luận trên CPU (tự động tạo)", "",
           f"Máy: {platform.processor() or 'CPU'}; Python {platform.python_version()}, Ultralytics {ultralytics.__version__}, PyTorch {torch.__version__}. "
           f"Mô hình {Path(a.weights).name}; video {a.video} ({w}×{h}), {len(fr) - 10} khung liên tiếp sau 10 khung khởi động; "
           "chỉ tính thời gian model.predict() (tiền xử lý + suy luận + NMS), ngưỡng 0,3.", "",
           "## Thời gian xử lý mỗi khung hình", "",
           "| Backend | imgsz | Số khung | Trung bình (ms) | Trung vị (ms) | P95 (ms) | Khung/giây (theo trung bình) |",
           "|---|---|---|---|---|---|---|"]
    for b, s, n, m_, md, p95 in rows:
        out.append(f"| {b} | {s} | {n} | {m_:.1f} | {md:.1f} | {p95:.1f} | {1000 / m_:.1f} |".replace(".", ","))
    (ROOT / a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
