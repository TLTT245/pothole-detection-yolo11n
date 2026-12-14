"""Trích khung hình từ video đi xe máy để gán nhãn (Roboflow) và huấn luyện lại mô hình.

Mục tiêu: bổ sung đúng loại ảnh mô hình đang yếu – ảnh nhòe do tốc độ, rung lắc, góc nhìn từ xe máy –
cả ảnh CÓ ổ gà (để tăng Recall khi chạy xe) lẫn ảnh KHÔNG có ổ gà nhưng bị báo nhầm (hard negative).

    python -m tools.extract_frames video1.MOV video2.MOV --out data/moto_frames --every 0.5
    python -m tools.extract_frames video.MOV --out data/moto_hardneg --session outputs/<phiên>   # chỉ lấy khung quanh các ổ gà đã ghi

- Bỏ khung gần trùng (dHash) để không gán nhãn lặp.
- Tên file ghi kèm điểm độ nét (sharp) – nên giữ cả khung nét lẫn khung hơi nhòe.
- Ảnh từ cùng một video phải nằm chung train HOẶC valid HOẶC test (không chia ngẫu nhiên từng ảnh) để tránh rò rỉ.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def dhash(img, size=8):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten()).tobytes()


def hamming(a, b):
    return int(np.unpackbits(np.frombuffer(a, np.uint8) ^ np.frombuffer(b, np.uint8)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=0.5, help="lấy 1 khung mỗi N giây")
    ap.add_argument("--min-hamming", type=int, default=6, help="bỏ khung giống khung đã lấy (dHash < N)")
    ap.add_argument("--session", default=None,
                    help="thư mục phiên outputs/... của chính video này: chỉ lấy khung ±1 s quanh các ổ gà đã ghi "
                         "(xem lại để tìm báo nhầm làm hard negative)")
    ap.add_argument("--max-side", type=int, default=1280)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    windows = None
    if a.session:
        from datetime import datetime  # noqa: F401
        rows = list(csv.DictReader(open(Path(a.session) / "potholes_raw.csv", encoding="utf-8")))
        start = min(float(r["first_seen_epoch"]) for r in rows) if rows else 0
        windows = [(float(r["first_seen_epoch"]) - start - 1, float(r["last_seen_epoch"]) - start + 1) for r in rows]
    n_total = 0
    for v in a.videos:
        cap = cv2.VideoCapture(v)
        if not cap.isOpened():
            print("Không mở được", v); continue
        stem, last_t, kept = Path(v).stem, -1e9, []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t - last_t < a.every:
                continue
            if windows is not None and not any(lo <= t <= hi for lo, hi in windows):
                continue
            last_t = t
            h = dhash(f)
            if any(hamming(h, k) < a.min_hamming for k in kept[-50:]):
                continue
            kept.append(h)
            k = min(1.0, a.max_side / max(f.shape[:2]))
            if k < 1:
                f = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            sharp = cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            cv2.imwrite(str(out / f"{stem}_t{t:07.2f}_sharp{sharp:05.0f}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n_total += 1
        print(f"{v}: {len(kept)} khung")
    print("Tổng:", n_total, "khung ->", out)


if __name__ == "__main__":
    main()
