"""Kiểm thử bộ lọc khung hình (app/quality.py FrameGate) bằng lỗi NHÂN TẠO có đáp án biết trước (khóa luận Mục 4.7).

    python -m tools.test_frame_gate --videos Vidtest1.mp4 Vidtest2.mp4 Vidtest3.mp4 Vidtest4.mp4 --out reports/test_frame_gate.md

Trên video thật, cứ mỗi --every khung chọn 1 khung để làm hỏng, luân phiên: nhòe chuyển động (lọc nhân tuyến tính
dài L điểm ảnh theo phương ngang/dọc, L = 9, 15, 25 trên ảnh rộng 720) và rung (dịch cả khung đi 5% hoặc 10% chiều rộng).
Đo: tỷ lệ khung hỏng bị bộ lọc bắt; tỷ lệ khung SẠCH bị bỏ nhầm (không tính khung ngay sau khung bị dịch, vì từ khung
đó trở lại vị trí cũ cũng là một cú dịch thật). Thêm: số khung bị bỏ trên video gốc chưa làm hỏng.
Tham số bộ lọc giữ như mặc định của app (blur_ratio 0,35; max_shift 0,06; roi_top 0,15).
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.quality import FrameGate  # noqa: E402

KINDS = ["blur9", "shift5", "blur15", "shift10", "blur25"]


def motion_blur(f, L, vertical):
    k = np.zeros((L, L), np.float32)
    if vertical:
        k[:, L // 2] = 1.0 / L
    else:
        k[L // 2, :] = 1.0 / L
    return cv2.filter2D(f, -1, k)


def shift(f, frac):
    h, w = f.shape[:2]
    M = np.float32([[1, 0, frac * w], [0, 1, 0.3 * frac * h]])
    return cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def run(video: Path, every: int, corrupt: bool):
    cap = cv2.VideoCapture(str(video))
    g = FrameGate()
    res, k, j = [], 0, 0
    after_shift = False
    while True:
        ok, f = cap.read()
        if not ok:
            break
        kind = "clean_after_shift" if after_shift else "clean"
        after_shift = False
        if corrupt and k >= 30 and k % every == 0:      # 30 khung đầu để bộ lọc có trung vị tham chiếu
            kind = KINDS[j % len(KINDS)]; j += 1
            if kind.startswith("blur"):
                f = motion_blur(f, int(kind[4:]), vertical=(j % 2 == 0))
            else:
                f = shift(f, int(kind[5:]) / 100); after_shift = True
        res.append((kind, g.check(f)))
        k += 1
    cap.release()
    return res


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", default=["Vidtest1.mp4", "Vidtest2.mp4", "Vidtest3.mp4", "Vidtest4.mp4"])
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--out", default="reports/test_frame_gate.md")
    a = ap.parse_args()
    tot, rej = Counter(), Counter()
    base_tot = base_rej = 0
    for v in a.videos:
        p = ROOT / v if (ROOT / v).exists() else ROOT / "CAM_CODE" / v
        for kind, ok in run(p, a.every, True):
            tot[kind] += 1; rej[kind] += (not ok)
        b = run(p, a.every, False)
        base_tot += len(b); base_rej += sum(not ok for _, ok in b)
    names = {"blur9": "Nhòe chuyển động, nhân 9 px", "blur15": "Nhòe chuyển động, nhân 15 px",
             "blur25": "Nhòe chuyển động, nhân 25 px", "shift5": "Rung: dịch 5% chiều rộng",
             "shift10": "Rung: dịch 10% chiều rộng", "clean": "Khung sạch (bỏ nhầm)",
             "clean_after_shift": "Khung sạch ngay sau khung bị dịch"}
    L = ["# Kiểm thử bộ lọc khung hình bằng lỗi nhân tạo (tự động tạo)", "",
         f"Video: {', '.join(a.videos)}; làm hỏng 1/{a.every} khung (sau 30 khung đầu), luân phiên 5 loại lỗi. "
         "Tham số bộ lọc mặc định của app.", "",
         "| Loại khung | Số khung | Bị bộ lọc bỏ | Tỷ lệ bỏ |", "|---|---|---|---|"]
    for kind in KINDS + ["clean", "clean_after_shift"]:
        if tot[kind]:
            L.append(f"| {names[kind]} | {tot[kind]} | {rej[kind]} | {100 * rej[kind] / tot[kind]:.1f}% |".replace(".", ","))
    L.append(f"| Video gốc, không làm hỏng | {base_tot} | {base_rej} | {100 * base_rej / base_tot:.1f}% |".replace(".", ","))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
