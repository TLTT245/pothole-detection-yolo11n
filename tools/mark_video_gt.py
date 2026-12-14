"""Đánh dấu ĐÁP ÁN cho video: mỗi ổ gà thật = khoảng thời gian nó nhìn thấy được trên video.

    python -m tools.mark_video_gt Vidtest1.mp4 --gt data/video_gt.csv

Phím:  SPACE chạy/dừng · A / D lùi / tiến 1 khung (khi dừng) · J / L lùi / tiến 2 giây · , / . giảm / tăng tốc độ
       S = ổ gà BẮT ĐẦU thấy rõ · E = KẾT THÚC (ra khỏi khung hình) -> ghi 1 dòng · U = xóa dòng vừa ghi
       N = ghi chú cho dòng vừa ghi (nhập trong cửa sổ dòng lệnh) · Q / ESC = lưu và thoát
Quy ước (ghi vào khóa luận): chỉ đánh dấu ổ gà đúng QUY TẮC GÁN NHÃN; bắt đầu = lúc người xem nhận ra được ổ gà;
vũng nước / chỗ vá / nắp cống KHÔNG đánh dấu. Đánh dấu khi xem video GỐC, chưa xem kết quả mô hình.
Nhiều video dùng chung một file CSV (cột video = tên file).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

FIELDS = ["video", "gt_id", "t_start", "t_end", "note"]


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--gt", default="data/video_gt.csv")
    ap.add_argument("--width", type=int, default=1100, help="chiều rộng cửa sổ hiển thị")
    a = ap.parse_args()
    vpath, gt_path = Path(a.video), Path(a.gt)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise SystemExit(f"không mở được {vpath}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    rows = load(gt_path)
    mine = [r for r in rows if r["video"] == vpath.name]
    next_id = 1 + max([int(r["gt_id"]) for r in mine] or [0])
    start, paused, speed, frame, t = None, True, 1.0, None, 0.0
    win = "GT - SPACE chay/dung, S bat dau, E ket thuc, U xoa, Q luu"
    print(f"{vpath.name}: {total} khung, {fps:.1f} fps, đã có {len(mine)} ổ gà trong {gt_path}")

    def read_at(idx=None):
        nonlocal frame, t
        if idx is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, idx)))
        ok, f = cap.read()
        if ok:
            frame, t = f, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        return ok

    read_at(0)
    while True:
        if not paused:
            for _ in range(max(1, int(round(speed))) if speed >= 1 else 1):
                if not read_at():
                    paused = True
                    break
        img = frame.copy()
        h, w = img.shape[:2]
        k = a.width / w
        img = cv2.resize(img, (a.width, int(h * k)))
        n_here = sum(1 for r in mine if float(r["t_start"]) <= t <= float(r["t_end"]))
        txt = f"t={t:7.2f}s  frame {int(cap.get(cv2.CAP_PROP_POS_FRAMES))}/{total}  x{speed:g}  marked={len(mine)}  visible_gt={n_here}"
        if start is not None:
            txt += f"  START at {start:.2f}s (press E)"
        cv2.rectangle(img, (0, 0), (a.width, 30), (0, 0, 0), -1)
        cv2.putText(img, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255) if start is not None else (255, 255, 255), 1)
        cv2.imshow(win, img)
        delay = 1 if paused else max(1, int(1000 / fps / max(speed, 0.1)))
        key = cv2.waitKey(30 if paused else delay) & 0xFF
        if key in (ord("q"), 27):
            break
        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        if key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            paused = True; read_at(pos + 1)
        elif key == ord("a"):
            paused = True; read_at(pos - 1)
        elif key == ord("l"):
            read_at(pos + int(2 * fps))
        elif key == ord("j"):
            read_at(pos - int(2 * fps))
        elif key == ord("."):
            speed = min(8.0, speed * 2)
        elif key == ord(","):
            speed = max(0.25, speed / 2)
        elif key == ord("s"):
            start = t
            print(f"  bắt đầu {t:.2f}s")
        elif key == ord("e") and start is not None:
            r = {"video": vpath.name, "gt_id": next_id, "t_start": round(min(start, t), 2),
                 "t_end": round(max(start, t), 2), "note": ""}
            rows.append(r); mine.append(r); next_id += 1; start = None
            save(gt_path, rows)
            print(f"  ổ gà #{r['gt_id']}: {r['t_start']}–{r['t_end']}s (đã lưu)")
        elif key == ord("u") and mine:
            r = mine.pop(); rows.remove(r); next_id -= 1
            save(gt_path, rows)
            print(f"  đã xóa #{r['gt_id']}")
        elif key == ord("n") and mine:
            mine[-1]["note"] = input(f"Ghi chú cho #{mine[-1]['gt_id']}: ").strip()
            save(gt_path, rows)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    save(gt_path, rows)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Đã lưu {len(mine)} ổ gà của {vpath.name} vào {gt_path}")


if __name__ == "__main__":
    main()
