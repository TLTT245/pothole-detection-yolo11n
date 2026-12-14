"""Trang HTML để NGƯỜI kiểm tra đáp án video (data/video_gt.csv) trước khi đưa kết quả vào khóa luận.

    python -m tools.review_video_gt --gt data/video_gt.csv --out outputs/video_gt_review
-> outputs/video_gt_review/index.html (mở bằng trình duyệt)

Mỗi dòng đáp án hiện 3 khung hình (đầu / giữa / cuối khoảng thời gian). Người kiểm tra:
  1) xem từng dòng: đúng là ổ gà theo quy tắc gán nhãn (Mục 2.2)? khoảng thời gian hợp lý? mức "không chắc" có đúng?
  2) xem lại toàn bộ video gốc (tổng khoảng 2 phút) để tìm ổ gà BỊ THIẾU trong đáp án;
  3) sửa trực tiếp data/video_gt.csv (hoặc dùng tools/mark_video_gt.py), rồi chạy lại tools/eval_video_events.py.
"""
from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def find_video(name: str) -> Path | None:
    for d in (ROOT, ROOT / "CAM_CODE"):
        if (d / name).exists():
            return d / name
    return None


def grab(path: Path, t: float, out: Path) -> None:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(n - 1, int(round(t * fps)))))
    ok, f = cap.read()
    cap.release()
    if ok:
        h, w = f.shape[:2]
        f = cv2.resize(f, (360, int(h * 360 / w)))
        cv2.rectangle(f, (0, 0), (110, 30), (0, 0, 0), -1)
        cv2.putText(f, f"{t:.1f} s", (6, 22), 0, 0.7, (0, 255, 255), 2)
        cv2.imwrite(str(out), f, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", default="data/video_gt.csv")
    ap.add_argument("--out", default="outputs/video_gt_review")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(ROOT / a.gt, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    cards = []
    for r in rows:
        v = find_video(r["video"])
        s, e = float(r["t_start"]), float(r["t_end"])
        imgs = []
        for tag, t in (("dau", s), ("giua", (s + e) / 2), ("cuoi", e)):
            fn = f"{Path(r['video']).stem}_{r['gt_id']}_{tag}.jpg"
            if v is not None:
                grab(v, t, out / fn)
            imgs.append(f'<img src="{fn}" loading="lazy">')
        unsure = (r.get("note") or "").lower().startswith("khong_chac")
        cls = "unsure" if unsure else "sure"
        cards.append(f'<div class="card {cls}"><div class="hd"><b>{html.escape(r["video"])} · #{r["gt_id"]}</b> '
                     f'{s:.1f}–{e:.1f} s · <span class="tag">{"không chắc" if unsure else "ổ gà"}</span><br>'
                     f'{html.escape(r.get("note") or "")}</div><div class="im">{"".join(imgs)}</div></div>')
    page = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Kiểm tra đáp án video</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#fafafa;color:#222}}
.card{{background:#fff;border:1px solid #ddd;border-left:6px solid #00b894;margin:12px 0;padding:10px;border-radius:6px}}
.card.unsure{{border-left-color:#f47230}} .hd{{margin-bottom:8px;line-height:1.5}} .tag{{font-weight:600}}
.im img{{width:240px;margin-right:6px;border-radius:4px}} code{{background:#eee;padding:1px 4px}}</style></head><body>
<h2>Kiểm tra đáp án video ({len(rows)} dòng)</h2>
<p>Đáp án này do Claude đánh dấu bằng cách xem khung hình mỗi 0,5 s của video gốc, trước khi xem kết quả mô hình trên các video Vidtest.
Viền xanh = ổ gà (tính vào recall); viền cam = vùng không chắc (bỏ qua khi chấm).<br>
Cần người kiểm tra: (1) mỗi dòng có đúng là ổ gà theo quy tắc gán nhãn không, khoảng thời gian có hợp lý không;
(2) xem lại toàn bộ video gốc để tìm ổ gà bị thiếu; (3) sửa <code>data/video_gt.csv</code> rồi chạy lại
<code>python -m tools.eval_video_events --gt data/video_gt.csv --sessions "outputs/eval_*" --out outputs/video_eval.md</code>.
Không sửa đáp án dựa trên kết quả mô hình.</p>
{"".join(cards)}</body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"-> {out / 'index.html'}")


if __name__ == "__main__":
    main()
