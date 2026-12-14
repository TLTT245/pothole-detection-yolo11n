"""Chấm kết quả ghi nhận ổ gà trên VIDEO so với đáp án (tools/mark_video_gt.py) – khóa luận chương 5.

    python -m tools.eval_video_events --gt data/video_gt.csv --sessions outputs/2026*_Vidtest* --out outputs/video_eval.md

Mỗi phiên (outputs/<phiên>/ có potholes_raw.csv + session.json) là một lần chạy app trên một video với một mô hình /
bộ tham số. Mỗi ổ gà app ghi nhận = một SỰ KIỆN có khoảng [first_seen, last_seen] (đổi về giây trong video).

Ghép: sự kiện khớp ổ gà đáp án nếu hai khoảng thời gian giao nhau (nới thêm --tol giây mỗi phía); một sự kiện chỉ
ghép với ổ gà giao nhau nhiều nhất. Chỉ số:
  Recall sự kiện  = ổ gà đáp án có ≥ 1 sự kiện khớp / tổng ổ gà đáp án
  Báo nhầm        = sự kiện không khớp ổ gà nào (và số báo nhầm mỗi phút video)
  Ghi trùng       = sự kiện khớp một ổ gà ĐÃ được ghi trước đó (cùng ổ gà bị đếm 2 lần)
  Precision       = sự kiện khớp đúng (kể cả trùng) / tổng sự kiện
Giờ bắt đầu video lấy từ session.json (video_start_epoch, phiên mới) hoặc đọc lại từ file video (phiên cũ, --videos).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def video_info(session: Path, video_dirs: list[str]):
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    name = Path(meta.get("video") or meta.get("source", "").split(":", 1)[-1]).name
    base, dur = meta.get("video_start_epoch"), None
    path = Path(meta["video"]) if meta.get("video") else None
    if path is None or not path.exists():
        path = next((Path(d) / name for d in video_dirs if (Path(d) / name).exists()), None)
    if path is not None and path.exists():
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
        cap.release()
        if base is None:
            from app.video_meta import creation_time
            base = creation_time(path)[0]       # same function the app used -> same time base
    return name, base, dur, meta


def evaluate_session(session: Path, gt_rows: list[dict], tol: float, video_dirs: list[str], match: str = "best") -> dict:
    name, base, dur, meta = video_info(session, video_dirs)
    rows = [r for r in gt_rows if r["video"] == name]
    # ghi chú bắt đầu bằng "khong_chac" = vùng không chắc là ổ gà: không tính vào recall; sự kiện chỉ khớp vùng này
    # được bỏ qua (không đúng, không báo nhầm) – giống vùng "difficult/ignore" trong các bộ đánh giá phát hiện đối tượng
    unsure = lambda r: (r.get("note") or "").strip().lower().startswith("khong_chac")
    gts = [(int(r["gt_id"]), float(r["t_start"]), float(r["t_end"])) for r in rows if not unsure(r)]
    gts_u = [(int(r["gt_id"]), float(r["t_start"]), float(r["t_end"])) for r in rows if unsure(r)]
    ev = []
    for r in read_csv(session / "potholes_raw.csv"):
        b = base or 0.0
        s0, e0, tb = float(r["first_seen_epoch"]) - b, float(r["last_seen_epoch"]) - b, float(r["epoch"]) - b
        # match="best": chỉ dùng THỜI ĐIỂM GHI (lúc độ tin cậy cao nhất – thời điểm được ghép GPS và đưa lên bản đồ);
        # match="overlap": cả khoảng [lần đầu, lần cuối] (dễ dãi: một track kéo dài nhiều giây có thể "chạm" ổ gà khác)
        ev.append((r["pothole_id"], tb if match == "best" else s0, tb if match == "best" else e0, float(r["best_conf"]), s0, e0))
    ev.sort(key=lambda e: e[1])

    def best_match(s, e, cands):
        best, best_ov = None, 0.0
        for gid, gs, ge in cands:
            ov = min(e, ge + tol) - max(s, gs - tol)
            if ov >= 0 and (best is None or ov > best_ov):
                best, best_ov = gid, ov
        return best

    found, fp, dup, tp_ev, ign, details = set(), 0, 0, 0, 0, []
    for pid, s, e, c, s0, e0 in ev:
        best = best_match(s, e, gts)
        bu = best_match(s, e, gts_u) if best is None else None
        if best is None and bu is not None:
            ign += 1; kind = f"bỏ qua (vùng không chắc #{bu})"
        elif best is None:
            fp += 1; kind = "báo nhầm"
        elif best in found:
            dup += 1; tp_ev += 1; kind = f"trùng #{best}"
        else:
            found.add(best); tp_ev += 1; kind = f"đúng #{best}"
        details.append({"session": session.name, "event": pid, "t_first": round(s0, 2), "t_last": round(e0, 2), "t_best": round(s, 2),
                        "best_conf": c, "result": kind})
    missed = [gid for gid, _, _ in gts if gid not in found]
    # phiên cũ không ghi tên mô hình trong session.json: thư mục phiên có dạng <thời điểm>_<video>_<mô hình>
    weights = meta.get("weights") or session.name.split(f"_{Path(name).stem}_", 1)[-1]
    return {"session": session.name, "video": name, "weights": weights,
            "params": f"hits≥{meta.get('min_hits')}, dur≥{meta.get('min_duration_s')}s, conf̄≥{meta.get('min_mean_conf')}",
            "gt": len(gts), "gt_unsure": len(gts_u), "events": len(ev), "ignored": ign,
            "found": len(found), "missed": missed, "fp": fp, "dup": dup, "tp_ev": tp_ev,
            "recall": len(found) / len(gts) if gts else float("nan"),
            "precision": tp_ev / (len(ev) - ign) if len(ev) - ign else float("nan"),
            "fp_per_min": fp / (dur / 60) if dur else float("nan"), "minutes": dur / 60 if dur else float("nan"),
            "time_base_ok": base is not None, "details": details}


def pct(x):
    return "–" if x != x else f"{100 * x:.1f}".replace(".", ",")


def num(x, nd=2):
    return "–" if x != x else f"{x:.{nd}f}".replace(".", ",")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--sessions", nargs="+", required=True, help="thư mục phiên (cho phép glob)")
    ap.add_argument("--videos", nargs="*", default=[".", "CAM_CODE"], help="nơi tìm file video của phiên cũ")
    ap.add_argument("--tol", type=float, default=0.5, help="nới khoảng thời gian (giây)")
    ap.add_argument("--match", choices=["best", "overlap"], default="best",
                    help="best = thời điểm ghi của sự kiện phải nằm trong khoảng của ổ gà (mặc định); overlap = hai khoảng giao nhau")
    ap.add_argument("--out", default="outputs/video_eval.md")
    a = ap.parse_args()
    gt_rows = read_csv(a.gt)
    sessions = sorted({Path(p) for s in a.sessions for p in glob.glob(s) if (Path(p) / "potholes_raw.csv").exists()})
    if not sessions:
        raise SystemExit("không có phiên nào có potholes_raw.csv")
    res = [evaluate_session(s, gt_rows, a.tol, a.videos, a.match) for s in sessions]
    L = ["# Đánh giá ghi nhận ổ gà trên video (tự động tạo)", "",
         f"Đáp án: {a.gt}. " + (f"Sự kiện khớp ổ gà khi THỜI ĐIỂM GHI (lúc độ tin cậy cao nhất) nằm trong khoảng nhìn thấy ổ gà (nới ±{a.tol} s). "
         if a.match == "best" else f"Khớp khi khoảng thời gian giao nhau (nới ±{a.tol} s). ") +
         "Vùng 'không chắc' không tính vào recall; sự kiện chỉ khớp vùng này được bỏ qua và không tính vào precision.", "",
         "## Tổng hợp theo mô hình", "",
         "| Mô hình | Số video | Phút video | Ổ gà đáp án | Tìm thấy | Recall | Sự kiện | Bỏ qua | Báo nhầm | Báo nhầm/phút | Ghi trùng | Precision |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    by_w = {}
    for r in res:
        by_w.setdefault(r["weights"], []).append(r)
    for w, rs in by_w.items():
        g, f, e, ig, fp, dp, tp = (sum(r[k] for r in rs) for k in ("gt", "found", "events", "ignored", "fp", "dup", "tp_ev"))
        mins = sum(r["minutes"] for r in rs if r["minutes"] == r["minutes"])
        L.append(f"| {w} | {len(rs)} | {num(mins)} | {g} | {f} | {pct(f / g if g else float('nan'))} | {e} | {ig} | {fp} | "
                 f"{num(fp / mins if mins else float('nan'))} | {dp} | {pct(tp / (e - ig) if e - ig else float('nan'))} |")
    L += ["", "## Từng phiên", "",
          "| Phiên | Video | Mô hình | Tham số | Ổ gà đáp án (+ không chắc) | Sự kiện | Tìm thấy | Recall | Bỏ qua | Báo nhầm | Báo nhầm/phút | Ghi trùng | Precision |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        warn = "" if r["time_base_ok"] else " ⚠ không có giờ bắt đầu video"
        L.append(f"| {r['session']}{warn} | {r['video']} | {r['weights']} | {r['params']} | {r['gt']} (+{r['gt_unsure']}) | {r['events']} | "
                 f"{r['found']} | {pct(r['recall'])} | {r['ignored']} | {r['fp']} | {num(r['fp_per_min'])} | {r['dup']} | {pct(r['precision'])} |")
    L += ["", "## Chi tiết từng sự kiện", "", "| Phiên | Sự kiện | Từ (s) | Đến (s) | Thời điểm ghi (s) | conf cao nhất | Kết quả |", "|---|---|---|---|---|---|---|"]
    for r in res:
        for d in r["details"]:
            L.append(f"| {d['session']} | {d['event']} | {d['t_first']} | {d['t_last']} | {d['t_best']} | {d['best_conf']} | {d['result']} |")
        if r["missed"]:
            L.append(f"| {r['session']} | bỏ sót | | | | | ổ gà {', '.join('#' + str(m) for m in r['missed'])} |")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(Path(a.out).with_suffix(".csv"), "w", encoding="utf-8", newline="") as fh:
        keys = [k for k in res[0] if k not in ("details", "missed")]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: r[k] for k in keys} for r in res)
    print("\n".join(L[:L.index("## Chi tiết từng sự kiện")]))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
