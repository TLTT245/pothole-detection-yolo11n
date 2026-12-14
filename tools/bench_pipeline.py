"""Đo hiệu năng CẢ HỆ THỐNG (khóa luận Mục 4.7): chạy app.main ở chế độ video như khi dùng thật
(lọc khung + YOLO + theo dõi + ghi nhận + vẽ + ghi video), đo tốc độ khung/giây, CPU và RAM.

    python -m tools.bench_pipeline --video Vidtest1.mp4 --out reports/bench_pipeline_<ten_may>.md

Mặc định chạy 3 cấu hình: PyTorch imgsz 640, PyTorch imgsz 480, OpenVINO imgsz 640 (bản OpenVINO được xuất một lần
cạnh file .pt). Mỗi cấu hình chạy --repeat lần, lấy trung bình. Chạy trên máy demo, đóng các chương trình nặng khác.
Khung/giây = số khung đã xử lý / thời gian xử lý (từ dòng log cuối của app, không gồm thời gian nạp mô hình).
CPU % = tổng mức dùng CPU của tiến trình app chia cho số luồng logic (100% = dùng hết CPU); RAM = bộ nhớ thường trú lớn nhất.
"""
from __future__ import annotations

import argparse
import platform
import re
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
FPS_RE = re.compile(r"frame (\d+)/(\d+) \(([\d.]+) frame/s\)")


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def run_once(video: str, weights: str, imgsz: int, openvino: bool, save: bool) -> dict:
    cmd = [sys.executable, "-m", "app.main", "video", video, "--weights", weights, "--imgsz", str(imgsz), "--no-show"]
    if openvino:
        cmd.append("--openvino")
    if save:
        cmd.append("--save")
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    proc = psutil.Process(p.pid)
    ncpu = psutil.cpu_count(logical=True)
    cpu, rss, lines = [], [], []
    import threading

    def reader():
        for line in p.stdout:
            lines.append(line)
    th = threading.Thread(target=reader, daemon=True); th.start()
    proc.cpu_percent(None)
    while p.poll() is None:
        time.sleep(0.5)
        try:
            procs = [proc] + proc.children(recursive=True)
            cpu.append(sum(q.cpu_percent(None) for q in procs) / ncpu)
            rss.append(sum(q.memory_info().rss for q in procs) / 2**20)
        except psutil.Error:
            pass
    th.join(timeout=5)
    wall = time.time() - t0
    fps = [float(m.group(3)) for l in lines for m in [FPS_RE.search(l)] if m]
    if p.returncode != 0 or not fps:
        tail = "".join(lines[-15:])
        raise SystemExit(f"app lỗi (mã {p.returncode}) hoặc không có dòng log tốc độ:\n{tail}")
    busy = cpu[2:] or cpu           # bỏ ~1 s đầu (nạp mô hình)
    return {"fps": fps[-1], "cpu": st.mean(busy), "cpu_max": max(busy), "rss": max(rss) if rss else float("nan"),
            "wall": wall}


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="Vidtest1.mp4")
    ap.add_argument("--weights", default="models/yolo11n_TN4_1_s2026.pt")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--save", action="store_true", help="bật ghi video/ảnh như khi dùng --save (chậm hơn)")
    ap.add_argument("--configs", nargs="+", default=["pt:640", "pt:480", "ov:640"],
                    help="danh sách backend:imgsz, backend = pt (PyTorch) hoặc ov (OpenVINO)")
    ap.add_argument("--out", default="reports/bench_pipeline.md")
    a = ap.parse_args()

    import cv2
    cap = cv2.VideoCapture(str(ROOT / a.video))
    vfps, nfr, w, h = cap.get(5), int(cap.get(7)), int(cap.get(3)), int(cap.get(4))
    cap.release()
    rows = []
    for c in a.configs:
        be, sz = c.split(":")
        rs = [run_once(a.video, a.weights, int(sz), be == "ov", a.save) for _ in range(a.repeat)]
        r = {k: st.mean(x[k] for x in rs) for k in rs[0]}
        r.update(backend="OpenVINO" if be == "ov" else "PyTorch", imgsz=int(sz), n=len(rs))
        rows.append(r)
        print(f"{r['backend']} {r['imgsz']}: {r['fps']:.1f} khung/s, CPU {r['cpu']:.0f}%, RAM {r['rss']:.0f} MB", flush=True)

    import ultralytics
    vm = psutil.virtual_memory().total / 2**30
    L = ["# Hiệu năng toàn hệ thống trên CPU (tự động tạo)", "",
         f"Máy: {cpu_name()}, {psutil.cpu_count(logical=False)} nhân / {psutil.cpu_count()} luồng, RAM {vm:.1f} GB; "
         f"{platform.system()} {platform.release()}; Python {platform.python_version()}, Ultralytics {ultralytics.__version__}.",
         f"Video {a.video}: {w}×{h}, {vfps:.0f} khung/s, {nfr} khung ({nfr / vfps:.1f} s). Mô hình {Path(a.weights).name}. "
         f"Toàn bộ quy trình của app (lọc khung, YOLO, BoT-SORT, ghi nhận{', ghi video' if a.save else ''}); "
         f"trung bình {a.repeat} lần chạy.", "",
         "| Backend | imgsz | Khung/giây | Nhanh hơn thời gian thực? | CPU trung bình | CPU cao nhất | RAM cao nhất (MB) |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        rt = "có" if r["fps"] >= vfps else f"không ({r['fps'] / vfps:.0%} tốc độ video)"
        L.append(f"| {r['backend']} | {r['imgsz']} | {r['fps']:.1f} | {rt} | {r['cpu']:.0f}% | {r['cpu_max']:.0f}% | {r['rss']:.0f} |"
                 .replace(".", ","))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
