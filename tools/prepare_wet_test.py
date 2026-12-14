"""Chuẩn bị TẬP KIỂM THỬ ĐƯỜNG ƯỚT (chỉ để đánh giá, không bao giờ dùng huấn luyện) → gói ảnh tải lên Roboflow.

    python -m tools.prepare_wet_test                                   # mặc định: Cam_test.mp4, Cam_test1.mp4
    python -m tools.prepare_wet_test --video D:/mua/a.mp4 D:/mua/b.mov --images D:/anh_mua --step 0.5

Nguyên tắc
- Ảnh chưa có nhãn nào: KHÔNG chạy mô hình, KHÔNG đề xuất khung. Người trong nhóm tự vẽ nhãn trên Roboflow
  (xem dist/wet_test_upload/HUONG_DAN_GAN_NHAN.md) trước khi chạy bất kỳ mô hình nào trên tập này.
- Video: lấy 1 khung mỗi --step giây, bỏ khung nhòe (phương sai Laplacian < 0,5 × trung vị của video) và khung
  gần giống khung đã giữ trước đó của cùng video (dHash ≤ --min-change) → mỗi ảnh là một cảnh khác nhau.
- Bỏ ảnh trùng / gần trùng (dHash ≤ 4) với mọi dữ liệu đã dùng: Huế, công khai, TN4, TN5 → không rò rỉ.
- Ghi manifest.csv (nguồn, thời điểm, nhóm) để báo cáo và chia nhóm khi cần.
Đầu ra: dist/wet_test_upload/{images/, manifest.csv, HUONG_DAN_GAN_NHAN.md, report.md} + dist/wet_test_upload.zip
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_tools.common import dhash_bits, dhash_hex, file_sha1, load_image, near_duplicate_pairs  # noqa: E402

OUT = ROOT / "dist" / "wet_test_upload"
DEFAULT_VIDEOS = [ROOT / "CAM_CODE" / "Cam_test.mp4", ROOT / "CAM_CODE" / "Cam_test1.mp4"]
USED_DIRS = [ROOT / "data" / "hue_clean", ROOT / "data" / "public_clean", ROOT / "data" / "hue_moi_export",
             ROOT / "dist" / "tn4_newdata", ROOT / "data" / "tn5_export", ROOT / "data" / "tn5_raw" / "web" / "images"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEEN_NOTE = {"Cam_test1": "video đã dùng để so sánh định tính TN4-1/TN5 (12/2026) – báo cáo riêng nhóm này",
             "Cam_test": "video đã dùng để so sánh định tính TN4-1/TN5 (12/2026) – báo cáo riêng nhóm này"}


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def frames_from_video(path: Path, step: float, min_change: int):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cand = []
    for k in range(0, n, max(1, round(step * fps))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, bgr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(cv2.resize(bgr, (360, int(360 * bgr.shape[0] / bgr.shape[1]))), cv2.COLOR_BGR2GRAY)
        if g.mean() < 30:          # màn hình đen / logo cuối video (vd. CapCut)
            continue
        cand.append((k / fps, bgr, cv2.Laplacian(g, cv2.CV_64F).var()))
    cap.release()
    if not cand:
        return []
    med = float(np.median([c[2] for c in cand]))
    kept, last = [], None
    stats = {"sampled": len(cand), "blur": 0, "same": 0}
    for t, bgr, sharp in cand:
        if sharp < 0.5 * med:
            stats["blur"] += 1; continue
        im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h = dhash_hex(im)
        if last is not None and hamming(h, last) <= min_change:
            stats["same"] += 1; continue
        kept.append((t, im, h)); last = h
    return kept, stats


def used_hashes() -> list[str]:
    hs = []
    for d in USED_DIRS:
        if d.exists():
            for p in d.rglob("*"):
                if p.suffix.lower() in IMG_EXT:
                    try:
                        hs.append(dhash_hex(load_image(p)))
                    except Exception:
                        pass
    return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="*", type=Path, default=DEFAULT_VIDEOS)
    ap.add_argument("--images", nargs="*", type=Path, default=[], help="thư mục ảnh tự chụp khi trời mưa / đường ướt")
    ap.add_argument("--step", type=float, default=0.5, help="giây giữa hai khung được xét")
    ap.add_argument("--min-change", type=int, default=10, help="dHash tối thiểu khác khung đã giữ trước (cùng video)")
    ap.add_argument("--group-sec", type=float, default=3.0, help="độ dài một nhóm thời gian trong cùng video")
    a = ap.parse_args()

    shutil.rmtree(OUT, ignore_errors=True); (OUT / "images").mkdir(parents=True)
    items, log = [], []
    for v in a.video:
        kept, st = frames_from_video(v, a.step, a.min_change)
        log.append(f"- {v.name}: xét {st['sampled']} khung, bỏ {st['blur']} nhòe, {st['same']} gần giống khung trước → giữ {len(kept)}")
        for t, im, h in kept:
            items.append({"src": v.stem, "t": round(t, 2), "im": im, "dhash": h,
                          "group": f"{v.stem}_g{int(t // a.group_sec):02d}"})
    web_src = {}
    nguon = ROOT / "data" / "wet_test_raw" / "web" / "nguon_anh.csv"
    if nguon.exists():
        web_src = {r["file"]: r["source_page"] for r in csv.DictReader(open(nguon, encoding="utf-8-sig"))}
    for d in a.images:
        ps = sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)
        log.append(f"- {d}: {len(ps)} ảnh")
        for p in ps:
            im = load_image(p)
            page = web_src.get(p.name, "")
            items.append({"src": f"{d.name}/{p.name}", "t": "", "im": im, "dhash": dhash_hex(im),
                          "group": ("web_" + __import__("hashlib").md5(page.encode()).hexdigest()[:8]) if page else f"{d.name}_{p.stem}",
                          "note": f"ảnh báo chí – nguồn: {page}" if page else ""})

    # gần trùng trong tập: giữ ảnh đầu tiên
    bits = dhash_bits([it["dhash"] for it in items])
    drop = {j for i, j, _ in near_duplicate_pairs(bits, max_hamming=4)}
    n_dup_in = len(drop)
    # gần trùng với dữ liệu đã dùng
    used = used_hashes()
    n_dup_used = 0
    if used:
        for i, _, _ in near_duplicate_pairs(bits, dhash_bits(used), max_hamming=4):
            if i not in drop:
                drop.add(i); n_dup_used += 1

    rows = []
    for i, it in enumerate(items):
        if i in drop:
            continue
        name = f"wet_{len(rows) + 1:03d}.jpg"
        it["im"].save(OUT / "images" / name, quality=95)
        rows.append({"file": name, "source": it["src"], "t_sec": it["t"], "group": it["group"],
                     "w": it["im"].width, "h": it["im"].height, "sha1": file_sha1(OUT / "images" / name),
                     "dhash": it["dhash"], "note": it.get("note") or SEEN_NOTE.get(it["src"], "")})
    with open(OUT / "manifest.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    shutil.copy(ROOT / "tools" / "wet_test_guide.md", OUT / "HUONG_DAN_GAN_NHAN.md")
    rep = ["# Tập kiểm thử đường ướt – gói tải lên Roboflow", "", *log, "",
           f"Bỏ {n_dup_in} ảnh gần trùng trong tập, {n_dup_used} ảnh gần trùng với dữ liệu đã dùng (đã so {len(used)} ảnh).",
           f"**Còn {len(rows)} ảnh, {len({r['group'] for r in rows})} nhóm.** Chưa có nhãn nào; chưa chạy mô hình nào trên các ảnh này.",
           "", "Bước tiếp: làm theo HUONG_DAN_GAN_NHAN.md."]
    (OUT / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    z = OUT.with_suffix(".zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT.parent))
    print("\n".join(rep)); print("zip:", z)


if __name__ == "__main__":
    main()
