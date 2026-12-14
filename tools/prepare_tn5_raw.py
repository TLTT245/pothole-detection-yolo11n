"""TN5 – bước 1: lọc ảnh crawl (mặt đường ướt / vũng nước / ổ gà đọng nước) trước khi gán nhãn trên Roboflow.

    python -m tools.prepare_tn5_raw --src "%USERPROFILE%\\Desktop\\Duongnuochue" [--source-type web]

Làm gì (không cần mô hình, không gán nhãn hộ):
  1. Đọc mọi ảnh trong thư mục nguồn (kể cả thư mục con – tên thư mục con được giữ làm cột 'query', gợi ý nội dung).
  2. Loại: file hỏng, ảnh nhỏ (< --min-side px), ảnh trùng hệt (SHA-1), ảnh gần trùng nhau (dHash ≤ 6: chỉ giữ ảnh lớn nhất),
     ảnh gần trùng với dữ liệu ĐÃ CÓ (Huế 448, công khai 1.285, thực địa TN4 142) -> tránh rò rỉ sang tập test cũ.
  3. Ghi ảnh đã lọc (cạnh dài ≤ 1280, JPEG) vào data/tn5_raw/<source_type>/images/ với tên tn5<w|f>_0001.jpg,
     mapping.csv (tên mới <-> đường dẫn gốc), removed.csv (ảnh bị loại + lý do), report.md.
  4. Đóng gói dist/roboflow_upload/tn5_<source_type>_partK.zip (≤ 400 ảnh/zip) để kéo thả lên Roboflow,
     và trang data/tn5_raw/<source_type>/gallery.html (tools.condition_sheet) để xem + gắn nhãn điều kiện.
Chạy lại an toàn: ảnh đã đặt tên giữ nguyên tên cũ (theo SHA-1), ảnh mới được đánh số tiếp.

--source-type web  : ảnh tải từ mạng/báo chí -> sau này CHỈ được dùng để HUẤN LUYỆN (không vào kiểm định/test)
--source-type field: ảnh tự chụp/khung hình video tự quay -> được chia train/val/test theo nhóm
"""
from __future__ import annotations

import argparse
import csv
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image  # noqa: E402

from data_tools.common import dhash_bits, dhash_hex, file_sha1, near_duplicate_pairs  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif", ".avif", ".heic"}
KNOWN = [ROOT / "data" / "hue_clean" / "images", ROOT / "data" / "public_clean" / "images",
         ROOT / "data" / "hue_moi_raw"]
OUT_ROOT = ROOT / "data" / "tn5_raw"


def known_hashes() -> list[tuple[str, str]]:
    """(dhash, tên) của mọi ảnh đã có trong dự án; lưu đệm vào data/tn5_raw/_known_dhash.csv."""
    cache = OUT_ROOT / "_known_dhash.csv"
    if cache.exists():
        return [(r["dhash"], r["name"]) for r in csv.DictReader(open(cache, encoding="utf-8"))]
    rows = []
    for d in KNOWN:
        for p in sorted(d.rglob("*")) if d.exists() else []:
            if p.suffix.lower() in IMG_EXT:
                try:
                    rows.append((dhash_hex(Image.open(p).convert("RGB")), str(p.relative_to(ROOT))))
                except Exception:
                    pass
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["dhash", "name"]); w.writerows(rows)
    return rows


def open_image(p: Path):
    try:
        im = Image.open(p)
        im.load()
        return im.convert("RGB"), ""
    except Exception as e:  # noqa: BLE001
        return None, f"không mở được ({type(e).__name__})"


def source_meta(src: Path) -> dict:
    """Đọc mọi *.csv trong thư mục nguồn có cột 'file' (đường dẫn tương đối) và cột URL trang/ảnh gốc
    (ví dụ nguon_anh.csv của công cụ crawl) -> {file: {page, img}} để ghi nguồn trích dẫn vào mapping.csv."""
    meta = {}
    for f in sorted(src.glob("*.csv")):
        try:
            rows = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        except Exception:
            continue
        for r in rows:
            if not r.get("file"):
                continue
            page = next((v for k, v in r.items() if k and ("bai" in k or "page" in k or "nguon" in k) and v), "")
            img = next((v for k, v in r.items() if k and ("url" in k and "anh" in k or k == "image_url") and v), "")
            meta[r["file"].replace("\\", "/")] = {"page": page, "img": img}
    return meta


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--source-type", choices=["web", "field"], default="web")
    ap.add_argument("--min-side", type=int, default=320)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--near-dup", type=int, default=6)
    ap.add_argument("--zip-size", type=int, default=400)
    a = ap.parse_args()
    src = Path(a.src)
    out = OUT_ROOT / a.source_type
    (out / "images").mkdir(parents=True, exist_ok=True)
    prefix = "tn5w" if a.source_type == "web" else "tn5f"

    old = {r["sha1"]: r for r in csv.DictReader(open(out / "mapping.csv", encoding="utf-8"))} \
        if (out / "mapping.csv").exists() else {}
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)
    removed, cand = [], []
    src_meta = source_meta(src)
    for p in files:
        im, err = open_image(p)
        if im is None:
            removed.append({"original": str(p), "reason": err}); continue
        if min(im.size) < a.min_side:
            removed.append({"original": str(p), "reason": f"ảnh nhỏ {im.size[0]}x{im.size[1]}"}); continue
        rel = p.relative_to(src)
        cand.append({"original": str(p), "query": rel.parts[0] if len(rel.parts) > 1 else "", "w": im.size[0],
                     "h": im.size[1], "sha1": file_sha1(p), "dhash": dhash_hex(im),
                     "source_page": src_meta.get(rel.as_posix(), {}).get("page", ""),
                     "source_image_url": src_meta.get(rel.as_posix(), {}).get("img", "")})
    # trùng hệt
    seen, uniq = {}, []
    for c in sorted(cand, key=lambda c: -c["w"] * c["h"]):
        if c["sha1"] in seen:
            removed.append({"original": c["original"], "reason": f"trùng hệt {seen[c['sha1']]}"}); continue
        seen[c["sha1"]] = c["original"]; uniq.append(c)
    # gần trùng trong ảnh crawl: giữ ảnh lớn nhất (uniq đã sắp xếp giảm dần theo diện tích)
    drop = set()
    if uniq:
        for i, j, d in near_duplicate_pairs(dhash_bits([c["dhash"] for c in uniq]), max_hamming=a.near_dup):
            k = max(i, j)
            if min(i, j) not in drop and k not in drop:
                drop.add(k)
                removed.append({"original": uniq[k]["original"], "reason": f"gần trùng (d={d}) {uniq[min(i, j)]['original']}"})
    uniq = [c for k, c in enumerate(uniq) if k not in drop]
    # gần trùng dữ liệu đã có
    kn = known_hashes()
    drop = set()
    if uniq and kn:
        for i, j, d in near_duplicate_pairs(dhash_bits([c["dhash"] for c in uniq]), dhash_bits([h for h, _ in kn]),
                                            max_hamming=a.near_dup):
            if i not in drop:
                drop.add(i)
                removed.append({"original": uniq[i]["original"], "reason": f"gần trùng ảnh đã có {kn[j][1]} (d={d})"})
    keep = [c for k, c in enumerate(uniq) if k not in drop]
    # đặt tên ổn định
    used = {r["new_name"] for r in old.values()}
    nxt = 1 + max([int(Path(n).stem.split("_")[1]) for n in used] or [0])
    rows = []
    for c in sorted(keep, key=lambda c: c["original"]):
        if c["sha1"] in old:
            name = old[c["sha1"]]["new_name"]
        else:
            name = f"{prefix}_{nxt:04d}.jpg"; nxt += 1
        dst = out / "images" / name
        if not dst.exists():
            im, _ = open_image(Path(c["original"]))
            s = min(1.0, a.max_side / max(im.size))
            if s < 1:
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
            im.save(dst, quality=92)
        rows.append({"new_name": name, **c})
    keep_names = {r["new_name"] for r in rows}
    for p in (out / "images").glob("*.jpg"):      # ảnh không còn trong nguồn
        if p.name not in keep_names:
            p.unlink()
    fields = ["new_name", "original", "query", "w", "h", "sha1", "dhash", "source_page", "source_image_url"]
    with open(out / "mapping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    with open(out / "removed.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["original", "reason"]); w.writeheader(); w.writerows(removed)
    # zip cho Roboflow
    zdir = ROOT / "dist" / "roboflow_upload"
    zdir.mkdir(parents=True, exist_ok=True)
    for old_zip in zdir.glob(f"tn5_{a.source_type}_part*.zip"):
        old_zip.unlink()
    names = sorted(keep_names)
    zips = []
    for k in range(0, len(names), a.zip_size):
        zp = zdir / f"tn5_{a.source_type}_part{k // a.zip_size + 1}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for n in names[k:k + a.zip_size]:
                z.write(out / "images" / n, n)
        zips.append(zp.name)
    from collections import Counter
    def kind(reason):
        for k, v in (("không mở", "file hỏng"), ("ảnh nhỏ", "ảnh nhỏ"), ("trùng hệt", "trùng hệt"),
                     ("gần trùng ảnh đã có", "trùng dữ liệu đã có"), ("gần trùng", "gần trùng nhau")):
            if reason.startswith(k):
                return v
        return "khác"
    reasons = Counter(kind(r["reason"]) for r in removed)
    md = [f"# TN5 – ảnh {a.source_type} sau khi lọc", "",
          f"Nguồn: `{src}` – {len(files)} file ảnh. **Giữ {len(rows)} ảnh**, loại {len(removed)}: {dict(reasons)}.", "",
          f"Theo thư mục con (query): {dict(Counter(r['query'] or '(gốc)' for r in rows))}", "",
          f"Gói tải lên Roboflow: {', '.join(zips) or '(không có)'} (dist/roboflow_upload/).", "",
          "Bước tiếp: tạo project Roboflow (Object Detection, 1 lớp `pothole`), tải các zip lên, gán nhãn theo quy tắc "
          "(vũng nước trên mặt đường phẳng = KHÔNG gán; ảnh không có ổ gà = Mark Null), export YOLOv11 vào "
          f"data/tn5_export/{a.source_type}/, rồi chạy `python -m tools.build_tn5_data`.",
          "" if a.source_type == "field" else "Ảnh **web** chỉ được dùng để HUẤN LUYỆN (không vào tập kiểm định/test)."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    import subprocess
    subprocess.run([sys.executable, "-m", "tools.condition_sheet", "--root", str(out), "--out", str(out / "gallery.html")],
                   cwd=ROOT, check=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
