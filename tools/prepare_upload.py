"""Đổi tên + nén ảnh mới chụp để tải lên Roboflow gán nhãn (không sửa file gốc).

    python -m tools.prepare_upload Duongxau:duongxau DuongLeNgoCat:lengocat DuongDienBienPhu:dienbienphu

Mỗi "thư mục:tiền_tố" -> data/hue_moi_raw/<tiền_tố>/<tiền_tố>_0001.jpg ... (sắp theo thời điểm chụp nếu có EXIF,
không thì theo tên file) + dist/roboflow_upload/<tiền_tố>.zip + mapping.csv (tên mới <-> tên gốc, sha1, kích thước).
Giữ nguyên byte ảnh gốc (Roboflow tự xoay ảnh theo EXIF khi Auto-Orient). File .zip nằm trong thư mục bị bỏ qua.
Ảnh trùng hệt nhau (sha1) chỉ giữ 1 bản.
"""
import csv
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXT = {".jpg", ".jpeg", ".png"}


def taken_time(p: Path) -> str:
    try:
        ex = Image.open(p).getexif()
        return ex.get(36867) or ex.getifd(0x8769).get(36867) or ex.get(306) or ""
    except Exception:
        return ""


def main(specs):
    out_root = ROOT / "data" / "hue_moi_raw"
    zip_root = ROOT / "dist" / "roboflow_upload"
    zip_root.mkdir(parents=True, exist_ok=True)
    seen = {}
    rows = []
    for spec in specs:
        folder, prefix = spec.split(":")
        src = ROOT / folder
        files = [p for p in src.iterdir() if p.is_file() and p.suffix.lower() in EXT]
        files.sort(key=lambda p: (taken_time(p) or "~", p.name))
        dst = out_root / prefix
        if dst.exists() and any(dst.iterdir()):
            raise SystemExit(f"{dst} đã có dữ liệu – không ghi đè. Xóa thư mục đó nếu muốn tạo lại.")
        dst.mkdir(parents=True, exist_ok=True)
        k = 0
        for p in files:
            b = p.read_bytes()
            h = hashlib.sha1(b).hexdigest()
            if h in seen:
                rows.append(dict(new_name="", folder=folder, original_name=p.name, sha1=h, note=f"trùng với {seen[h]} – bỏ"))
                continue
            k += 1
            name = f"{prefix}_{k:04d}{p.suffix.lower()}"
            shutil.copyfile(p, dst / name)
            seen[h] = name
            w, hgt = Image.open(p).size
            rows.append(dict(new_name=name, folder=folder, original_name=p.name, sha1=h,
                             note=f"{w}x{hgt} chụp {taken_time(p) or '?'}"))
        zp = zip_root / f"{prefix}.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:   # JPEG đã nén sẵn
            for f in sorted(dst.iterdir()):
                z.write(f, f"{prefix}/{f.name}")
        print(f"{folder}: {k} ảnh -> {zp} ({zp.stat().st_size / 2**20:.1f} MB)")
    with open(out_root / "mapping.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["new_name", "folder", "original_name", "sha1", "note"])
        w.writeheader(); w.writerows(rows)
    print("mapping:", out_root / "mapping.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
