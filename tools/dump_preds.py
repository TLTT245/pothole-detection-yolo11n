"""Chạy một mô hình (CPU) trên một tập ảnh YOLO và lưu dự đoán từng ảnh (JSON) cho src.analysis.

    # test 80 ảnh của bài báo, mô hình XL
    python -m tools.dump_preds --weights models/yolo11n_XL_s42.pt --root data/hue_clean \
        --ids kaggle_outputs/nb03/paper_results/test_set_report/test_set.json --out preds/XL_s42_test80.json

    # cả một thư mục YOLO (images/ + labels/), vd. test thực địa TN4
    python -m tools.dump_preds --weights models/yolo11n_TN4_1_s2026.pt --root dist/tn4_newdata/test --out preds/TN4_1_fieldtest.json

Ảnh được thu nhỏ cạnh dài 640 bằng đúng hàm đã dùng khi dựng dữ liệu trên Kaggle (write_split), nên kết quả
khớp với notebook 03 (sai khác rất nhỏ có thể do CPU/GPU). In ra mAP@50 và P/R/F1 để đối chiếu.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from data_tools.common import read_csv, read_json, write_json  # noqa: E402
from data_tools.make_experiment_data import write_split  # noqa: E402
from src.evaluate import evaluate  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def rows_for(root: Path, ids_file: str | None):
    if ids_file:
        ids = read_json(ids_file)["image_ids"] if ids_file.endswith(".json") else [r["image_id"] for r in read_csv(ids_file)]
    else:
        ids = [f"x/images/{p.name}" for p in sorted((root / "images").iterdir()) if p.suffix.lower() in IMG_EXT]
    rows = []
    for iid in ids:
        rel = Path(*Path(iid).parts[1:])          # "hue/images/hue_0007.jpg" -> images/hue_0007.jpg
        lab = Path("labels") / (rel.stem + ".txt")
        if not (root / rel).exists():
            raise SystemExit(f"không thấy ảnh {root / rel}")
        rows.append({"image_id": iid, "source": "src", "rel_image": str(rel),
                     "rel_label": str(lab) if (root / lab).exists() else ""})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", required=True, help="thư mục YOLO có images/ và labels/")
    ap.add_argument("--ids", help="chỉ lấy các ảnh này (test_set.json có 'image_ids', hoặc CSV có cột image_id)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.5)
    a = ap.parse_args()
    root = Path(a.root)
    rows = rows_for(root, a.ids)
    tmp = Path(tempfile.mkdtemp(prefix="dump_preds_"))
    try:
        listing, _, _ = write_split(rows, {"src": root}, tmp / "val", 640)
        write_json(tmp / "files_val.json", listing)
        (tmp / "data.yaml").write_text(yaml.safe_dump({"path": tmp.as_posix(), "train": "val/images",
                                                       "val": "val/images", "names": {0: "pothole"}}), encoding="utf-8")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        res = evaluate(a.weights, tmp / "data.yaml", "val", imgsz=a.imgsz, device="cpu", conf_fixed=a.conf,
                       preds_out=a.out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    fc = res["fixed_conf"]
    print(f"{len(rows)} ảnh, {res['gt_boxes']} ổ gà | mAP@50={res['ultralytics']['map50']:.3f} | conf {a.conf}: "
          f"P={fc['precision']:.3f} R={fc['recall']:.3f} F1={fc['f1']:.3f} | ảnh nền báo nhầm "
          f"{fc['negative_images_with_false_alarm']}/{fc['negative_images']} -> {a.out}")


if __name__ == "__main__":
    main()
