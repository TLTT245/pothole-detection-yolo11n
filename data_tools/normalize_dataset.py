"""Audit + merge + rename one dataset into a clean, flat folder with short, consistent names.

    python -m data_tools.normalize_dataset --prefix hue --out data/hue_clean \
        --src "F:/.../hue_goc" "F:/.../Rebuild-Project/Hue/test"
    python -m data_tools.normalize_dataset --prefix pub --out data/public_clean --src "F:/.../Public"

Result (the original folders are NEVER modified):
    <out>/images/hue_0001.jpg   <out>/labels/hue_0001.txt   (same stem, one class: 0 = pothole)
    <out>/mapping.csv           new name <-> original file, split, source upload, SHA-1, dHash, n_boxes
    <out>/normalize_report.md   counts: images with / without potholes, boxes, everything removed and why

Rules
 - an image is kept only if it is readable AND has a valid label file (a missing .txt = unknown annotation,
   so the image is excluded, never treated as "no pothole");
 - identical files (same SHA-1) are kept once;
 - across different --src folders, the same photo exported twice (dHash distance <= --merge-hamming) is kept
   once (first --src wins) and any label disagreement is reported;
 - near-duplicates INSIDE one source (burst shots, augmented copies) are kept but reported - the registry
   puts them in the same group so they never straddle train/validation.
"""
from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image

from .audit_dataset import audit_source
from .common import (dhash_bits, near_duplicate_pairs, parse_label_file, write_csv, write_json,
                     write_label_file)


def normalize(srcs: list[str], prefix: str, out: str | Path, merge_hamming: int = 2, near_dup: int = 4):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty - choose a new --out (nothing is overwritten)")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    kept, removed, src_summaries = [], [], []
    for si, src in enumerate(srcs):
        recs, summ = audit_source(src, f"src{si}", near_dup, polygons=True)
        src_summaries.append({"src": src, **{k: summ[k] for k in (
            "files_found", "usable_images", "excluded_images", "positive_images", "negative_images", "boxes",
            "near_duplicate_pairs", "sources_with_multiple_files", "looks_augmented",
            "polygons_converted_to_boxes")}})
        for r in recs:
            r["src_index"], r["src_root"] = si, src
            if r["status"] != "ok":
                removed.append({**r, "reason": r["problems"]})
        ok = [r for r in recs if r["status"] == "ok"]
        # exact duplicates inside this source
        seen_sha = {k["sha1"]: k for k in kept}
        fresh = []
        for r in ok:
            if r["sha1"] in seen_sha:
                removed.append({**r, "reason": f"identical file to {seen_sha[r['sha1']]['rel_image']}"})
            else:
                seen_sha[r["sha1"]] = r
                fresh.append(r)
        # same photo already taken from an earlier source
        prev = [k for k in kept if k["src_index"] < si]
        if prev and fresh:
            dup_of = {}
            for i, j, d in near_duplicate_pairs(dhash_bits([r["dhash"] for r in fresh]),
                                                dhash_bits([k["dhash"] for k in prev]), max_hamming=merge_hamming):
                dup_of.setdefault(i, (j, d))
            for i, (j, d) in dup_of.items():
                a, b = fresh[i], prev[j]
                la = sorted(round(x, 3) for bx in parse_label_file(Path(a["src_root"]) / a["rel_label"], polygons=True)[0] for x in bx)
                lb = sorted(round(x, 3) for bx in parse_label_file(Path(b["src_root"]) / b["rel_label"], polygons=True)[0] for x in bx)
                same = "labels identical" if la == lb else f"LABELS DIFFER ({a['n_boxes']} vs {b['n_boxes']} boxes)"
                removed.append({**a, "reason": f"same photo as {b['src_root']}/{b['rel_image']} (d={d}); {same}"})
            fresh = [r for i, r in enumerate(fresh) if i not in dup_of]
        kept += fresh

    kept.sort(key=lambda r: (r["src_index"], r["rel_image"]))
    width = max(4, len(str(len(kept))))
    rows = []
    for n, r in enumerate(kept, 1):
        new = f"{prefix}_{n:0{width}d}"
        src = Path(r["src_root"])
        with Image.open(src / r["rel_image"]) as im:
            fmt = im.format
        if fmt == "JPEG":
            shutil.copy2(src / r["rel_image"], out / "images" / f"{new}.jpg")  # byte-identical copy
        else:
            from .common import load_image
            load_image(src / r["rel_image"]).save(out / "images" / f"{new}.jpg", quality=95)
        boxes, _ = parse_label_file(src / r["rel_label"], polygons=True)
        write_label_file(out / "labels" / f"{new}.txt", boxes)
        rows.append({"new_image": f"{new}.jpg", "new_label": f"{new}.txt", "original_image": r["rel_image"],
                     "original_label": r["rel_label"], "original_root": r["src_root"],
                     "original_split": r["export_split"], "source_image": f"s{r['src_index']}:{r['source_image']}",
                     "width": r["width"], "height": r["height"], "n_boxes": r["n_boxes"],
                     "is_negative": r["is_negative"], "sha1": r["sha1"], "dhash": r["dhash"]})
    write_csv(out / "mapping.csv", rows)
    write_csv(out / "removed.csv", [{k: r.get(k, "") for k in ("src_root", "rel_image", "export_split", "reason")}
                                    for r in removed])
    rep = {
        "prefix": prefix, "sources": src_summaries,
        "final_images": len(rows),
        "final_with_pothole": sum(1 for r in rows if not r["is_negative"]),
        "final_without_pothole": sum(1 for r in rows if r["is_negative"]),
        "final_boxes": sum(int(r["n_boxes"]) for r in rows),
        "removed": len(removed),
        "removed_by_reason": Counter(_reason_kind(r["reason"]) for r in removed).most_common(),
        "by_original_split": Counter(f"src{r['source_image'][1]}:{r['original_split']}" for r in rows).most_common(),
    }
    write_json(out / "normalize_report.json", rep)
    (out / "normalize_report.md").write_text(report_md(rep), encoding="utf-8")
    return rep


def _reason_kind(reason: str) -> str:
    for key, label in (("identical file", "file trùng hệt (SHA-1)"),
                       ("same photo", "cùng một ảnh đã có ở nguồn trước"),
                       ("LABELS DIFFER", "cùng ảnh nhưng nhãn khác"),
                       ("no label file", "thiếu file nhãn"),
                       ("unreadable", "ảnh hỏng/không đọc được")):
        if key in reason and not (key == "same photo" and "LABELS DIFFER" in reason):
            return label
    return "nhãn sai định dạng/ngoài khung/class lạ"


def report_md(rep):
    L = [f"# Normalize report – {rep['prefix']}", "", "## Kết quả sau chuẩn hóa", "",
         "| Hạng mục | Số lượng |", "|---|---|",
         f"| Tổng ảnh giữ lại | **{rep['final_images']}** |",
         f"| Ảnh có ổ gà | {rep['final_with_pothole']} |",
         f"| Ảnh không có ổ gà (ảnh nền) | {rep['final_without_pothole']} |",
         f"| Tổng số ổ gà (bounding box) | {rep['final_boxes']} |",
         f"| Ảnh bị loại | {rep['removed']} (chi tiết: removed.csv) |", "",
         "## Lý do loại", ""]
    L += [f"- {k}: {v}" for k, v in rep["removed_by_reason"]] or ["- (không có)"]
    L += ["", "## Từng nguồn đầu vào", "",
          "| Nguồn | Tìm thấy | Hợp lệ | Bị loại | Có ổ gà | Nền | Box | Polygon→box | Cặp gần trùng | Có vẻ đã tăng cường |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in rep["sources"]:
        L.append(f"| `{s['src']}` | {s['files_found']} | {s['usable_images']} | {s['excluded_images']} | "
                 f"{s['positive_images']} | {s['negative_images']} | {s['boxes']} | {s['polygons_converted_to_boxes']} | "
                 f"{len(s['near_duplicate_pairs'])} | "
                 f"{s['looks_augmented']} |")
    L += ["", "## Ảnh giữ lại theo nguồn:split gốc", ""] + [f"- {k}: {v}" for k, v in rep["by_original_split"]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, help="one or more YOLO folders (order = priority)")
    ap.add_argument("--prefix", required=True, help="short name prefix, e.g. hue / pub / test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge-hamming", type=int, default=2, help="dHash distance = same photo across sources")
    a = ap.parse_args()
    rep = normalize(a.src, a.prefix, a.out, a.merge_hamming)
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(report_md(rep))


if __name__ == "__main__":
    main()
