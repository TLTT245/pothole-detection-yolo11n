"""Audit one YOLO-format dataset folder before it is allowed into the experiments.

Checks: unreadable/corrupt images, missing/orphan label files, malformed lines, class ids,
out-of-range or zero-size boxes, duplicate boxes, negatives (empty labels), exact duplicates (SHA-1),
near duplicates (dHash), several files coming from one original upload (= offline augmentation
copies), image-size and box-size statistics.

Usage:
    python -m data_tools.audit_dataset --root /path/to/hue_raw --name hue --out registry/audit
Outputs <out>/audit_<name>.json, audit_<name>.md and records_<name>.csv
"""
from __future__ import annotations

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .common import (dhash_bits, dhash_hex, file_sha1, load_image, near_duplicate_pairs,
                     orphan_labels, parse_label_file, read_csv, scan_yolo_dir, source_image_name,
                     write_csv, write_json)

# box area relative to image (w*h normalised): COCO-like small/medium/large adapted to 640px input
SMALL, LARGE = 32 * 32 / 640 ** 2, 96 * 96 / 640 ** 2


def audit_source(root: str | Path, name: str, near_dup_hamming: int = 4,
                 polygons: bool = False) -> tuple[list[dict], dict]:
    root = Path(root)
    items = scan_yolo_dir(root)
    if not items:
        raise SystemExit(f"[{name}] no image found under {root} (need folders named 'images' + 'labels')")
    # datasets produced by normalize_dataset.py carry the original upload name in mapping.csv
    src_map = {}
    if (root / "mapping.csv").exists():
        src_map = {r["new_image"]: r["source_image"] for r in read_csv(root / "mapping.csv")}
    records, pstats = [], {}
    for it in items:
        rec = {
            "source": name,
            "image_id": f"{name}/{it['rel_image']}",
            "rel_image": it["rel_image"],
            "rel_label": it["rel_label"],
            "export_split": it["export_split"],
            "source_image": src_map.get(Path(it["rel_image"]).name, source_image_name(it["stem"])),
            "width": "", "height": "", "sha1": "", "dhash": "",
            "n_boxes": 0, "is_negative": 0, "box_areas": "",
            "status": "ok", "problems": "",
        }
        probs = []
        try:
            im = load_image(root / it["rel_image"])
            rec["width"], rec["height"] = im.size
            rec["dhash"] = dhash_hex(im)
            rec["sha1"] = file_sha1(root / it["rel_image"])
        except Exception as e:  # corrupt / unreadable
            rec["status"] = "excluded"
            probs.append(f"unreadable image: {type(e).__name__}: {e}")
        if not it["rel_label"]:
            # Roboflow writes an (empty) .txt for every image, including negatives. A MISSING file means the
            # annotation is unknown (e.g. a split exported without labels) -> never assume "no pothole".
            rec["status"] = "excluded"
            probs.append("no label file (annotation unknown) -> excluded")
        boxes, lab_probs = parse_label_file(root / it["rel_label"] if it["rel_label"] else None,
                                             polygons=polygons, stats=pstats)
        if lab_probs:
            # a malformed label means we do not know the truth for this image -> exclude it
            rec["status"] = "excluded"
            probs += lab_probs
        rec["n_boxes"] = len(boxes)
        rec["is_negative"] = int(len(boxes) == 0)
        rec["box_areas"] = ";".join(f"{b[3] * b[4]:.6f}" for b in boxes)
        rec["problems"] = " | ".join(probs)
        records.append(rec)

    ok = [r for r in records if r["status"] == "ok"]
    # exact duplicates
    by_sha = defaultdict(list)
    for r in ok:
        by_sha[r["sha1"]].append(r["image_id"])
    exact_dups = [v for v in by_sha.values() if len(v) > 1]
    # near duplicates
    bits = dhash_bits([r["dhash"] for r in ok])
    near = [(ok[i]["image_id"], ok[j]["image_id"], d)
            for i, j, d in near_duplicate_pairs(bits, max_hamming=near_dup_hamming)]
    # several files per original upload -> offline augmentation copies (or name collisions)
    per_src = Counter(r["source_image"] for r in ok)
    multi = {k: v for k, v in per_src.items() if v > 1}

    areas = [float(a) for r in ok for a in r["box_areas"].split(";") if a]
    per_img = [r["n_boxes"] for r in ok if r["n_boxes"] > 0]
    sizes = Counter(f"{r['width']}x{r['height']}" for r in ok)
    by_split = defaultdict(lambda: {"images": 0, "negatives": 0, "boxes": 0})
    for r in ok:
        s = by_split[r["export_split"] or "(root)"]
        s["images"] += 1
        s["negatives"] += r["is_negative"]
        s["boxes"] += r["n_boxes"]

    summary = {
        "name": name,
        "root": str(root),
        "files_found": len(records),
        "usable_images": len(ok),
        "excluded_images": len(records) - len(ok),
        "excluded_detail": [(r["image_id"], r["problems"]) for r in records if r["status"] != "ok"],
        "positive_images": sum(1 for r in ok if r["n_boxes"] > 0),
        "negative_images": sum(r["is_negative"] for r in ok),
        "boxes": sum(r["n_boxes"] for r in ok),
        "boxes_per_positive_image": {
            "mean": round(statistics.mean(per_img), 2) if per_img else 0,
            "median": statistics.median(per_img) if per_img else 0,
            "max": max(per_img) if per_img else 0,
        },
        "box_size": {
            "small(<32px@640)": sum(a < SMALL for a in areas),
            "medium": sum(SMALL <= a < LARGE for a in areas),
            "large(>=96px@640)": sum(a >= LARGE for a in areas),
        },
        "by_export_split": dict(by_split),
        "polygons_converted_to_boxes": pstats.get("polygons_converted", 0),
        "orphan_label_files": orphan_labels(root),
        "missing_label_files": sum(1 for r in records if not r["rel_label"]),
        "exact_duplicate_sets": exact_dups,
        "near_duplicate_pairs": near,
        "near_dup_hamming": near_dup_hamming,
        "sources_with_multiple_files": len(multi),
        "files_in_multi_sources": sum(multi.values()),
        "multi_source_examples": sorted(multi.items(), key=lambda kv: -kv[1])[:10],
        "top_image_sizes": sizes.most_common(8),
        "looks_augmented": len(multi) > 0.10 * max(1, len(per_src)),
    }
    return records, summary


def summary_markdown(s: dict) -> str:
    L = [f"# Audit: {s['name']}", "", f"Root: `{s['root']}`", "",
         "| Item | Value |", "|---|---|"]
    for k in ["files_found", "usable_images", "excluded_images", "positive_images", "negative_images",
              "boxes", "missing_label_files", "sources_with_multiple_files", "files_in_multi_sources",
              "looks_augmented"]:
        L.append(f"| {k} | {s[k]} |")
    L.append(f"| boxes per positive image | {s['boxes_per_positive_image']} |")
    L.append(f"| box size | {s['box_size']} |")
    L.append(f"| exact duplicate sets | {len(s['exact_duplicate_sets'])} |")
    L.append(f"| near-duplicate pairs (dHash<={s['near_dup_hamming']}) | {len(s['near_duplicate_pairs'])} |")
    L.append(f"| orphan label files | {len(s['orphan_label_files'])} |")
    L += ["", "## By export split", "", "| split | images | negatives | boxes |", "|---|---|---|---|"]
    for k, v in sorted(s["by_export_split"].items()):
        L.append(f"| {k} | {v['images']} | {v['negatives']} | {v['boxes']} |")
    if s["excluded_detail"]:
        L += ["", "## Excluded images", ""] + [f"- `{a}`: {b}" for a, b in s["excluded_detail"]]
    if s["looks_augmented"]:
        L += ["", "**WARNING**: many originals have several files -> this export probably contains offline "
              "augmentation copies. Download the version WITHOUT augmentation."]
    if s["near_duplicate_pairs"]:
        L += ["", "## Near-duplicate pairs (kept together in one group, never split)", ""]
        L += [f"- `{a}` ~ `{b}` (d={d})" for a, b, d in s["near_duplicate_pairs"][:50]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", required=True, help="source name: hue | public | test")
    ap.add_argument("--out", default="registry/audit")
    ap.add_argument("--near-dup-hamming", type=int, default=4)
    a = ap.parse_args()
    recs, s = audit_source(a.root, a.name, a.near_dup_hamming)
    out = Path(a.out)
    write_csv(out / f"records_{a.name}.csv", recs)
    write_json(out / f"audit_{a.name}.json", s)
    (out / f"audit_{a.name}.md").write_text(summary_markdown(s), encoding="utf-8")
    print(summary_markdown(s))


if __name__ == "__main__":
    main()
