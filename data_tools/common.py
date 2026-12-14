"""Shared helpers: scanning YOLO datasets, parsing labels, hashing images, CSV/JSON IO.

Only depends on numpy + Pillow so it runs on Kaggle and on the Windows PC alike.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# Roboflow export names look like  <original>_jpg.rf.<32 hex>.jpg
_RF_SUFFIX = re.compile(r"[._]rf[._][0-9a-fA-F]{8,}$")
_EXT_SUFFIX = re.compile(r"_(jpg|jpeg|png|bmp|webp)$", re.I)

CLASS_NAMES = {0: "pothole"}


# ----------------------------------------------------------------------------- naming
def source_image_name(stem: str) -> str:
    """Reduce a Roboflow export stem to the name of the original upload.

    'IMG_4311_jpeg_jpeg.rf.6f96...' -> 'IMG_4311'. All augmented copies of one upload map to the
    same name, so they can be kept in the same group (never split across train/val/test).
    """
    s = _RF_SUFFIX.sub("", stem)
    while True:
        t = _EXT_SUFFIX.sub("", s)
        if t == s:
            return s
        s = t


# ----------------------------------------------------------------------------- scanning
def scan_yolo_dir(root: str | Path) -> list[dict]:
    """Find every image inside a folder named 'images' and pair it with '../labels/<stem>.txt'.

    Works for Roboflow exports (train/images, valid/images, test/images) and flat images/+labels/.
    Returns dicts: rel_image, rel_label (or ''), export_split, stem.
    """
    root = Path(root)
    out = []
    for dirpath, _dirs, files in os.walk(root):
        d = Path(dirpath)
        if d.name != "images":
            continue
        labels_dir = d.parent / "labels"
        split = d.parent.name if d.parent != root else ""
        for f in sorted(files):
            p = d / f
            if p.suffix.lower() not in IMG_EXT:
                continue
            lab = labels_dir / (p.stem + ".txt")
            out.append({
                "rel_image": p.relative_to(root).as_posix(),
                "rel_label": lab.relative_to(root).as_posix() if lab.exists() else "",
                "export_split": split,
                "stem": p.stem,
            })
    return sorted(out, key=lambda r: r["rel_image"])


def orphan_labels(root: str | Path) -> list[str]:
    """Label files that have no image next to them."""
    root = Path(root)
    orphans = []
    for dirpath, _d, files in os.walk(root):
        d = Path(dirpath)
        if d.name != "labels":
            continue
        img_dir = d.parent / "images"
        stems = {Path(f).stem for f in os.listdir(img_dir)} if img_dir.exists() else set()
        for f in files:
            if f.endswith(".txt") and Path(f).stem not in stems:
                orphans.append((d / f).relative_to(root).as_posix())
    return sorted(orphans)


# ----------------------------------------------------------------------------- labels
def parse_label_file(path: str | Path | None, valid_classes=(0,), tol: float = 1e-3, polygons: bool = False,
                     stats: dict | None = None):
    """Parse a YOLO detection label file.

    Returns (boxes, problems). boxes = list of (cls, xc, yc, w, h) that passed validation.
    problems = list of short strings describing every rejected/suspicious line.
    polygons=True converts YOLO segmentation lines (cls x1 y1 x2 y2 ...) to their enclosing box, exactly as
    Ultralytics does when it trains a detector on segment labels; stats['polygons_converted'] counts them.
    """
    boxes, problems = [], []
    if not path or not os.path.exists(path):
        return boxes, problems
    with open(path, encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh if ln.strip()]
    seen = set()
    for i, ln in enumerate(lines, 1):
        parts = ln.split()
        if polygons and len(parts) >= 7 and len(parts) % 2 == 1:
            try:
                xy = np.asarray(list(map(float, parts[1:])), dtype=float).reshape(-1, 2)
                x1, y1 = np.clip(xy.min(0), 0, 1)
                x2, y2 = np.clip(xy.max(0), 0, 1)
                parts = [parts[0], f"{(x1 + x2) / 2}", f"{(y1 + y2) / 2}", f"{x2 - x1}", f"{y2 - y1}"]
                if stats is not None:
                    stats["polygons_converted"] = stats.get("polygons_converted", 0) + 1
            except ValueError:
                pass
        if len(parts) != 5:
            problems.append(f"line {i}: {len(parts)} values (segment/polygon or corrupt line)")
            continue
        try:
            c = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"line {i}: not numeric")
            continue
        if c not in valid_classes:
            problems.append(f"line {i}: class id {c} not in {list(valid_classes)}")
            continue
        if not all(np.isfinite([xc, yc, w, h])):
            problems.append(f"line {i}: non-finite value")
            continue
        if w <= 0 or h <= 0:
            problems.append(f"line {i}: zero/negative size")
            continue
        x1, y1, x2, y2 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        if x1 < -tol or y1 < -tol or x2 > 1 + tol or y2 > 1 + tol:
            problems.append(f"line {i}: box outside image [{x1:.3f},{y1:.3f},{x2:.3f},{y2:.3f}]")
            continue
        key = (c, round(xc, 4), round(yc, 4), round(w, 4), round(h, 4))
        if key in seen:
            problems.append(f"line {i}: duplicate box")
            continue
        seen.add(key)
        boxes.append((c, xc, yc, w, h))
    return boxes, problems


def write_label_file(path: str | Path, boxes) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for c, xc, yc, w, h in boxes:
            fh.write(f"{int(c)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")


# ----------------------------------------------------------------------------- images
def load_image(path: str | Path) -> Image.Image:
    """Open an image, apply EXIF orientation (same convention as Ultralytics) and convert to RGB."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")


def file_sha1(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash_hex(im: Image.Image, size: int = 8) -> str:
    """64-bit difference hash. Robust to resizing/re-encoding, used for near-duplicate search."""
    g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)


def dhash_bits(hex_list: list[str]) -> np.ndarray:
    """(n, 64) bool array from hex dHash strings."""
    out = np.zeros((len(hex_list), 64), dtype=bool)
    for i, h in enumerate(hex_list):
        v = int(h, 16)
        out[i] = [(v >> (63 - k)) & 1 for k in range(64)]
    return out


def near_duplicate_pairs(bits_a: np.ndarray, bits_b: np.ndarray | None = None,
                         max_hamming: int = 4, chunk: int = 256):
    """Yield (i, j, distance) with Hamming distance <= max_hamming.

    If bits_b is None, compares A with itself and returns each pair once (i < j).
    """
    same = bits_b is None
    B = bits_a if same else bits_b
    for s in range(0, len(bits_a), chunk):
        A = bits_a[s:s + chunk]
        d = (A[:, None, :] != B[None, :, :]).sum(axis=2)
        ii, jj = np.nonzero(d <= max_hamming)
        for i, j in zip(ii, jj):
            gi = s + int(i)
            if same and int(j) <= gi:
                continue
            yield gi, int(j), int(d[i, j])


# ----------------------------------------------------------------------------- union-find
class UnionFind:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            self.p[rb] = ra


# ----------------------------------------------------------------------------- IO
def write_csv(path: str | Path, rows: list[dict], fields: list[str] | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0].keys()) if rows else [])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")
