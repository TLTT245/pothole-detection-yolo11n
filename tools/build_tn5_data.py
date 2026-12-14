"""TN5 – bước 3: dựng dữ liệu mặt đường ướt / vũng nước từ bản xuất Roboflow (đã gán nhãn) – chạy trên máy Windows.

    python -m tools.build_tn5_data

Đầu vào : data/tn5_export/web/   (Roboflow YOLOv11 export của ảnh crawl – bước 1: tools/prepare_tn5_raw.py)
          data/tn5_export/field/ (tùy chọn: ảnh/khung hình TỰ QUAY, đã gán nhãn)
          Mỗi export có thể có train/ valid/ test/ – Roboflow chia thế nào cũng được, ở đây GỘP lại rồi tự chia.
Đầu ra  : dist/tn5_newdata/ + dist/tn5_newdata.zip (tải lên Kaggle làm dataset "tn5-newdata")
          train_pos/  ảnh CÓ ổ gà (gốc + 3 bản tăng cường TN4_AUG)  – ổ gà đọng nước / ổ gà trên đường ướt
          train_neg/  ảnh KHÔNG có ổ gà (gốc + 2 bản)                – vũng nước, mặt đường ướt, nắp cống ướt…
          val/, test/ chỉ từ ảnh TỰ QUAY (field), chia theo nhóm; ảnh WEB không bao giờ vào val/test
          split.csv, counts.json, report.md

Quy tắc như TN4: chia theo nhóm (ảnh cùng cảnh / gần trùng chung một tập), chia trước rồi mới tăng cường, chỉ tăng
cường train, cạnh dài 640, kiểm tra rò rỉ (trong TN5, với test 80 ảnh cũ và với val/test thực địa TN4).
"""
import csv
import json
import random
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_tools.augment import TN4_AUG, augment, copy_rng                        # noqa: E402
from data_tools.common import (UnionFind, dhash_bits, dhash_hex, file_sha1, load_image,  # noqa: E402
                               near_duplicate_pairs, parse_label_file, write_label_file)
from data_tools.group_images import visual_groups                                 # noqa: E402

EXPORT = ROOT / "data" / "tn5_export"
OUT = ROOT / "dist" / "tn5_newdata"
DATA_SEED, SPLIT_SEED, MAX_SIDE = 2026, 2026, 640
AUG_COPIES = {"pos": 3, "neg": 2}          # giống TN4
FIELD_FRAC = {"train": 0.60, "val": 0.15, "test": 0.25}
OLD_TEST = ROOT / "kaggle_outputs" / "nb03" / "paper_results" / "test_set_report" / "test_set.json"
TN4_HELD = [ROOT / "dist" / "tn4_newdata" / s / "images" for s in ("val", "test")]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_records():
    recs, seen = [], {}
    for st in ("web", "field"):
        root = EXPORT / st
        if not root.exists():
            continue
        for imdir in sorted(root.rglob("images")):
            for im in sorted(imdir.iterdir()):
                if im.suffix.lower() not in IMG_EXT:
                    continue
                m = re.match(r"(.+?)_(jpg|jpeg|png|webp)\.rf\.", im.name, re.I)
                stem = m.group(1) if m else im.stem
                if stem in seen:
                    raise SystemExit(f"Ảnh {stem} xuất hiện 2 lần ({seen[stem]} và {im}) – export Roboflow có TĂNG CƯỜNG? "
                                     "Hãy export lại với Augmentation = None.")
                seen[stem] = im
                lb = im.parent.parent / "labels" / (im.stem + ".txt")
                if not lb.exists():
                    raise SystemExit(f"Thiếu nhãn: {im} – ảnh không có ổ gà phải được 'Mark Null' trên Roboflow")
                boxes, probs = parse_label_file(lb)
                if probs:
                    raise SystemExit(f"Nhãn lỗi {lb}: {probs}")
                recs.append(dict(image_id=f"tn5_{st}/{stem}", source_type=st, path=im, boxes=boxes,
                                 n_boxes=len(boxes), is_negative=int(len(boxes) == 0)))
    if not recs:
        raise SystemExit(f"Chưa có export nào trong {EXPORT}/web hoặc {EXPORT}/field")
    return recs


def group_records(recs):
    for r in recs:
        r["sha1"] = file_sha1(r["path"])
        r["dhash"] = dhash_hex(load_image(r["path"]))
    labels, mode = visual_groups([str(r["path"]) for r in recs], n_groups=max(2, len(recs) // 3), max_group=8)
    uf = UnionFind(range(len(recs)))
    first = {}
    for i, lab in enumerate(labels):
        if lab in first:
            uf.union(first[lab], i)
        else:
            first[lab] = i
    for i, j, _ in near_duplicate_pairs(dhash_bits([r["dhash"] for r in recs]), max_hamming=6):
        uf.union(i, j)
    by_sha = defaultdict(list)
    for i, r in enumerate(recs):
        by_sha[r["sha1"]].append(i)
    for v in by_sha.values():
        for k in v[1:]:
            uf.union(v[0], k)
    roots = {}
    for i, r in enumerate(recs):
        r["group"] = roots.setdefault(uf.find(i), f"g{len(roots):03d}")
    return mode


def split(recs):
    """web -> train. field -> train/val/test theo nhóm, cân bằng ảnh có ổ gà / ảnh nền. Nhóm lẫn web+field -> train."""
    by_g = defaultdict(list)
    for r in recs:
        by_g[r["group"]].append(r)
    field_groups = sorted(g for g, rs in by_g.items() if all(r["source_type"] == "field" for r in rs))
    for r in recs:
        r["split"] = "train"
    if len(field_groups) < 3:
        return
    cnt = {g: [sum(1 - r["is_negative"] for r in by_g[g]), sum(r["is_negative"] for r in by_g[g])] for g in field_groups}
    tot = [sum(v[0] for v in cnt.values()), sum(v[1] for v in cnt.values())]
    rng = random.Random(SPLIT_SEED)
    best, best_score = None, 1e18
    for _ in range(30000):
        assign = {g: rng.choices(list(FIELD_FRAC), weights=list(FIELD_FRAC.values()))[0] for g in field_groups}
        c = {s: [0, 0] for s in FIELD_FRAC}
        for g, s in assign.items():
            c[s][0] += cnt[g][0]; c[s][1] += cnt[g][1]
        if min(c["val"][0], c["test"][0]) == 0:
            continue
        score = sum(abs(c[s][k] - FIELD_FRAC[s] * tot[k]) for s in FIELD_FRAC for k in (0, 1))
        if score < best_score:
            best, best_score = assign, score
    if best:
        for g, s in best.items():
            for r in by_g[g]:
                r["split"] = s


def check_leakage(recs):
    by = defaultdict(set)
    for r in recs:
        by[r["group"]].add(r["split"])
    assert all(len(v) == 1 for v in by.values()), "một nhóm nằm ở 2 tập"
    assert not [r for r in recs if r["source_type"] == "web" and r["split"] != "train"], "ảnh web lọt vào val/test"
    bits = dhash_bits([r["dhash"] for r in recs])
    for i, j, _ in near_duplicate_pairs(bits, max_hamming=4):
        assert recs[i]["split"] == recs[j]["split"], f"gần trùng ở 2 tập: {recs[i]['image_id']} {recs[j]['image_id']}"
    held = [ROOT / "data" / "hue_clean" / "images" / Path(x).name
            for x in json.loads(OLD_TEST.read_text(encoding="utf-8"))["image_ids"]]
    held += [p for d in TN4_HELD if d.exists() for p in sorted(d.glob("*.jpg")) if "__" not in p.stem]
    hb = dhash_bits([dhash_hex(load_image(p)) for p in held])
    close = list(near_duplicate_pairs(bits, hb, max_hamming=6))
    assert not close, f"ảnh TN5 gần trùng ảnh test/val cũ: {[(recs[i]['image_id'], held[j].name) for i, j, _ in close]}"
    return "passed"


def write(recs):
    shutil.rmtree(OUT, ignore_errors=True)
    n_aug, dropped, ops = 0, 0, Counter()
    for r in recs:
        sub = ("train_neg" if r["is_negative"] else "train_pos") if r["split"] == "train" else r["split"]
        d = OUT / sub
        (d / "images").mkdir(parents=True, exist_ok=True); (d / "labels").mkdir(parents=True, exist_ok=True)
        base = "tn5_" + r["image_id"].split("/", 1)[1]
        im = load_image(r["path"])
        s = min(1.0, MAX_SIDE / max(im.size))
        small = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s)))) if s < 1 else im
        small.save(d / "images" / f"{base}.jpg", quality=95)
        write_label_file(d / "labels" / f"{base}.txt", r["boxes"])
        if r["split"] == "train":
            for k in range(1, AUG_COPIES["neg" if r["is_negative"] else "pos"] + 1):
                aim, ab, o = augment(small, r["boxes"], copy_rng(DATA_SEED, "tn5|" + r["image_id"], k), TN4_AUG)
                dropped += len(r["boxes"]) - len(ab)
                aim.save(d / "images" / f"{base}__aug{k}.jpg", quality=95)
                write_label_file(d / "labels" / f"{base}__aug{k}.txt", ab)
                n_aug += 1
                ops.update(re.sub(r"[-+]?[\d.@]+", "", x) for x in o)
    return n_aug, dropped, ops


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    recs = load_records()
    mode = group_records(recs)
    split(recs)
    leak = check_leakage(recs)
    n_aug, dropped, ops = write(recs)
    rows = [{k: r[k] for k in ("image_id", "source_type", "group", "split", "n_boxes", "is_negative", "sha1", "dhash")}
            | {"export_file": r["path"].name} for r in recs]
    with open(OUT / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cnt = {s: {"images": 0, "with_pothole": 0, "background": 0, "boxes": 0} for s in ("train", "val", "test")}
    for r in recs:
        c = cnt[r["split"]]; c["images"] += 1; c["boxes"] += r["n_boxes"]
        c["background" if r["is_negative"] else "with_pothole"] += 1
    by_src = Counter((r["source_type"], r["split"], "nền" if r["is_negative"] else "có ổ gà") for r in recs)
    counts = {"splits": cnt, "train_augmented_copies": n_aug, "aug_copies": AUG_COPIES, "augmentation": TN4_AUG,
              "boxes_dropped_by_rotation": dropped, "aug_ops": dict(ops), "groups": len({r["group"] for r in recs}),
              "group_features": mode, "leakage_checks": leak, "data_seed": DATA_SEED, "split_seed": SPLIT_SEED,
              "by_source": {"/".join(k): v for k, v in sorted(by_src.items())}, "max_side": MAX_SIDE}
    (OUT / "counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    tr = cnt["train"]
    md = ["# Dữ liệu TN5 – mặt đường ướt / vũng nước", "",
          f"{len(recs)} ảnh ({sum(1 - r['is_negative'] for r in recs)} có ổ gà, {sum(r['is_negative'] for r in recs)} ảnh nền), "
          f"{counts['groups']} nhóm ({mode}). Kiểm tra rò rỉ: **{leak}**. Ảnh web chỉ ở train.", "",
          "| Tập | Ảnh | Có ổ gà | Ảnh nền | Ổ gà |", "|---|---|---|---|---|"]
    md += [f"| {s} | {c['images']} | {c['with_pothole']} | {c['background']} | {c['boxes']} |" for s, c in cnt.items()]
    md += ["", f"Theo nguồn: {counts['by_source']}", "",
           f"Train sau tăng cường: có ổ gà {tr['with_pothole']} -> {tr['with_pothole'] * (1 + AUG_COPIES['pos'])}, "
           f"ảnh nền {tr['background']} -> {tr['background'] * (1 + AUG_COPIES['neg'])}. Ổ gà bị loại khi xoay: {dropped}.",
           "So với TN4_1 (291 ảnh gốc, 72 ảnh nền): ảnh nước nên chiếm ≤ ~25% ảnh gốc huấn luyện; notebook 06 tự giới hạn "
           "tỷ lệ ảnh nền của TN5_2 ở 35%."]
    if cnt["test"]["images"] == 0:
        md += ["", "**Chưa có tập test ướt** (không có ảnh tự quay – thư mục data/tn5_export/field). TN5 khi đó chỉ được "
               "đánh giá trên test cũ 80 ảnh, test thực địa TN4 và video; nên tự quay thêm ảnh đường ướt để có test riêng."]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    zp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, f"tn5_newdata/{p.relative_to(OUT).as_posix()}")
    print("\n".join(md)); print("->", zp, f"{zp.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
