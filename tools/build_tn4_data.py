"""Dựng dữ liệu bổ sung cho Thí nghiệm 4 (TN4) từ các bản xuất Roboflow (YOLO) – chạy trên máy Windows (CPU).

    python -m tools.build_tn4_data

Đầu vào : data/hue_moi_export/<đường>/train/{images,labels} (Roboflow, 1 lớp, ảnh nền = nhãn rỗng)
          data/hue_moi_raw/mapping.csv (tên gốc <-> tên mới, để đặt mã ảnh dễ đọc)
Đầu ra  : dist/tn4_newdata/ + dist/tn4_newdata.zip (tải lên Kaggle làm dataset "tn4-newdata")
          train_pos/     ảnh CÓ ổ gà của tập train (gốc + 3 bản tăng cường TN4_AUG, có nhòe chuyển động nhẹ)
          train_neg/     ảnh NỀN khó của tập train (gốc + 2 bản tăng cường)
          train_blurneg/ ảnh NỀN train bị làm nhòe MẠNH (2 bản/ảnh, nhãn rỗng) – chống nhận nhầm vệt nhòe (TN4-3)
          val/, test/ ảnh gốc (không tăng cường), cả ảnh có ổ gà lẫn ảnh nền
          split.csv, counts.json, report.md

Quy tắc giống Giai đoạn 0–3: chia THEO NHÓM (ảnh cùng cảnh/gần trùng ở chung một tập), chia trước rồi mới
tăng cường, chỉ tăng cường train, ảnh thu nhỏ cạnh dài 640, kiểm tra rò rỉ bằng assertion.
"""
import csv
import hashlib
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
from data_tools.augment import TN4_AUG, augment, blur_negative, copy_rng                       # noqa: E402
from data_tools.common import (UnionFind, dhash_bits, dhash_hex, file_sha1, load_image,  # noqa: E402
                               near_duplicate_pairs, parse_label_file, write_label_file)
from data_tools.group_images import visual_groups                             # noqa: E402

EXPORT = ROOT / "data" / "hue_moi_export"
OUT = ROOT / "dist" / "tn4_newdata"
STREETS = ["duongxau", "lengocat", "dienbienphu"]
DATA_SEED, SPLIT_SEED, MAX_SIDE = 2026, 2026, 640
AUG_COPIES = {"pos": 3, "neg": 2}   # ảnh có ổ gà: gốc + 3 bản (41 ảnh -> 164); ảnh nền: gốc + 2 bản
BLURNEG_COPIES = 2                    # ảnh nền nhòe mạnh (TN4-3): 2 bản/ảnh nền train, nhãn rỗng
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
OLD_TEST = ROOT / "kaggle_outputs" / "nb03" / "paper_results" / "test_set_report" / "test_set.json"


def load_records():
    orig2new = {}
    mp = ROOT / "data" / "hue_moi_raw" / "mapping.csv"
    if mp.exists():
        for r in csv.DictReader(open(mp, encoding="utf-8-sig")):
            if r["new_name"]:
                orig2new[Path(r["original_name"]).stem.lower()] = Path(r["new_name"]).stem
    recs = []
    for st in STREETS:
        root = EXPORT / st / "train"
        for im in sorted((root / "images").glob("*")):
            m = re.match(r"(.+?)_(jpg|jpeg|png)\.rf\.", im.name, re.I)
            stem = m.group(1) if m else im.stem
            nice = stem if stem.startswith(st) else orig2new.get(stem.lower(), f"{st}_{stem[:12]}")
            lb = root / "labels" / (im.stem + ".txt")
            if not lb.exists():
                raise SystemExit(f"Thiếu nhãn: {im} – ảnh nền phải được 'Mark Null' trên Roboflow")
            boxes, probs = parse_label_file(lb)
            if probs:
                raise SystemExit(f"Nhãn lỗi {lb}: {probs}")
            recs.append(dict(image_id=f"{st}/{nice}", street=st, path=im, boxes=boxes, n_boxes=len(boxes),
                             is_negative=int(len(boxes) == 0)))
    return recs


def group_records(recs):
    paths = [str(r["path"]) for r in recs]
    for r in recs:
        r["sha1"] = file_sha1(r["path"])
        r["dhash"] = dhash_hex(load_image(r["path"]))
    labels, mode = visual_groups(paths, n_groups=max(2, len(recs) // 2), max_group=6)
    uf = UnionFind(range(len(recs)))
    for i in range(len(recs)):                      # cùng cụm hình ảnh
        for j in range(i + 1, len(recs)):
            if labels[i] == labels[j]:
                uf.union(i, j)
    bits = dhash_bits([r["dhash"] for r in recs])
    for i, j, _ in near_duplicate_pairs(bits, max_hamming=6):   # gần trùng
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


def split_groups(recs):
    groups = defaultdict(lambda: [0, 0])            # nhóm -> [ảnh có ổ gà, ảnh nền]
    for r in recs:
        groups[r["group"]][r["is_negative"]] += 1
    n_pos = sum(v[0] for v in groups.values()); n_neg = sum(v[1] for v in groups.values())
    target = {s: (FRAC[s] * n_pos, FRAC[s] * n_neg) for s in FRAC}
    rng = random.Random(SPLIT_SEED)
    keys = sorted(groups)
    best, best_score = None, 1e9
    for _ in range(30000):
        assign = {g: rng.choices(["train", "val", "test"], weights=[0.7, 0.15, 0.15])[0] for g in keys}
        cnt = {s: [0, 0] for s in FRAC}
        for g, s in assign.items():
            cnt[s][0] += groups[g][0]; cnt[s][1] += groups[g][1]
        if min(cnt["val"][0], cnt["test"][0], cnt["val"][1], cnt["test"][1]) == 0:
            continue
        score = sum(abs(cnt[s][0] - target[s][0]) + abs(cnt[s][1] - target[s][1]) for s in FRAC)
        if score < best_score:
            best, best_score = assign, score
    for r in recs:
        r["split"] = best[r["group"]]


def check_leakage(recs):
    by = defaultdict(set)
    for r in recs:
        by[r["group"]].add(r["split"])
    assert all(len(v) == 1 for v in by.values()), "một nhóm nằm ở 2 tập"
    sha = defaultdict(set)
    for r in recs:
        sha[r["sha1"]].add(r["split"])
    assert all(len(v) == 1 for v in sha.values()), "ảnh trùng hệt ở 2 tập"
    bits = dhash_bits([r["dhash"] for r in recs])
    for i, j, d in near_duplicate_pairs(bits, max_hamming=4):
        assert recs[i]["split"] == recs[j]["split"], f"ảnh gần trùng ở 2 tập: {recs[i]['image_id']} {recs[j]['image_id']}"
    # so với tập test 80 ảnh cũ (không được có ảnh gần trùng)
    old = [ROOT / "data" / "hue_clean" / "images" / Path(x).name
           for x in json.loads(OLD_TEST.read_text(encoding="utf-8"))["image_ids"]]
    ob = dhash_bits([dhash_hex(load_image(p)) for p in old])
    close = list(near_duplicate_pairs(bits, ob, max_hamming=6))
    assert not close, f"ảnh mới gần trùng ảnh test cũ: {[(recs[i]['image_id'], old[j].name) for i, j, _ in close]}"
    return "passed"


def save_resized(im, dst):
    w, h = im.size
    s = min(1.0, MAX_SIDE / max(w, h))
    small = im.resize((max(1, round(w * s)), max(1, round(h * s)))) if s < 1 else im
    small.save(dst, quality=95)
    return small


def write(recs):
    if OUT.exists():
        shutil.rmtree(OUT)
    n_aug, dropped, ops_count, n_blurneg = 0, 0, Counter(), 0
    for r in recs:
        sub = {"train": "train_neg" if r["is_negative"] else "train_pos"}.get(r["split"], r["split"])
        d = OUT / sub
        (d / "images").mkdir(parents=True, exist_ok=True); (d / "labels").mkdir(parents=True, exist_ok=True)
        base = "tn4_" + r["image_id"].replace("/", "_")
        small = save_resized(load_image(r["path"]), d / "images" / f"{base}.jpg")
        write_label_file(d / "labels" / f"{base}.txt", r["boxes"])
        if r["split"] == "train":
            for k in range(1, AUG_COPIES["neg" if r["is_negative"] else "pos"] + 1):
                aim, ab, ops = augment(small, r["boxes"], copy_rng(DATA_SEED, "tn4|" + r["image_id"], k), TN4_AUG)
                dropped += len(r["boxes"]) - len(ab)
                aim.save(d / "images" / f"{base}__aug{k}.jpg", quality=95)
                write_label_file(d / "labels" / f"{base}__aug{k}.txt", ab)
                n_aug += 1
                ops_count.update(re.sub(r"[-+]?[\d.@]+", "", o) for o in ops)
            if r["is_negative"]:   # ảnh nền nhòe mạnh, nhãn rỗng (chỉ từ ảnh chắc chắn không có ổ gà)
                db = OUT / "train_blurneg"
                (db / "images").mkdir(parents=True, exist_ok=True); (db / "labels").mkdir(parents=True, exist_ok=True)
                for k in range(1, BLURNEG_COPIES + 1):
                    bim, bops = blur_negative(small, copy_rng(DATA_SEED, "blurneg|" + r["image_id"], k))
                    bim.save(db / "images" / f"{base}__blurneg{k}.jpg", quality=95)
                    write_label_file(db / "labels" / f"{base}__blurneg{k}.txt", [])
                    n_blurneg += 1
    return n_aug, dropped, ops_count, n_blurneg


def main():
    recs = load_records()
    mode = group_records(recs)
    split_groups(recs)
    leak = check_leakage(recs)
    n_aug, dropped, ops_count, n_blurneg = write(recs)
    rows = [{k: r[k] for k in ("image_id", "street", "group", "split", "n_boxes", "is_negative", "sha1", "dhash")}
            | {"export_file": r["path"].name} for r in recs]
    with open(OUT / "split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cnt = {s: {"images": 0, "with_pothole": 0, "background": 0, "boxes": 0} for s in FRAC}
    for r in recs:
        c = cnt[r["split"]]; c["images"] += 1; c["boxes"] += r["n_boxes"]
        c["background" if r["is_negative"] else "with_pothole"] += 1
    by_street = Counter((r["street"], r["split"]) for r in recs)
    counts = {"splits": cnt, "train_augmented_copies": n_aug, "train_images_total": cnt["train"]["images"] + n_aug, "train_blur_negatives": n_blurneg,
              "aug_copies": AUG_COPIES, "blurneg_copies": BLURNEG_COPIES,
              "boxes_dropped_by_rotation": dropped, "aug_ops": dict(ops_count), "augmentation": TN4_AUG,
              "groups": len({r["group"] for r in recs}), "group_features": mode, "leakage_checks": leak,
              "by_street": {f"{a}/{b}": n for (a, b), n in sorted(by_street.items())},
              "data_seed": DATA_SEED, "split_seed": SPLIT_SEED, "max_side": MAX_SIDE}
    (OUT / "counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Dữ liệu bổ sung TN4", "",
          f"{len(recs)} ảnh mới ({sum(1 - r['is_negative'] for r in recs)} có ổ gà, "
          f"{sum(r['is_negative'] for r in recs)} ảnh nền), {counts['groups']} nhóm ({mode}). Kiểm tra rò rỉ: **{leak}**.", "",
          "| Tập | Ảnh | Có ổ gà | Ảnh nền | Ổ gà |", "|---|---|---|---|---|"]
    md += [f"| {s} | {c['images']} | {c['with_pothole']} | {c['background']} | {c['boxes']} |" for s, c in cnt.items()]
    tp_, tn_ = cnt["train"]["with_pothole"], cnt["train"]["background"]
    md += ["", f"Train sau tăng cường: ảnh có ổ gà {tp_} -> {tp_ * (1 + AUG_COPIES['pos'])} (gốc + {AUG_COPIES['pos']} bản), "
           f"ảnh nền {tn_} -> {tn_ * (1 + AUG_COPIES['neg'])} (gốc + {AUG_COPIES['neg']} bản); "
           f"thêm {n_blurneg} ảnh nền nhòe mạnh (TN4-3). Phép tăng cường đã dùng: {dict(ops_count)}; "
           f"ổ gà bị loại khi xoay: {dropped}. Valid/test KHÔNG tăng cường."]
    (OUT / "report.md").write_text("\n".join(md), encoding="utf-8")
    zp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, f"tn4_newdata/{p.relative_to(OUT).as_posix()}")
    print("\n".join(md)); print("->", zp, f"{zp.stat().st_size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
