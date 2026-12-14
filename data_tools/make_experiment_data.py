"""Resolve configs/experiments.yaml against the registry and materialise one YOLO dataset per data mix.

    python -m data_tools.make_experiment_data plan  --registry registry --exp configs/experiments.yaml --out plan
    python -m data_tools.make_experiment_data build --registry registry --exp configs/experiments.yaml \
           --plan plan/plan.json --hue-root ... --public-root ... --out exp_data

Rules (all derived from the reviewer's comments)
 - Sizes are counted in ORIGINAL images. Augmented copies are reported separately.
 - Training originals are drawn from pool_train only, validation originals from pool_val only.
 - Sampling is NESTED: for each source a fixed permutation (data_seed) is taken and every config uses
   its first n images -> e.g. the Hue images of 40:60 are a superset of those of 50:50.
 - Offline augmentation only on the training part, after sampling; validation is never augmented.
 - Images are resized so that the long side = max_side (labels are normalised, so unchanged);
   this only speeds up loading - YOLO letterboxes to imgsz=640 anyway.
 - 'hue_val_decision' = ALL Hue pool_val originals; shared by every configuration and used for
   decisions (model choice, ratio choice) instead of the test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import yaml
from PIL import Image

from .augment import DEFAULT_AUG, augment, copy_rng
from .common import load_image, parse_label_file, read_csv, write_json, write_label_file

SOURCES = ("public", "hue")


# ----------------------------------------------------------------------------- planning
def _pool(manifest, source, role):
    return sorted((r for r in manifest if r["source"] == source and r["role"] == role), key=lambda r: r["image_id"])


def _perm(rows, data_seed, tag):
    rows = rows[:]
    random.Random(f"{data_seed}|{tag}").shuffle(rows)
    return rows


def resolve_sizes(exp, pools):
    H = len(pools[("hue", "pool_train")])
    P = len(pools[("public", "pool_train")])
    r10 = lambda x: int(x // 10 * 10)  # noqa: E731
    named = {
        "N": r10(H),                       # all-Hue config (TN2) must fit -> N = Hue train pool
        "N_2H": 2 * r10(H),                # 50:50 using all Hue
        "N_H_over_0.3": r10(r10(H) / 0.3),  # 70:30 using all Hue
    }
    named.update({k: int(v) for k, v in (exp.get("sizes") or {}).items()})
    return named, H, P


def data_id_of(n_pub, n_hue):
    return f"P{n_pub:04d}_H{n_hue:04d}"


def make_plan(manifest, exp):
    pools = {(s, r): _pool(manifest, s, r) for s in SOURCES for r in ("pool_train", "pool_val")}
    sizes, H, P = resolve_sizes(exp, pools)
    vratio = exp.get("val_frac", 0.30)
    aug_copies = int(exp.get("aug_copies", 2))
    datasets, configs = {}, []
    for c in exp["configs"]:
        total = sizes[c["size"]] if isinstance(c["size"], str) else int(c["size"])
        rp = float(c["public_ratio"])
        n_hue = int(round(total * (1 - rp)))
        n_pub = total - n_hue
        if n_hue > H or n_pub > P:
            raise SystemExit(f"config {c['id']}: needs {n_pub} public / {n_hue} Hue train originals, "
                             f"pools have {P} / {H}")
        v_total = int(round(total * vratio / (1 - vratio)))
        v_hue_req = int(round(v_total * (1 - rp)))
        v_pub_req = v_total - v_hue_req
        v_hue = min(v_hue_req, len(pools[("hue", "pool_val")]))
        v_pub = min(v_pub_req, len(pools[("public", "pool_val")]))
        did = data_id_of(n_pub, n_hue)
        datasets.setdefault(did, {
            "train": {"public": n_pub, "hue": n_hue},
            "val": {"public": v_pub, "hue": v_hue},
            "val_requested": {"public": v_pub_req, "hue": v_hue_req},
            "val_capped": (v_pub, v_hue) != (v_pub_req, v_hue_req),
            "aug_copies": aug_copies,
            "train_images_after_aug": total * (1 + aug_copies),
        })
        configs.append({**c, "total_originals": total, "data_id": did})
    seeds = [int(s) for s in exp["seeds"]]
    stage_order = exp.get("stage_priority", [1, 2, 3, 0])
    runs, seen = [], set()
    for seed in seeds:  # seed-major: if time runs out, every table still has the same seeds
        for st in stage_order:
            for c in configs:
                if c["stage"] != st:
                    continue
                rid = f"{c['model']}__{c['data_id']}__s{seed}"
                if rid in seen:
                    continue  # e.g. TN3 == 50:50 == model-selection YOLO11n -> trained once, reused
                seen.add(rid)
                runs.append({"run_id": rid, "model": c["model"], "data_id": c["data_id"], "seed": seed,
                             "train_originals": datasets[c["data_id"]]["train"],
                             "train_images": datasets[c["data_id"]]["train_images_after_aug"]})
    return {"data_seed": int(exp["data_seed"]), "sizes": sizes,
            "pools": {f"{s}/{r}": len(v) for (s, r), v in pools.items()},
            "datasets": datasets, "configs": configs, "runs": runs,
            "hue_val_decision": len(pools[("hue", "pool_val")]),
            "augmentation": {**DEFAULT_AUG, **(exp.get("augmentation") or {})}}


def table2_rows(plan, manifest):
    """Rows for the paper's Bảng 2 (one per configuration)."""
    by_id = {r["image_id"]: r for r in manifest}
    rows = []
    for c in plan["configs"]:
        d = plan["datasets"][c["data_id"]]
        rows.append({
            "config": c["id"], "stage": c["stage"], "model": c["model"], "public_ratio": c["public_ratio"],
            "train_public_orig": d["train"]["public"], "train_hue_orig": d["train"]["hue"],
            "train_orig_total": d["train"]["public"] + d["train"]["hue"],
            "train_after_aug": d["train_images_after_aug"],
            "val_public": d["val"]["public"], "val_hue": d["val"]["hue"],
            "val_total": d["val"]["public"] + d["val"]["hue"],
            "val_capped": d["val_capped"], "data_id": c["data_id"],
        })
    del by_id
    return rows


# ----------------------------------------------------------------------------- building
def _spec_hash(spec, data_seed, aug_cfg, max_side):
    s = json.dumps([spec["train"], spec["val"], spec["aug_copies"], data_seed, aug_cfg, max_side], sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def _save_resized(im: Image.Image, dst: Path, max_side: int):
    w, h = im.size
    s = max_side / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    im.save(dst, quality=95)


def _safe_name(image_id: str) -> str:
    return hashlib.sha1(image_id.encode()).hexdigest()[:10] + "_" + Path(image_id).stem[:60]


def write_split(rows, roots, out_dir: Path, max_side: int, aug_copies=0, data_seed=0, aug_cfg=None):
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    listing, n_aug, n_dropped = [], 0, 0
    for r in rows:
        src_root = Path(roots[r["source"]])
        im = load_image(src_root / r["rel_image"])
        boxes, _ = parse_label_file(src_root / r["rel_label"] if r["rel_label"] else None)
        base = _safe_name(r["image_id"])
        _save_resized(im, out_dir / "images" / f"{base}.jpg", max_side)
        write_label_file(out_dir / "labels" / f"{base}.txt", boxes)
        listing.append({"file": f"{base}.jpg", "image_id": r["image_id"], "copy": 0, "ops": "", "n_boxes": len(boxes)})
        if aug_copies:
            # downscale first (fast, and identical to what the model sees), then augment
            w, h = im.size
            s = min(1.0, max_side / max(w, h))
            small = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS) if s < 1 else im
            for k in range(1, aug_copies + 1):
                aim, aboxes, ops = augment(small, boxes, copy_rng(data_seed, r["image_id"], k), aug_cfg)
                n_dropped += len(boxes) - len(aboxes)
                aim.save(out_dir / "images" / f"{base}__aug{k}.jpg", quality=95)
                write_label_file(out_dir / "labels" / f"{base}__aug{k}.txt", aboxes)
                listing.append({"file": f"{base}__aug{k}.jpg", "image_id": r["image_id"], "copy": k,
                                "ops": "+".join(ops), "n_boxes": len(aboxes)})
                n_aug += 1
    return listing, n_aug, n_dropped


def build_dataset(data_id, spec, manifest, roots, out_root, data_seed, aug_cfg, max_side=640):
    out = Path(out_root) / data_id
    h = _spec_hash(spec, data_seed, aug_cfg, max_side)
    done = out / "counts.json"
    if done.exists() and json.loads(done.read_text(encoding="utf-8")).get("spec_hash") == h:
        return json.loads(done.read_text(encoding="utf-8"))
    if out.exists():
        shutil.rmtree(out)
    sel = {"train": [], "val": []}
    for src in SOURCES:
        sel["train"] += _perm(_pool(manifest, src, "pool_train"), data_seed, f"{src}/train")[:spec["train"][src]]
        sel["val"] += _perm(_pool(manifest, src, "pool_val"), data_seed, f"{src}/val")[:spec["val"][src]]
    tl, n_aug, n_drop = write_split(sel["train"], roots, out / "train", max_side, spec["aug_copies"], data_seed, aug_cfg)
    vl, _, _ = write_split(sel["val"], roots, out / "val", max_side)
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": out.resolve().as_posix(), "train": "train/images", "val": "val/images",
        "names": {0: "pothole"}}, sort_keys=False), encoding="utf-8")
    counts = {
        "data_id": data_id, "spec_hash": h, "spec": spec,
        "train_originals": len(sel["train"]), "train_augmented_copies": n_aug,
        "train_images_total": len(tl), "val_images": len(vl),
        "train_negatives_orig": sum(int(r["is_negative"]) for r in sel["train"]),
        "val_negatives": sum(int(r["is_negative"]) for r in sel["val"]),
        "train_boxes_orig": sum(int(r["n_boxes"]) for r in sel["train"]),
        "train_boxes_total": sum(x["n_boxes"] for x in tl),
        "boxes_dropped_by_rotation": n_drop,
        "val_boxes": sum(int(r["n_boxes"]) for r in sel["val"]),
        "train_image_ids": [r["image_id"] for r in sel["train"]],
        "val_image_ids": [r["image_id"] for r in sel["val"]],
    }
    assert not set(counts["train_image_ids"]) & set(counts["val_image_ids"]), "train/val overlap"
    write_json(out / "files_train.json", tl)
    write_json(out / "files_val.json", vl)
    write_json(done, counts)
    return counts


def build_decision_val(manifest, roots, out_root, max_side=640):
    out = Path(out_root) / "hue_val_decision"
    rows = _pool(manifest, "hue", "pool_val")
    if (out / "data.yaml").exists() and len(list((out / "val" / "images").glob("*.jpg"))) == len(rows):
        return out / "data.yaml"
    if out.exists():
        shutil.rmtree(out)
    write_split(rows, roots, out / "val", max_side)
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": out.resolve().as_posix(), "train": "val/images", "val": "val/images",
        "names": {0: "pothole"}}, sort_keys=False), encoding="utf-8")
    return out / "data.yaml"


def build_hue_test(manifest, roots, out_root, max_side=640):
    """Group-held-out Hue test set (role 'test' in the registry), never augmented. Used only by notebook 03."""
    rows = sorted((r for r in manifest if r["role"] == "test"), key=lambda r: r["image_id"])
    if not rows:
        return None
    out = Path(out_root) / "hue_test"
    if out.exists():
        shutil.rmtree(out)
    write_split(rows, roots, out / "test", max_side)
    (out / "data.yaml").write_text(yaml.safe_dump({
        "path": out.resolve().as_posix(), "train": "test/images", "val": "test/images", "test": "test/images",
        "names": {0: "pothole"}}, sort_keys=False), encoding="utf-8")
    write_json(out / "test_set.json", {
        "images": len(rows), "with_pothole": sum(1 for r in rows if not int(r["is_negative"])),
        "without_pothole": sum(int(r["is_negative"]) for r in rows),
        "boxes": sum(int(r["n_boxes"]) for r in rows), "groups": len({r["group"] for r in rows}),
        "image_ids": [r["image_id"] for r in rows]})
    return out / "data.yaml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--registry", required=True)
    p.add_argument("--exp", default="configs/experiments.yaml")
    p.add_argument("--out", default="plan")
    b = sub.add_parser("build")
    b.add_argument("--registry", required=True)
    b.add_argument("--plan", required=True)
    b.add_argument("--hue-root", required=True)
    b.add_argument("--public-root", required=True)
    b.add_argument("--out", default="exp_data")
    b.add_argument("--max-side", type=int, default=640)
    b.add_argument("--only", nargs="*", help="data_ids to build (default all)")
    a = ap.parse_args()
    manifest = read_csv(Path(a.registry) / "manifest.csv")
    if a.cmd == "plan":
        from .common import write_csv
        exp = yaml.safe_load(open(a.exp, encoding="utf-8"))
        plan = make_plan(manifest, exp)
        write_json(Path(a.out) / "plan.json", plan)
        rows = table2_rows(plan, manifest)
        write_csv(Path(a.out) / "table2_counts.csv", rows)
        for r in rows:
            print(r)
        print(f"{len(plan['runs'])} unique training runs")
    else:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        roots = {"hue": a.hue_root, "public": a.public_root}
        for did, spec in plan["datasets"].items():
            if a.only and did not in a.only:
                continue
            c = build_dataset(did, spec, manifest, roots, a.out, plan["data_seed"], plan["augmentation"], a.max_side)
            print(did, {k: v for k, v in c.items() if not k.endswith("_ids") and k != "spec"})
        print("decision val:", build_decision_val(manifest, roots, a.out, a.max_side))
        print("hue test:", build_hue_test(manifest, roots, a.out, a.max_side))


if __name__ == "__main__":
    main()
