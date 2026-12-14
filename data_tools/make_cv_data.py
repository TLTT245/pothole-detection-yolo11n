"""Plan and build the cross-validation data sets (configs/cv.yaml + folds.csv from make_folds.py).

    python -m data_tools.make_cv_data plan  --registry registry --folds cv_prep/folds.csv --cv configs/cv.yaml --out cv_prep
    python -m data_tools.make_cv_data build --registry registry --plan cv_prep/cv_plan.json \
           --hue-root ... --public-root ... --out cv_data

Per fold f (K folds):
    F{f}_test/      held-out Hue fold f (never augmented)                  -> final numbers of the fold
    F{f}_innerval/  Hue fold (f+offset) mod K (never augmented)            -> early stopping + best.pt, SAME for
                                                                              every configuration of the fold
    F{f}_P###_H###/ training images of one configuration (+ offline aug), its data.yaml 'val' points to F{f}_innerval
Rules kept from the paper: sizes in ORIGINAL images; nested sampling (fixed permutation, first n); augmentation
only on training images after sampling; public images = public pool_train with the paper's permutation.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from .augment import DEFAULT_AUG
from .common import read_csv, write_json
from .make_experiment_data import _perm, _pool, _spec_hash, write_split


def _r10(x):
    return int(x // 10 * 10)


def fold_roles(folds: dict, k: int, f: int, offset: int) -> dict:
    inner = (f + offset) % k
    return {iid: ("test" if fo == f else "inner_val" if fo == inner else "train") for iid, fo in folds.items()}


def make_cv_plan(manifest: list[dict], folds_rows: list[dict], cv: dict) -> dict:
    k, off = int(cv["k_folds"]), int(cv.get("inner_val_offset", 1))
    assert 1 <= off < k
    folds = {r["image_id"]: int(r["fold"]) for r in folds_rows}
    pub_pool = _pool(manifest, "public", "pool_train")
    per_fold = []
    for f in range(k):
        roles = fold_roles(folds, k, f, off)
        per_fold.append({role: sorted(i for i, ro in roles.items() if ro == role) for role in ("train", "inner_val", "test")})
    n_min = min(len(p["train"]) for p in per_fold)
    sizes = {"N": _r10(n_min), "N_2H": 2 * _r10(n_min)}
    sizes.update({kk: int(v) for kk, v in (cv.get("sizes") or {}).items()})
    aug = int(cv.get("aug_copies", 2))
    datasets, fold_data, runs = {}, {}, []
    for f in range(k):
        fold_data[f] = {}
        for c in cv["configs"]:
            total = sizes[c["size"]] if isinstance(c["size"], str) else int(c["size"])
            n_hue = int(round(total * (1 - float(c["public_ratio"]))))
            n_pub = total - n_hue
            if n_hue > len(per_fold[f]["train"]) or n_pub > len(pub_pool):
                raise SystemExit(f"fold {f} config {c['id']}: needs {n_pub} public / {n_hue} Hue, "
                                 f"have {len(pub_pool)} / {len(per_fold[f]['train'])}")
            did = f"F{f}_P{n_pub:04d}_H{n_hue:04d}"
            datasets.setdefault(did, {"fold": f, "train": {"public": n_pub, "hue": n_hue}, "aug_copies": aug,
                                      "train_images_after_aug": total * (1 + aug)})
            fold_data[f][c["id"]] = did
    seeds = [int(s) for s in cv["seeds"]]
    seen = {}
    for seed in seeds:                 # seed-major, then fold-major: an early stop still leaves complete folds
        for f in range(k):
            for c in cv["configs"]:
                did = fold_data[f][c["id"]]
                rid = f"{c['model']}__{did}__s{seed}"
                if rid in seen:        # two configs with identical data -> trained once
                    seen[rid]["configs"].append(c["id"])
                    continue
                job = {"run_id": rid, "model": c["model"], "data_id": did, "seed": seed, "fold": f,
                       "configs": [c["id"]], "train_originals": datasets[did]["train"],
                       "train_images": datasets[did]["train_images_after_aug"],
                       "eval_sets": {"inner_val": {"data": f"F{f}_innerval/data.yaml", "split": "val"},
                                     "test_fold": {"data": f"F{f}_test/data.yaml", "split": "test"}}}
                seen[rid] = job
                runs.append(job)
    return {"kind": "cv", "k_folds": k, "inner_val_offset": off, "fold_seed": cv.get("fold_seed"),
            "data_seed": int(cv["data_seed"]), "sizes": sizes, "seeds": seeds,
            "configs": cv["configs"], "reference_config": cv.get("reference_config"),
            "fold_sets": {f: {r: len(v) for r, v in per_fold[f].items()} for f in range(k)},
            "fold_members": {f: per_fold[f] for f in range(k)},
            "datasets": datasets, "fold_data": fold_data, "runs": runs,
            "augmentation": {**DEFAULT_AUG, **(cv.get("augmentation") or {})}}


def _members(plan, f) -> dict:
    """fold_members[f]; keys are ints in memory and strings after a JSON round trip."""
    m = plan["fold_members"]
    return m[f] if f in m else m[str(f)]


def _yaml(path: Path, d: dict):
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")


def build_fold_eval_sets(plan, manifest, roots, out_root: Path, max_side=640):
    by_id = {r["image_id"]: r for r in manifest}
    out = {}
    for f, mem in plan["fold_members"].items():
        for kind, role, split in (("innerval", "inner_val", "val"), ("test", "test", "test")):
            d = out_root / f"F{f}_{kind}"
            rows = [by_id[i] for i in mem[role]]
            if (d / "data.yaml").exists() and len(list((d / split / "images").glob("*.jpg"))) == len(rows):
                continue
            shutil.rmtree(d, ignore_errors=True)
            listing, _, _ = write_split(rows, roots, d / split, max_side)
            _yaml(d / "data.yaml", {"path": d.resolve().as_posix(), "train": f"{split}/images",
                                    "val": f"{split}/images", "test": f"{split}/images", "names": {0: "pothole"}})
            write_json(d / f"files_{split}.json", listing)
            write_json(d / "set.json", {"fold": int(f), "role": role, "images": len(rows),
                                        "negatives": sum(int(r["is_negative"]) for r in rows),
                                        "boxes": sum(int(r["n_boxes"]) for r in rows),
                                        "groups": len({r["group"] for r in rows}),
                                        "image_ids": [r["image_id"] for r in rows]})
            out[d.name] = len(rows)
    return out


def build_cv_dataset(data_id, spec, plan, manifest, roots, out_root: Path, max_side=640):
    out = out_root / data_id
    f = spec["fold"]
    h = _spec_hash({"train": spec["train"], "val": {"fold": f}, "aug_copies": spec["aug_copies"]},
                   plan["data_seed"], plan["augmentation"], max_side)
    done = out / "counts.json"
    if done.exists() and json.loads(done.read_text(encoding="utf-8")).get("spec_hash") == h:
        return json.loads(done.read_text(encoding="utf-8"))
    shutil.rmtree(out, ignore_errors=True)
    by_id = {r["image_id"]: r for r in manifest}
    hue_pool = sorted((by_id[i] for i in _members(plan, f)["train"]), key=lambda r: r["image_id"])
    sel =(_perm(_pool(manifest, "public", "pool_train"), plan["data_seed"], "public/train")[:spec["train"]["public"]]
           + _perm(hue_pool, plan["data_seed"], f"hue/train/F{f}")[:spec["train"]["hue"]])
    tl, n_aug, n_drop = write_split(sel, roots, out / "train", max_side, spec["aug_copies"], plan["data_seed"],
                                    plan["augmentation"])
    inner = out_root / f"F{f}_innerval"
    _yaml(out / "data.yaml", {"path": out.resolve().as_posix(), "train": "train/images",
                              "val": f"../F{f}_innerval/val/images", "names": {0: "pothole"}})
    inner_set = json.loads((inner / "set.json").read_text(encoding="utf-8"))
    test_set = json.loads((out_root / f"F{f}_test" / "set.json").read_text(encoding="utf-8"))
    tr_ids = [r["image_id"] for r in sel]
    # leakage: no training image (or its group) in the inner validation or test fold
    grp = {r["image_id"]: r["group"] for r in manifest}
    for other in (inner_set, test_set):
        assert not set(tr_ids) & set(other["image_ids"]), f"{data_id}: train/{other['role']} overlap"
        assert not {grp[i] for i in tr_ids if i.startswith("hue/")} & {grp[i] for i in other["image_ids"]}, \
            f"{data_id}: group shared with {other['role']}"
    counts = {
        "data_id": data_id, "fold": f, "spec_hash": h, "spec": spec,
        "train_originals": len(sel), "train_augmented_copies": n_aug, "train_images_total": len(tl),
        "train_negatives_orig": sum(int(r["is_negative"]) for r in sel),
        "train_boxes_orig": sum(int(r["n_boxes"]) for r in sel), "boxes_dropped_by_rotation": n_drop,
        "val_images": inner_set["images"], "val_negatives": inner_set["negatives"], "val_boxes": inner_set["boxes"],
        "val_is": f"F{f}_innerval (Hue, shared by every configuration of fold {f})",
        "train_image_ids": tr_ids,
    }
    write_json(out / "files_train.json", tl)
    write_json(done, counts)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--registry", required=True)
    p.add_argument("--folds", required=True)
    p.add_argument("--cv", default="configs/cv.yaml")
    p.add_argument("--out", default="cv_prep")
    b = sub.add_parser("build")
    b.add_argument("--registry", required=True)
    b.add_argument("--plan", required=True)
    b.add_argument("--hue-root", required=True)
    b.add_argument("--public-root", required=True)
    b.add_argument("--out", default="cv_data")
    b.add_argument("--max-side", type=int, default=640)
    a = ap.parse_args()
    manifest = read_csv(Path(a.registry) / "manifest.csv")
    if a.cmd == "plan":
        cv = yaml.safe_load(open(a.cv, encoding="utf-8"))
        plan = make_cv_plan(manifest, read_csv(a.folds), cv)
        write_json(Path(a.out) / "cv_plan.json", plan)
        print("sizes:", plan["sizes"], "| fold sets:", plan["fold_sets"])
        print(len(plan["datasets"]), "datasets,", len(plan["runs"]), "runs")
    else:
        plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
        roots = {"hue": a.hue_root, "public": a.public_root}
        out = Path(a.out)
        print(build_fold_eval_sets(plan, manifest, roots, out, a.max_side))
        for did, spec in plan["datasets"].items():
            c = build_cv_dataset(did, spec, plan, manifest, roots, out, a.max_side)
            print(did, {kk: v for kk, v in c.items() if not kk.endswith("_ids") and kk != "spec"})


if __name__ == "__main__":
    main()
