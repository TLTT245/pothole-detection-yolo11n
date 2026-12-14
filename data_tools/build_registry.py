"""Build the data registry: ONE manifest that fixes, once and for all, every image's group and role.

    python -m data_tools.build_registry --hue /data/hue_raw --public /data/public_raw --out registry

Steps
 1. Audit both sources (see audit_dataset.py); malformed/corrupt images are excluded with a reason.
 2. Groups (unit of splitting, so related images never end up on both sides):
      - same original upload (Roboflow augmentation copies)        -> same group
      - identical file (SHA-1) or near duplicate (dHash <= h)       -> same group
      - Hue only: visual-similarity clusters (proxy for road/session) -> same group
 3. Cross-source near duplicates Hue~Public: the Public copy is excluded (Hue images are scarcer).
 4. Group-wise split of each source into pool_train / pool_val (default 70:30), balancing the number of
    images, negatives and boxes; the best of many random group orders is kept (seeded).
 5. Leakage assertions + reports.

Optional --hue-test N_POS N_NEG carves a Hue TEST set out of whole groups BEFORE the train/val split
(role 'test'); it is used only by notebook 03. An external test set can still be checked with leakage_check.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import random
from collections import defaultdict
from pathlib import Path

from .audit_dataset import audit_source, summary_markdown
from .common import (UnionFind, dhash_bits, near_duplicate_pairs, write_csv, write_json)
from .group_images import visual_groups

MANIFEST_FIELDS = ["image_id", "source", "rel_image", "rel_label", "export_split", "source_image",
                   "group", "role", "width", "height", "n_boxes", "is_negative", "sha1", "dhash",
                   "status", "problems"]


def group_split(records: list[dict], val_frac: float, seed: int, trials: int = 4000):
    """Assign whole groups to val so that images, negatives and boxes are each ~val_frac."""
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    names = sorted(groups)
    st = {g: (len(groups[g]), sum(x["is_negative"] for x in groups[g]), sum(x["n_boxes"] for x in groups[g]))
          for g in names}
    tot = [sum(v[k] for v in st.values()) for k in range(3)]
    tgt = [val_frac * t for t in tot]
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        order = names[:]
        rng.shuffle(order)
        val, acc = [], [0, 0, 0]
        for g in order:  # fill val up to ~target images; skip groups that would overshoot by >3%
            if acc[0] + st[g][0] <= tgt[0] * 1.03:
                val.append(g)
                acc = [acc[k] + st[g][k] for k in range(3)]
        score = sum(((acc[k] - tgt[k]) / max(tgt[k], 1)) ** 2 for k in range(3))
        if best is None or score < best[0]:
            best = (score, set(val), acc)
    score, val_groups, acc = best
    for r in records:
        r["role"] = "pool_val" if r["group"] in val_groups else "pool_train"
    return {"val_groups": len(val_groups), "train_groups": len(names) - len(val_groups),
            "val_images": acc[0], "val_negatives": acc[1], "val_boxes": acc[2],
            "target": [round(t, 1) for t in tgt], "imbalance_score": round(score, 5)}


def select_test_groups(records: list[dict], n_pos: int, n_neg: int, seed: int, trials: int = 20000):
    """Pick WHOLE groups for a held-out test set with exactly n_pos pothole images and n_neg negatives.

    Random (seeded) group orders are tried; a group is added while it does not overshoot either quota by more
    than a small tolerance; the order with the smallest overshoot (then the most groups = most diverse) wins.
    Overshoot images belong to test groups, so they can be used neither for testing (quota) nor for
    training/validation (leakage) -> they are excluded and listed. Selection never looks at model results.
    """
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    names = sorted(groups)
    gp = {g: sum(1 for x in groups[g] if not x["is_negative"]) for g in names}
    gn = {g: sum(1 for x in groups[g] if x["is_negative"]) for g in names}
    tot_p, tot_n = sum(gp.values()), sum(gn.values())
    if tot_p < n_pos or tot_n < n_neg:
        raise SystemExit(f"test quota {n_pos} pos/{n_neg} neg impossible: only {tot_p} pos/{tot_n} neg images")
    rng = random.Random(f"test|{seed}")
    best = None
    for _ in range(trials):
        order = names[:]
        rng.shuffle(order)
        sel, p, n = [], 0, 0
        for g in order:
            if p >= n_pos and n >= n_neg:
                break
            if (gp[g] and p >= n_pos) or (gn[g] and n >= n_neg):
                continue  # would only add surplus of a quota already full
            if p + gp[g] <= n_pos + 2 and n + gn[g] <= n_neg + 2:
                sel.append(g)
                p, n = p + gp[g], n + gn[g]
        if p < n_pos or n < n_neg:
            continue
        key = ((p - n_pos) + (n - n_neg), -len(sel))
        if best is None or key < best[0]:
            best = (key, sel, p, n)
    if best is None:
        raise SystemExit("no group combination reaches the test quota; lower --hue-max-group or the quota")
    _, sel, p, n = best
    chosen = [r for g in sel for r in groups[g]]
    pos = sorted((r for r in chosen if not r["is_negative"]), key=lambda r: r["image_id"])
    neg = sorted((r for r in chosen if r["is_negative"]), key=lambda r: r["image_id"])
    trim = random.Random(f"trim|{seed}")
    trim.shuffle(pos)
    trim.shuffle(neg)
    test, surplus = pos[:n_pos] + neg[:n_neg], pos[n_pos:] + neg[n_neg:]
    return test, surplus, {"test_groups": len(sel), "test_images": len(test), "test_pos": n_pos,
                           "test_neg": n_neg, "test_boxes": sum(r["n_boxes"] for r in test),
                           "surplus_excluded": len(surplus)}


def build(hue_root, public_root, out, val_frac=0.30, split_seed=2026, near_dup=4,
          hue_group_mode="auto", hue_n_groups=None, hue_max_group=20, hue_test=None):
    """hue_test = (n_pos, n_neg): carve a group-held-out Hue test set before the train/val split."""
    out = Path(out)
    (out / "audit").mkdir(parents=True, exist_ok=True)
    roots = {"hue": Path(hue_root), "public": Path(public_root)}
    all_recs, audits = [], {}
    for name, root in roots.items():
        recs, summ = audit_source(root, name, near_dup)
        if summ["looks_augmented"]:
            print(f"!! [{name}] export looks augmented ({summ['sources_with_multiple_files']} originals have "
                  f"several files). Copies are kept in one group, but you should use the raw export.")
        audits[name] = summ
        (out / "audit" / f"audit_{name}.md").write_text(summary_markdown(summ), encoding="utf-8")
        write_json(out / "audit" / f"audit_{name}.json", summ)
        all_recs += recs
    ok = [r for r in all_recs if r["status"] == "ok"]
    report = {"near_dup_hamming": near_dup}

    # --- cross-source near duplicates: drop the public copy
    hue = [r for r in ok if r["source"] == "hue"]
    pub = [r for r in ok if r["source"] == "public"]
    cross = list(near_duplicate_pairs(dhash_bits([r["dhash"] for r in hue]),
                                      dhash_bits([r["dhash"] for r in pub]), max_hamming=near_dup))
    for i, j, d in cross:
        pub[j]["status"] = "excluded"
        pub[j]["problems"] = f"near-duplicate of {hue[i]['image_id']} (d={d})"
    report["cross_source_near_duplicates"] = [(hue[i]["image_id"], pub[j]["image_id"], d) for i, j, d in cross]
    ok = [r for r in all_recs if r["status"] == "ok"]

    # --- groups
    for src in roots:
        recs = [r for r in ok if r["source"] == src]
        uf = UnionFind([r["image_id"] for r in recs])
        by = defaultdict(list)
        for r in recs:
            by[("src", r["source_image"])].append(r["image_id"])
            by[("sha", r["sha1"])].append(r["image_id"])
        for ids in by.values():
            for x in ids[1:]:
                uf.union(ids[0], x)
        bits = dhash_bits([r["dhash"] for r in recs])
        for i, j, _d in near_duplicate_pairs(bits, max_hamming=near_dup):
            uf.union(recs[i]["image_id"], recs[j]["image_id"])
        if src == "hue":
            n_groups = hue_n_groups or max(10, round(len(recs) / 5))
            labels, mode = visual_groups([roots[src] / r["rel_image"] for r in recs], n_groups,
                                         hue_max_group, hue_group_mode)
            first = {}
            for r, lab in zip(recs, labels):
                if lab in first:
                    uf.union(first[lab], r["image_id"])
                else:
                    first[lab] = r["image_id"]
            report["hue_grouping"] = {"feature_mode": mode, "n_clusters_requested": n_groups,
                                      "max_group": hue_max_group}
        roots_named = {}
        for r in recs:
            root_id = uf.find(r["image_id"])
            roots_named.setdefault(root_id, f"{src}_G{len(roots_named) + 1:04d}")
            r["group"] = roots_named[root_id]
        sizes = sorted((sum(1 for r in recs if r["group"] == g) for g in set(roots_named.values())), reverse=True)
        report[f"{src}_groups"] = {"n_groups": len(sizes), "largest": sizes[:5],
                                   "singletons": sum(1 for s in sizes if s == 1)}
        if src == "hue" and hue_test:
            test, surplus, info = select_test_groups(recs, hue_test[0], hue_test[1], split_seed)
            for r in test:
                r["role"] = "test"
            for r in surplus:
                r["role"], r["status"] = "excluded", "excluded"
                r["problems"] = "surplus image of a test group (cannot be train/val: same group as test)"
            report["hue_test"] = info
            held = {r["image_id"] for r in test + surplus}
            recs = [r for r in recs if r["image_id"] not in held]
        report[f"{src}_split"] = group_split(recs, val_frac, split_seed)

    for r in all_recs:
        if r["status"] != "ok":
            r["role"], r["group"] = "excluded", r.get("group", "")

    # --- assertions: no group, file or near-duplicate shared by any two of pool_train / pool_val / test
    roles = {k: [r for r in all_recs if r["role"] == k] for k in ("pool_train", "pool_val", "test")}
    for a, b in (("pool_train", "pool_val"), ("pool_train", "test"), ("pool_val", "test")):
        A, B = roles[a], roles[b]
        if not A or not B:
            continue
        assert not ({r["group"] for r in A} & {r["group"] for r in B}), f"group appears in {a} and {b}"
        assert not ({r["sha1"] for r in A} & {r["sha1"] for r in B}), f"identical file in {a} and {b}"
        leak = list(near_duplicate_pairs(dhash_bits([r["dhash"] for r in A]), dhash_bits([r["dhash"] for r in B]),
                                         max_hamming=near_dup))
        assert not leak, f"{len(leak)} near-duplicate pairs across {a}/{b}"
    report["assertions"] = ("passed: no shared group, no identical file, no near-duplicate (dHash<=%d) between "
                            "pool_train, pool_val and test" % near_dup)

    counts = {}
    for src in roots:
        for role in ("pool_train", "pool_val", "test", "excluded"):
            rs = [r for r in all_recs if r["source"] == src and r["role"] == role]
            counts[f"{src}/{role}"] = {"images": len(rs), "negatives": sum(r["is_negative"] for r in rs),
                                       "boxes": sum(r["n_boxes"] for r in rs)}
    report["counts"] = counts
    meta = {"created": dt.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "args": {"hue_root": str(hue_root), "public_root": str(public_root), "val_frac": val_frac,
                     "split_seed": split_seed, "near_dup": near_dup, "hue_group_mode": hue_group_mode,
                     "hue_n_groups": hue_n_groups, "hue_max_group": hue_max_group,
                     "hue_test": list(hue_test) if hue_test else None}}
    write_csv(out / "manifest.csv", all_recs, MANIFEST_FIELDS)
    write_json(out / "registry_report.json", report)
    write_json(out / "registry_meta.json", meta)
    (out / "registry_report.md").write_text(report_markdown(report), encoding="utf-8")
    return all_recs, report


def report_markdown(rep: dict) -> str:
    L = ["# Data registry report", "", "## Counts (original images, no augmentation)", "",
         "| source/role | images | negatives | boxes |", "|---|---|---|---|"]
    for k, v in rep["counts"].items():
        L.append(f"| {k} | {v['images']} | {v['negatives']} | {v['boxes']} |")
    L += ["", "## Groups and split", ""]
    for k in ("hue_grouping", "hue_groups", "hue_test", "hue_split", "public_groups", "public_split"):
        if k in rep:
            L.append(f"- **{k}**: {rep[k]}")
    L += ["", f"- Cross-source near duplicates (public copy excluded): {len(rep['cross_source_near_duplicates'])}",
          f"- Leakage assertions: {rep['assertions']}", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hue", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--out", default="registry")
    ap.add_argument("--val-frac", type=float, default=0.30)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--near-dup-hamming", type=int, default=4)
    ap.add_argument("--hue-group-mode", choices=["auto", "cnn", "basic"], default="auto")
    ap.add_argument("--hue-n-groups", type=int, default=None)
    ap.add_argument("--hue-max-group", type=int, default=20)
    ap.add_argument("--hue-test", type=int, nargs=2, metavar=("N_POS", "N_NEG"), default=None,
                    help="carve a group-held-out Hue test set, e.g. --hue-test 56 24")
    a = ap.parse_args()
    _, rep = build(a.hue, a.public, a.out, a.val_frac, a.split_seed, a.near_dup_hamming,
                   a.hue_group_mode, a.hue_n_groups, a.hue_max_group, a.hue_test)
    print(report_markdown(rep))


if __name__ == "__main__":
    main()
