"""Group K-fold for the Hue images (cross-validation, khóa luận chương 3).

    python -m data_tools.make_folds --registry registry --k 5 --seed 2026 --out cv_prep

Every Hue image of the registry that is usable (role pool_train, pool_val or test - i.e. the 80-image test set of
the paper is folded in too) gets exactly one fold. The unit is the registry GROUP (visual-similarity cluster +
identical / near-duplicate images), so related images never sit in two folds.

Balancing: many seeded random group orders are tried; groups are placed largest-first into the currently
emptiest fold; the assignment whose folds are closest to 1/K of the images, background images and boxes wins.
The fold assignment never looks at model results.
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from .common import read_csv, write_csv, write_json

USABLE_ROLES = ("pool_train", "pool_val", "test")


def hue_records(manifest: list[dict]) -> list[dict]:
    rows = [r for r in manifest if r["source"] == "hue" and r["role"] in USABLE_ROLES and r["status"] == "ok"]
    for r in rows:
        r["is_negative"] = int(r["is_negative"])
        r["n_boxes"] = int(r["n_boxes"])
    return sorted(rows, key=lambda r: r["image_id"])


def assign_folds(records: list[dict], k: int = 5, seed: int = 2026, trials: int = 3000) -> tuple[dict, dict]:
    """Return ({image_id: fold}, report)."""
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    names = sorted(groups)
    st = {g: (len(groups[g]), sum(x["is_negative"] for x in groups[g]), sum(x["n_boxes"] for x in groups[g]))
          for g in names}
    tot = [sum(v[i] for v in st.values()) for i in range(3)]
    tgt = [t / k for t in tot]
    rng = random.Random(f"folds|{seed}")
    best = None
    for _ in range(trials):
        jitter = {g: rng.uniform(0.8, 1.25) for g in names}
        order = sorted(names, key=lambda g: (-st[g][0] * jitter[g], g))
        fill = [[0, 0, 0] for _ in range(k)]
        assign = {}
        for g in order:
            # emptiest fold, measured on the three quantities relative to their targets
            f = min(range(k), key=lambda i: sum(fill[i][j] / max(tgt[j], 1) for j in range(3)) + rng.random() * 1e-6)
            assign[g] = f
            fill[f] = [fill[f][j] + st[g][j] for j in range(3)]
        score = sum(((fill[i][j] - tgt[j]) / max(tgt[j], 1)) ** 2 for i in range(k) for j in range(3))
        if best is None or score < best[0]:
            best = (score, assign, fill)
    score, assign, fill = best
    folds = {r["image_id"]: assign[r["group"]] for r in records}
    rep = {"k": k, "seed": seed, "trials": trials, "imbalance_score": round(score, 5),
           "total": {"images": tot[0], "negatives": tot[1], "boxes": tot[2], "groups": len(names)},
           "folds": [{"fold": i, "images": fill[i][0], "negatives": fill[i][1], "boxes": fill[i][2],
                      "groups": sum(1 for g in names if assign[g] == i)} for i in range(k)]}
    # assertions: every image exactly one fold, no group in two folds
    assert len(folds) == len(records)
    for g, rs in groups.items():
        assert len({folds[r["image_id"]] for r in rs}) == 1, f"group {g} split across folds"
    rep["assertions"] = "passed: every image in exactly one fold, no group in two folds"
    return folds, rep


def report_markdown(rep: dict) -> str:
    L = [f"# Group {rep['k']}-fold (Hue)", "",
         f"Tổng: {rep['total']['images']} ảnh, {rep['total']['negatives']} ảnh nền, {rep['total']['boxes']} ổ gà, "
         f"{rep['total']['groups']} nhóm. Seed {rep['seed']}, {rep['trials']} lần thử, độ lệch {rep['imbalance_score']}.", "",
         "| Fold | Ảnh | Ảnh nền | Ổ gà | Nhóm |", "|---|---|---|---|---|"]
    for f in rep["folds"]:
        L.append(f"| {f['fold']} | {f['images']} | {f['negatives']} | {f['boxes']} | {f['groups']} |")
    L += ["", f"Kiểm tra: {rep['assertions']}", ""]
    return "\n".join(L)


def build(registry: Path, out: Path, k: int, seed: int, trials: int):
    manifest = read_csv(Path(registry) / "manifest.csv")
    recs = hue_records(manifest)
    folds, rep = assign_folds(recs, k, seed, trials)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "folds.csv", [{"image_id": r["image_id"], "group": r["group"], "fold": folds[r["image_id"]],
                                   "registry_role": r["role"], "is_negative": r["is_negative"],
                                   "n_boxes": r["n_boxes"]} for r in recs])
    write_json(out / "folds_report.json", rep)
    (out / "folds_report.md").write_text(report_markdown(rep), encoding="utf-8")
    return folds, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", default="cv_prep")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--trials", type=int, default=3000)
    a = ap.parse_args()
    _, rep = build(Path(a.registry), Path(a.out), a.k, a.seed, a.trials)
    print(report_markdown(rep))


if __name__ == "__main__":
    main()
