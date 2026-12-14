"""Check the independent Hue TEST set against everything used for training/validation, then prepare it.

    python -m data_tools.leakage_check --registry registry --test-root /data/hue_test --out exp_data/hue_test

 - audits the test export (corrupt files, bad labels, negatives, duplicates inside the test set);
 - compares every test image with every registry image (Hue + Public, train + val pools) by SHA-1 and
   dHash; a test image that matches is EXCLUDED from the test set (training is already done, so the
   test set is the side that must give way) and listed in the report;
 - writes the cleaned, resized test set + data.yaml (split name: 'test').
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .audit_dataset import audit_source, summary_markdown
from .common import dhash_bits, near_duplicate_pairs, read_csv, write_json
from .make_experiment_data import write_split


def check_and_prepare(registry, test_root, out, near_dup=6, max_side=640):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = [r for r in read_csv(Path(registry) / "manifest.csv") if r["dhash"]]
    recs, summ = audit_source(test_root, "test", near_dup)
    ok = [r for r in recs if r["status"] == "ok"]
    reg_sha = {r["sha1"]: r["image_id"] for r in manifest}
    leaks = []
    for r in ok:
        if r["sha1"] in reg_sha:
            leaks.append((r["image_id"], reg_sha[r["sha1"]], 0, "identical file"))
    pairs = near_duplicate_pairs(dhash_bits([r["dhash"] for r in ok]), dhash_bits([r["dhash"] for r in manifest]),
                                 max_hamming=near_dup)
    for i, j, d in pairs:
        leaks.append((ok[i]["image_id"], manifest[j]["image_id"], d, "near duplicate"))
    leaked = {x[0] for x in leaks}
    clean = [r for r in ok if r["image_id"] not in leaked]
    if (out / "test").exists():
        import shutil
        shutil.rmtree(out / "test")
    write_split(clean, {"test": test_root}, out / "test", max_side)
    (out / "data.yaml").write_text(yaml.safe_dump({"path": out.resolve().as_posix(), "train": "test/images",
                                                   "val": "test/images", "test": "test/images",
                                                   "names": {0: "pothole"}}, sort_keys=False), encoding="utf-8")
    report = {
        "test_files": len(recs), "test_usable": len(ok), "excluded_bad_files": len(recs) - len(ok),
        "excluded_leakage": len(leaked), "final_test_images": len(clean),
        "final_negatives": sum(int(r["is_negative"]) for r in clean),
        "final_boxes": sum(int(r["n_boxes"]) for r in clean),
        "near_dup_hamming": near_dup, "leaks": leaks, "audit": summ,
    }
    write_json(out / "test_leakage_report.json", report)
    md = [summary_markdown(summ), "", "# Leakage check vs training/validation registry", "",
          f"- final test set: **{len(clean)} images**, {report['final_negatives']} negatives, "
          f"{report['final_boxes']} boxes",
          f"- excluded (same/near-duplicate of a registry image, dHash <= {near_dup}): {len(leaked)}", ""]
    md += [f"- `{a}` ~ `{b}` (d={d}, {why})" for a, b, d, why in leaks]
    (out / "test_leakage_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--test-root", required=True)
    ap.add_argument("--out", default="exp_data/hue_test")
    ap.add_argument("--near-dup-hamming", type=int, default=6)
    a = ap.parse_args()
    rep = check_and_prepare(a.registry, a.test_root, a.out, a.near_dup_hamming)
    print({k: v for k, v in rep.items() if k not in ("leaks", "audit")})


if __name__ == "__main__":
    main()
