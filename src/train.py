"""Train ONE run (model x data mix x seed), then evaluate it on validation sets.

    python -m src.train --plan plan/plan.json --run-id yolo11n__P0140_H0140__s42 \
        --exp-data exp_data --results results --weights-dir weights --train-cfg configs/train.yaml

Guarantees
 - never overwrites: a finished run (run.json status=done) is skipped; a half-finished directory is
   moved to results/failed_attempts/<run_id>__<timestamp> before retrying;
 - stores: run.json (seed, data counts, hyper-parameters, versions, timing, best epoch, metrics),
   best.pt, results.csv, args.yaml, training curves and confusion matrix;
 - evaluates on (a) the run's own validation split and (b) the shared Hue decision-validation set.
   The TEST set is never touched here.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import yaml

from data_tools.common import write_json
from .evaluate import evaluate
from .seed_utils import environment, seed_everything

KEEP_FILES = ["results.csv", "args.yaml", "results.png", "confusion_matrix.png",
              "confusion_matrix_normalized.png", "BoxPR_curve.png", "BoxF1_curve.png", "labels.jpg"]


def best_epoch_from_csv(path: Path) -> dict:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    key = "metrics/mAP50-95(B)"  # Ultralytics 8.4 fitness = mAP50-95 -> best.pt is chosen on it
    best = max(rows, key=lambda r: float(r[key]))
    return {"best_epoch": int(float(best["epoch"])), "epochs_ran": len(rows),
            "best_val_map50": float(best["metrics/mAP50(B)"]), "best_val_map50_95": float(best[key])}


def run(plan_path, run_id, exp_data, results, weights_dir, train_cfg_path, device=0):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    job = next((r for r in plan["runs"] if r["run_id"] == run_id), None)
    if job is None:
        raise SystemExit(f"run {run_id} not in plan")
    cfg = yaml.safe_load(open(train_cfg_path, encoding="utf-8"))
    results = Path(results).resolve()  # absolute: Ultralytics nests relative 'project' paths under runs/
    out = results / "runs" / run_id
    if (out / "run.json").exists() and json.loads((out / "run.json").read_text())["status"] == "done":
        print(f"[skip] {run_id} already done")
        return 0
    if out.exists():
        dst = results / "failed_attempts" / f"{run_id}__{dt.datetime.now():%Y%m%d_%H%M%S}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(dst))
    out.mkdir(parents=True)

    data_yaml = Path(exp_data) / job["data_id"] / "data.yaml"
    counts = json.loads((Path(exp_data) / job["data_id"] / "counts.json").read_text(encoding="utf-8"))
    decision_yaml = Path(exp_data) / "hue_val_decision" / "data.yaml"
    weights = Path(weights_dir) / cfg["models"][job["model"]]
    seed = int(job["seed"])
    record = {
        "run_id": run_id, "status": "running", "model": job["model"], "data_id": job["data_id"],
        "seed": seed, "data_seed": plan["data_seed"], "started": dt.datetime.now().isoformat(timespec="seconds"),
        "data_counts": {k: v for k, v in counts.items() if not k.endswith("_ids")},
        "hyperparameters": cfg["train"], "eval_cfg": cfg["eval"], "environment": environment(),
        "init_weights": str(weights),
    }
    write_json(out / "run.json", record)
    seed_everything(seed)
    tmp_project = results / "_tmp_ultralytics"
    try:
        from ultralytics import YOLO
        t0 = time.time()
        model = YOLO(str(weights))
        model.train(data=str(data_yaml), project=str(tmp_project), name=run_id, exist_ok=True,
                    seed=seed, device=device, verbose=False, **cfg["train"])
        train_sec = time.time() - t0
        save_dir = Path(model.trainer.save_dir)
        (out / "weights").mkdir()
        shutil.copy2(save_dir / "weights" / "best.pt", out / "weights" / "best.pt")
        for f in KEEP_FILES:
            if (save_dir / f).exists():
                shutil.copy2(save_dir / f, out / f)
        record["training"] = {**best_epoch_from_csv(save_dir / "results.csv"), "train_seconds": round(train_sec, 1)}
        record["training"]["sec_per_image_epoch"] = round(
            train_sec / max(1, record["training"]["epochs_ran"] * counts["train_images_total"]), 5)
        best = out / "weights" / "best.pt"
        ev = cfg["eval"]
        common = dict(imgsz=cfg["train"]["imgsz"], device=device, conf_fixed=ev["conf_fixed"],
                      iou_match=ev["iou_match"], nms_iou=ev["nms_iou"], batch=ev["batch"])
        if job.get("eval_sets"):
            # Cross-validation run (plan from data_tools.make_cv_data): evaluate on the fold's inner validation
            # set and on its held-out test fold; per-image predictions are kept for pooled / bootstrap analysis.
            record["fold"], record["configs"] = job.get("fold"), job.get("configs")
            record["evals"] = {}
            for name, es in job["eval_sets"].items():
                record["evals"][name] = evaluate(best, Path(exp_data) / es["data"], es["split"],
                                                 plots_dir=out / f"{name}_plots", preds_out=out / f"preds_{name}.json",
                                                 **common)
            main_eval = record["evals"].get("test_fold") or next(iter(record["evals"].values()))
        else:
            record["eval_val_own"] = evaluate(best, data_yaml, "val", **common)
            record["eval_val_decision"] = evaluate(best, decision_yaml, "val", plots_dir=out / "val_decision_plots",
                                                   **common)
            main_eval = record["eval_val_decision"]
        record["status"] = "done"
        record["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        write_json(out / "run.json", record)
        shutil.rmtree(save_dir, ignore_errors=True)
        print(f"[done] {run_id}  mAP50={main_eval['ultralytics']['map50']:.4f}")
        return 0
    except Exception as e:
        record["status"] = "failed"
        record["error"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc()
        write_json(out / "run.json", record)
        print(record["traceback"], file=sys.stderr)
        return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--exp-data", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--train-cfg", default="configs/train.yaml")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    sys.exit(run(a.plan, a.run_id, a.exp_data, a.results, a.weights_dir, a.train_cfg, a.device))


if __name__ == "__main__":
    main()
