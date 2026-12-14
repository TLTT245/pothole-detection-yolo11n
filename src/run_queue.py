"""Job queue for the multi-seed experiments: resumable, multi-GPU, deadline-aware.

    # copy finished runs from earlier Kaggle sessions (outputs attached as inputs)
    python -m src.run_queue import --results results --previous /kaggle/input/prev1/results ...
    # one worker per GPU (each claims jobs atomically, runs them one by one in a subprocess)
    python -m src.run_queue worker --gpu 0 --deadline <unix time> --plan ... --exp-data ... --results ...
    # progress table
    python -m src.run_queue status --plan plan/plan.json --results results

Order = plan order (seed-major, stage priority 1,2,3,0) -> if the session ends early every finished
table has the same seeds. A job is not started if its estimated duration would pass the deadline
(Kaggle kills a session at 12 h and an interrupted commit loses its output).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_SEC_PER_IMG_EPOCH = 0.02   # conservative T4 estimate before any run has finished


def run_state(results: Path, run_id: str) -> str:
    f = results / "runs" / run_id / "run.json"
    if not f.exists():
        return "pending"
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("status", "unknown")
    except Exception:
        return "unknown"


def measured_rate(results: Path) -> float:
    rates = []
    for f in (results / "runs").glob("*/run.json"):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
            if r.get("status") == "done":
                rates.append(r["training"]["sec_per_image_epoch"])
        except Exception:
            pass
    return max(rates) if rates else DEFAULT_SEC_PER_IMG_EPOCH


def import_previous(results: Path, previous: list[str]) -> int:
    n = 0
    for prev in previous:
        for f in Path(prev).glob("runs/*/run.json"):
            try:
                st = json.loads(f.read_text(encoding="utf-8")).get("status")
            except Exception:
                continue
            dst = results / "runs" / f.parent.name
            if st == "done" and run_state(results, f.parent.name) != "done":
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(f.parent, dst)
                n += 1
    return n


def claim(results: Path, run_id: str) -> bool:
    d = results / "claims"
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / f"{run_id}.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def worker(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    results = Path(a.results)
    (results / "logs").mkdir(parents=True, exist_ok=True)
    epochs = a.epochs
    for job in plan["runs"]:
        rid = job["run_id"]
        if run_state(results, rid) == "done" or not claim(results, rid):
            continue
        est = job["train_images"] * epochs * measured_rate(results) * 1.15 + 240  # + eval/overhead
        left = a.deadline - time.time()
        if est > left:
            print(f"[gpu{a.gpu}] defer {rid}: needs ~{est / 60:.0f} min, {left / 60:.0f} min left", flush=True)
            (results / "claims" / f"{rid}.lock").unlink(missing_ok=True)
            continue
        print(f"[gpu{a.gpu}] start {rid} (est {est / 60:.0f} min)", flush=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(a.gpu)}
        cmd = [sys.executable, "-m", "src.train", "--plan", a.plan, "--run-id", rid, "--exp-data", a.exp_data,
               "--results", a.results, "--weights-dir", a.weights_dir, "--train-cfg", a.train_cfg, "--device", "0"]
        t0 = time.time()
        with open(results / "logs" / f"{rid}.log", "a", encoding="utf-8") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=a.code_dir)
        print(f"[gpu{a.gpu}] {'done' if rc == 0 else 'FAILED'} {rid} in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"[gpu{a.gpu}] no more jobs", flush=True)


def status(a):
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    results = Path(a.results)
    counts = {}
    for job in plan["runs"]:
        st = run_state(results, job["run_id"])
        counts[st] = counts.get(st, 0) + 1
        if a.verbose:
            print(f"{st:8s} {job['run_id']}")
    print(" | ".join(f"{k}: {v}" for k, v in sorted(counts.items())), f"| total: {len(plan['runs'])}")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("import")
    i.add_argument("--results", required=True)
    i.add_argument("--previous", nargs="*", default=[])
    w = sub.add_parser("worker")
    w.add_argument("--gpu", type=int, required=True)
    w.add_argument("--deadline", type=float, required=True, help="unix time after which no job may still run")
    w.add_argument("--plan", required=True)
    w.add_argument("--exp-data", required=True)
    w.add_argument("--results", required=True)
    w.add_argument("--weights-dir", required=True)
    w.add_argument("--train-cfg", default="configs/train.yaml")
    w.add_argument("--epochs", type=int, default=100, help="max epochs (for the time estimate)")
    w.add_argument("--code-dir", default=".")
    s = sub.add_parser("status")
    s.add_argument("--plan", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if a.cmd == "import":
        print(f"imported {import_previous(Path(a.results), a.previous)} finished runs")
    elif a.cmd == "worker":
        worker(a)
    else:
        status(a)


if __name__ == "__main__":
    main()
