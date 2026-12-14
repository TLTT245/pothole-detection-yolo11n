"""Summarise the group K-fold cross-validation (khóa luận chương 3).

    python -m src.cv_summarize --plan cv_prep/cv_plan.json --folds cv_prep/folds.csv --results results_cv \
                               [--bootstrap 2000] [--out results_cv/summary]

Outputs (in --out):
  cv_tables.md     Bảng: (A) trung bình ± độ lệch chuẩn qua các fold (test fold + kiểm định trong),
                   (B) so sánh CẶP với cấu hình tham chiếu trong cùng fold, (C) gộp dự đoán ngoài fold (mỗi ảnh Huế
                   được dự đoán đúng một lần bởi mô hình không thấy nó khi huấn luyện) + khoảng tin cậy 95% bootstrap
                   theo NHÓM ảnh, (D) bootstrap ghép cặp của chênh lệch so với cấu hình tham chiếu.
  cv_per_run.csv, cv_pooled.csv, cv_paired.csv
Numbers are %, Vietnamese decimal comma. P/R/F1 at the fixed confidence of configs/train.yaml (eval.conf_fixed).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from data_tools.common import read_csv, read_json, write_csv
from .metrics import ap_from_arrays, match_image, prf_from_arrays

METRICS = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("map50", "mAP@50"),
           ("map50_95", "mAP@50-95")]


def pct(x, sd=None, nd=1):
    s = f"{100 * x:.{nd}f}".replace(".", ",")
    return s if sd is None else f"{s} ± {100 * sd:.{nd}f}".replace(".", ",")


def flat(ev: dict) -> dict:
    fc = ev["fixed_conf"]
    return {"precision": fc["precision"], "recall": fc["recall"], "f1": fc["f1"],
            "map50": ev["ultralytics"]["map50"], "map50_95": ev["ultralytics"]["map50_95"],
            "neg_fa": fc["negative_images_with_false_alarm"], "neg_imgs": fc["negative_images"]}


def load_runs(plan: dict, results: Path):
    rows, missing = [], []
    for job in plan["runs"]:
        f = results / "runs" / job["run_id"] / "run.json"
        rec = read_json(f) if f.exists() else {}
        if rec.get("status") != "done":
            missing.append(job["run_id"])
            continue
        for cfg in job["configs"]:
            r = {"config": cfg, "fold": job["fold"], "seed": job["seed"], "run_id": job["run_id"],
                 "best_epoch": rec.get("training", {}).get("best_epoch"),
                 "epochs_ran": rec.get("training", {}).get("epochs_ran")}
            for es in ("test_fold", "inner_val"):
                for k, v in flat(rec["evals"][es]).items():
                    r[f"{es}_{k}"] = v
            rows.append(r)
    return rows, missing


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


# ------------------------------------------------------------------ pooled out-of-fold + bootstrap by group
def per_image_matches(preds_file: Path, iou: float):
    out = []
    for im in read_json(preds_file)["images"]:
        gt = np.asarray(im["gt"], float).reshape(-1, 4)
        p = np.asarray(im["pred"], float).reshape(-1, 5)
        tp, sc = match_image(p[:, :4], p[:, 4], gt, iou)
        out.append({"image_id": im["image_id"], "tp": tp, "scores": sc, "n_gt": len(gt)})
    return out


def group_arrays(images: list[dict], group_of: dict, conf: float) -> dict:
    """group -> (scores, tp, n_gt, n_neg_images, n_neg_images_with_false_alarm)"""
    acc = defaultdict(lambda: [[], [], 0, 0, 0])
    for im in images:
        g = acc[group_of[im["image_id"]]]
        g[0].append(im["scores"]); g[1].append(im["tp"]); g[2] += im["n_gt"]
        if im["n_gt"] == 0:
            g[3] += 1
            g[4] += int((im["scores"] >= conf).any())
    return {k: (np.concatenate(v[0]) if v[0] else np.zeros(0), np.concatenate(v[1]) if v[1] else np.zeros(0, bool),
                v[2], v[3], v[4]) for k, v in acc.items()}


def metrics_from_groups(garr: dict, groups: list, conf: float) -> dict:
    sc = np.concatenate([garr[g][0] for g in groups])
    tp = np.concatenate([garr[g][1] for g in groups])
    n_gt = sum(garr[g][2] for g in groups)
    P, R, F1 = prf_from_arrays(sc, tp, n_gt, conf)
    return {"ap50": ap_from_arrays(sc, tp, n_gt), "precision": P, "recall": R, "f1": F1,
            "neg_imgs": sum(garr[g][3] for g in groups), "neg_fa": sum(garr[g][4] for g in groups)}


def pooled_and_bootstrap(plan, results, group_of, conf, iou, B, seed=2026):
    """Per config: pooled out-of-fold metrics (mean over training seeds) and bootstrap samples (by group)."""
    by_cfg_seed = defaultdict(list)          # (config, seed) -> per-image matches over all folds
    complete = defaultdict(set)
    for job in plan["runs"]:
        pf = results / "runs" / job["run_id"] / "preds_test_fold.json"
        if not pf.exists():
            continue
        ims = per_image_matches(pf, iou)
        for cfg in job["configs"]:
            by_cfg_seed[(cfg, job["seed"])] += ims
            complete[(cfg, job["seed"])].add(job["fold"])
    k = plan["k_folds"]
    keys = [kk for kk in by_cfg_seed if len(complete[kk]) == k]   # only configs with every fold done
    garr = {kk: group_arrays(by_cfg_seed[kk], group_of, conf) for kk in keys}
    groups = sorted({g for kk in keys for g in garr[kk]})
    cfgs = sorted({c for c, _ in keys})
    seeds_of = {c: sorted(s for cc, s in keys if cc == c) for c in cfgs}
    point = {c: {m: float(np.mean([metrics_from_groups(garr[(c, s)], groups, conf)[m] for s in seeds_of[c]]))
                 for m in ("ap50", "precision", "recall", "f1", "neg_imgs", "neg_fa")} for c in cfgs}
    rng = np.random.default_rng(seed)
    boot = {c: defaultdict(list) for c in cfgs}
    for _ in range(B):
        sample = list(rng.choice(groups, size=len(groups), replace=True))
        for c in cfgs:
            ms = [metrics_from_groups(garr[(c, s)], sample, conf) for s in seeds_of[c]]
            for m in ("ap50", "f1", "recall", "precision"):
                boot[c][m].append(float(np.mean([x[m] for x in ms])))
    n_images = len({im["image_id"] for kk in keys for im in by_cfg_seed[kk]})
    return cfgs, point, {c: {m: np.asarray(v) for m, v in boot[c].items()} for c in cfgs}, len(groups), n_images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--folds", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    results = Path(a.results)
    out = Path(a.out) if a.out else results / "summary"
    out.mkdir(parents=True, exist_ok=True)
    order = [c["id"] for c in plan["configs"]]
    ref = plan.get("reference_config") or order[0]

    rows, missing = load_runs(plan, results)
    write_csv(out / "cv_per_run.csv", rows)
    L = ["# Kiểm định chéo theo nhóm (tự động tạo – không sửa tay)", "",
         f"{plan['k_folds']} fold theo nhóm ảnh Huế; mỗi fold: test = fold f, kiểm định trong = fold (f+{plan['inner_val_offset']}) "
         f"mod {plan['k_folds']} (dùng chung cho mọi cấu hình), train Huế = các fold còn lại. N = {plan['sizes']['N']} ảnh gốc. "
         f"Seed huấn luyện: {plan['seeds']}. P/R/F1 tại confidence {a.conf}, IoU ≥ {a.iou}. Đơn vị: %.", ""]
    if missing:
        L += [f"**Chưa xong {len(missing)} lần chạy** – bảng chỉ dùng các lần đã xong: {', '.join(missing)}", ""]
    L += ["## Số ảnh mỗi fold", "", "| Fold | Train Huế (pool) | Kiểm định trong | Test |", "|---|---|---|---|"]
    for f, s in plan["fold_sets"].items():
        L.append(f"| {f} | {s['train']} | {s['inner_val']} | {s['test']} |")

    for es, title in (("test_fold", "A1 – Test fold (trung bình ± độ lệch chuẩn qua các fold)"),
                      ("inner_val", "A2 – Kiểm định trong (dùng để dừng sớm / chọn best.pt)")):
        L += ["", f"## Bảng {title}", "", "| Cấu hình | n | " + " | ".join(t for _, t in METRICS) + " | Ảnh nền báo nhầm |",
              "|---|---|" + "---|" * (len(METRICS) + 1)]
        for c in order:
            rs = [r for r in rows if r["config"] == c]
            if not rs:
                continue
            cells = [pct(*mean_sd([r[f"{es}_{m}"] for r in rs])) for m, _ in METRICS]
            fa = mean_sd([r[f"{es}_neg_fa"] for r in rs])[0]
            ni = rs[0][f"{es}_neg_imgs"]
            L.append(f"| {c} | {len(rs)} | " + " | ".join(cells) + f" | {fa:.1f} (trên ~{ni}/fold) |".replace(".", ","))

    # B – paired per fold vs reference
    paired = []
    L += ["", f"## Bảng B – So sánh cặp với {ref} trong cùng fold (test fold)", "",
          "Chênh lệch = cấu hình − tham chiếu, tính trong từng fold rồi lấy trung bình; 'thắng' = số fold có chênh lệch > 0.", "",
          "| Cấu hình | Δ mAP@50 | thắng | Δ F1 | thắng | Δ Recall | thắng |", "|---|---|---|---|---|---|---|"]
    refm = {(r["fold"], r["seed"]): r for r in rows if r["config"] == ref}
    for c in order:
        if c == ref:
            continue
        pr = [(r, refm[(r["fold"], r["seed"])]) for r in rows if r["config"] == c and (r["fold"], r["seed"]) in refm]
        if not pr:
            continue
        rec = {"config": c, "reference": ref, "pairs": len(pr)}
        cells = []
        for m in ("map50", "f1", "recall"):
            d = [x[f"test_fold_{m}"] - y[f"test_fold_{m}"] for x, y in pr]
            mu, sd = mean_sd(d)
            wins = sum(1 for v in d if v > 0)
            rec.update({f"d_{m}_mean": mu, f"d_{m}_sd": sd, f"{m}_wins": wins})
            cells += [pct(mu, sd), f"{wins}/{len(d)}"]
        paired.append(rec)
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    write_csv(out / "cv_paired.csv", paired)

    # C, D – pooled out-of-fold + bootstrap by group
    group_of = {r["image_id"]: r["group"] for r in read_csv(a.folds)}
    cfgs, point, boot, n_groups, n_img = pooled_and_bootstrap(plan, results, group_of, a.conf, a.iou, a.bootstrap)
    pooled = []
    if cfgs:
        L += ["", "## Bảng C – Gộp dự đoán ngoài fold, khoảng tin cậy 95% (bootstrap theo nhóm)", "",
              f"Mỗi ảnh Huế ({n_img} ảnh, {n_groups} nhóm) được dự đoán đúng một lần bởi mô hình của fold không chứa nó. "
              f"Bootstrap {a.bootstrap} lần, lấy mẫu lại theo NHÓM ảnh (không theo từng ảnh) vì ảnh cùng nhóm tương quan. "
              "AP50 tự tính (101 điểm, như Ultralytics) trên dự đoán có độ tin cậy ≥ 0,01.", "",
              "| Cấu hình | AP50 [KTC 95%] | F1 [KTC 95%] | Recall [KTC 95%] | Precision | Ảnh nền báo nhầm |",
              "|---|---|---|---|---|---|"]
        for c in [x for x in order if x in cfgs]:
            p, b = point[c], boot[c]
            ci = {m: np.percentile(b[m], [2.5, 97.5]) for m in b}
            L.append(f"| {c} | {pct(p['ap50'])} [{pct(ci['ap50'][0])}–{pct(ci['ap50'][1])}] | "
                     f"{pct(p['f1'])} [{pct(ci['f1'][0])}–{pct(ci['f1'][1])}] | "
                     f"{pct(p['recall'])} [{pct(ci['recall'][0])}–{pct(ci['recall'][1])}] | {pct(p['precision'])} | "
                     f"{p['neg_fa']:.1f}/{p['neg_imgs']:.0f} |".replace(".", ","))
            pooled.append({"config": c, **p, **{f"{m}_ci_lo": ci[m][0] for m in ci}, **{f"{m}_ci_hi": ci[m][1] for m in ci}})
        if ref in cfgs:
            L += ["", f"## Bảng D – Bootstrap ghép cặp: chênh lệch so với {ref}", "",
                  "Cùng một mẫu nhóm ảnh cho cả hai cấu hình. P(Δ>0) = tỷ lệ mẫu bootstrap mà cấu hình tốt hơn tham chiếu; "
                  "KTC 95% không chứa 0 → khác biệt đáng tin cậy trên dữ liệu Huế hiện có.", "",
                  "| Cấu hình | Δ AP50 [KTC 95%] | P(Δ>0) | Δ F1 [KTC 95%] | P(Δ>0) |", "|---|---|---|---|---|"]
            for c in [x for x in order if x in cfgs and x != ref]:
                cells = []
                for m in ("ap50", "f1"):
                    d = boot[c][m] - boot[ref][m]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    cells += [f"{pct(point[c][m] - point[ref][m])} [{pct(lo)}–{pct(hi)}]", f"{(d > 0).mean():.2f}".replace(".", ",")]
                L.append(f"| {c} | " + " | ".join(cells) + " |")
    write_csv(out / "cv_pooled.csv", pooled)
    (out / "cv_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
