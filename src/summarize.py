"""Aggregate all runs into the paper's tables (mean ± std over seeds) + figures + run status report.

    python -m src.summarize --plan plan/plan.json --results results --out results/summary

Evaluation sets reported:
  val_decision : shared Hue validation set (used for decisions: model / ratio choice)
  test         : independent Hue test set (only if results/runs/<id>/eval_test.json exist,
                 written by notebook 03 after every configuration was frozen)
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from data_tools.common import write_csv, write_json

METRICS = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"), ("map50", "mAP@50")]
TABLES = {"B4": "Bảng 4 – Lựa chọn mô hình (Giai đoạn 0)",
          "B5": "Bảng 5 – So sánh nguồn dữ liệu (Giai đoạn 1)",
          "B6": "Bảng 6 – Tỷ lệ kết hợp, cùng tổng số ảnh (Giai đoạn 2)",
          "B7": "Bảng 7 – Quy mô dữ liệu (Giai đoạn 3)"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical slots 1-4 (fixed order)
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e4e3de"


def flat_metrics(ev: dict) -> dict:
    fc = ev["fixed_conf"]
    return {"precision": fc["precision"], "recall": fc["recall"], "f1": fc["f1"],
            "map50": ev["ultralytics"]["map50"], "map50_95": ev["ultralytics"]["map50_95"],
            "TP": fc["TP"], "FP": fc["FP"], "FN": fc["FN"],
            "neg_imgs_false_alarm": fc["negative_images_with_false_alarm"], "neg_imgs": fc["negative_images"]}


def collect(plan, results: Path):
    rows = {"val_decision": [], "test": []}
    status = []
    by_run = {r["run_id"]: r for r in plan["runs"]}
    for rid in by_run:
        f = results / "runs" / rid / "run.json"
        rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"status": "pending"}
        status.append({"run_id": rid, "status": rec.get("status"), "error": rec.get("error", ""),
                       "best_epoch": rec.get("training", {}).get("best_epoch", ""),
                       "epochs_ran": rec.get("training", {}).get("epochs_ran", ""),
                       "train_minutes": round(rec.get("training", {}).get("train_seconds", 0) / 60, 1)})
        if rec.get("status") != "done":
            continue
        base = {"run_id": rid, "model": rec["model"], "data_id": rec["data_id"], "seed": rec["seed"]}
        rows["val_decision"].append({**base, **flat_metrics(rec["eval_val_decision"])})
        t = results / "runs" / rid / "eval_test.json"
        if t.exists():
            rows["test"].append({**base, **flat_metrics(json.loads(t.read_text(encoding="utf-8")))})
    return rows, status


def aggregate(plan, rows):
    out = []
    for c in plan["configs"]:
        rs = [r for r in rows if r["model"] == c["model"] and r["data_id"] == c["data_id"]]
        agg = {"config": c["id"], "table": c["table"], "stage": c["stage"], "model": c["model"],
               "data_id": c["data_id"], "public_ratio": c["public_ratio"],
               "train_originals": c["total_originals"], "n_seeds": len(rs),
               "seeds": ",".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"]))}
        for m in ["precision", "recall", "f1", "map50", "map50_95"]:
            v = [r[m] for r in rs]
            agg[f"{m}_mean"] = statistics.mean(v) if v else None
            agg[f"{m}_std"] = statistics.stdev(v) if len(v) > 1 else (0.0 if v else None)
            agg[f"{m}_min"] = min(v) if v else None
            agg[f"{m}_max"] = max(v) if v else None
            agg[f"{m}_values"] = [r[m] for r in sorted(rs, key=lambda r: r["seed"])]
        out.append(agg)
    return out


def pm(a, m):
    if a[f"{m}_mean"] is None:
        return "–"
    return f"{100 * a[f'{m}_mean']:.1f} ± {100 * a[f'{m}_std']:.1f}"


def markdown(plan, aggs: dict, status, table2_csv: Path | None):
    L = ["# Kết quả thực nghiệm (tự động tạo – không sửa tay)", "",
         "Giá trị: trung bình ± độ lệch chuẩn (%) qua các seed. P/R/F1 tại confidence cố định "
         f"{plan.get('conf_fixed', 0.5)}, IoU ≥ 0,5; mAP@50 không phụ thuộc ngưỡng confidence.", ""]
    if table2_csv and table2_csv.exists():
        L += ["## Bảng 2 – Số lượng ảnh (ảnh gốc / sau tăng cường)", "",
              "| Cấu hình | Train công khai (gốc) | Train Huế (gốc) | Train gốc | Train sau tăng cường | Valid công khai | Valid Huế |",
              "|---|---|---|---|---|---|---|"]
        for r in csv.DictReader(open(table2_csv, encoding="utf-8")):
            L.append(f"| {r['config']} | {r['train_public_orig']} | {r['train_hue_orig']} | {r['train_orig_total']} | "
                     f"{r['train_after_aug']} | {r['val_public']} | {r['val_hue']} |")
        L.append("")
    for ev_name, ag in aggs.items():
        if not any(a["n_seeds"] for a in ag):
            continue
        title = "Tập validation Huế dùng chung (ra quyết định)" if ev_name == "val_decision" \
            else "Tập kiểm thử Huế độc lập (đánh giá cuối)"
        L += [f"## {title}", ""]
        for t, tname in TABLES.items():
            sub = [a for a in ag if a["table"] == t]
            L += [f"### {tname}", "",
                  "| Cấu hình | Ảnh train gốc | Precision | Recall | F1-score | mAP@50 | mAP@50-95 | seeds |",
                  "|---|---|---|---|---|---|---|---|"]
            for a in sub:
                L.append(f"| {a['config']} | {a['train_originals']} | {pm(a, 'precision')} | {pm(a, 'recall')} | "
                         f"{pm(a, 'f1')} | {pm(a, 'map50')} | {pm(a, 'map50_95')} | {a['n_seeds']} ({a['seeds']}) |")
            L.append("")
    L += ["## Trạng thái các lần chạy", "", "| run | status | best epoch | epochs | phút | lỗi |", "|---|---|---|---|---|---|"]
    for s in status:
        L.append(f"| {s['run_id']} | {s['status']} | {s['best_epoch']} | {s['epochs_ran']} | {s['train_minutes']} | "
                 f"{s['error'][:80]} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_figure(ag, table, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sub = [a for a in ag if a["table"] == table and a["n_seeds"]]
    if not sub:
        return False
    x = np.arange(len(sub))
    w = 0.8 / len(METRICS)
    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(sub) + 2), 3.8), dpi=200)
    for k, (m, label) in enumerate(METRICS):
        means = [100 * a[f"{m}_mean"] for a in sub]
        stds = [100 * a[f"{m}_std"] for a in sub]
        xs = x - 0.4 + w * (k + 0.5)
        ax.bar(xs, means, w * 0.88, color=COLORS[k], label=label, zorder=2)  # gap between adjacent bars
        ax.errorbar(xs, means, yerr=stds, fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
        for xi, a in zip(xs, sub):
            vals = [100 * v for v in a[f"{m}_values"]]
            ax.scatter([xi] * len(vals), vals, s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=4)
    ax.set_xticks(x, [a["config"] for a in sub], color=INK)
    ax.set_ylabel("%", color=INK2)
    ax.set_ylim(0, 100)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    _style(ax)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True


def curves_figure(plan, results: Path, table, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfgs = [c for c in plan["configs"] if c["table"] == table]
    if not cfgs:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    drawn = 0
    for k, c in enumerate(cfgs[:8]):
        color = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8a63d2", "#b23a3a"][k]
        for i, f in enumerate(sorted((results / "runs").glob(f"{c['model']}__{c['data_id']}__s*/results.csv"))):
            rows = [{kk.strip(): v for kk, v in r.items()} for r in csv.DictReader(open(f, encoding="utf-8"))]
            ep = [int(float(r["epoch"])) for r in rows]
            mp = [100 * float(r["metrics/mAP50(B)"]) for r in rows]
            ax.plot(ep, mp, color=color, linewidth=1.2, alpha=0.9, label=c["id"] if i == 0 else None)
            drawn += 1
    if not drawn:
        plt.close(fig)
        return False
    ax.set_xlabel("Epoch", color=INK2)
    ax.set_ylabel("mAP@50 trên tập valid của cấu hình (%)", color=INK2, fontsize=8)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table2", default=None, help="table2_counts.csv from the planning step")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    results = Path(a.results)
    out = Path(a.out or results / "summary")
    (out / "plots").mkdir(parents=True, exist_ok=True)
    rows, status = collect(plan, results)
    aggs = {k: aggregate(plan, v) for k, v in rows.items()}
    for k, v in rows.items():
        if v:
            write_csv(out / f"per_run_{k}.csv", v)
            write_csv(out / f"summary_{k}.csv", [{kk: vv for kk, vv in x.items() if not kk.endswith("_values")}
                                                 for x in aggs[k]])
            for t, tname in TABLES.items():
                bar_figure(aggs[k], t, f"{tname} – {k}", out / "plots" / f"{t}_{k}.png")
    for t, tname in TABLES.items():
        curves_figure(plan, results, t, f"Đường huấn luyện – {tname}", out / "plots" / f"curves_{t}.png")
    write_csv(out / "run_status.csv", status)
    write_json(out / "summary.json", aggs)
    md = markdown(plan, aggs, status, Path(a.table2) if a.table2 else None)
    (out / "paper_tables.md").write_text(md, encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    except Exception:
        pass
    print(md)


if __name__ == "__main__":
    main()
