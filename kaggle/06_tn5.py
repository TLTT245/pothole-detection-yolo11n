# %% [markdown]
# # 06 – Thí nghiệm 5 (TN5): mặt đường ướt / vũng nước (GPU T4 × 2)
#
# **Câu hỏi**: thêm ảnh ổ gà trên đường ướt / ổ gà đọng nước (TN5-1) và ảnh vũng nước, mặt đường ướt KHÔNG có ổ gà
# (TN5-2) vào mô hình đang dùng (TN4-1) có giúp bắt ổ gà khi trời mưa và bớt nhận nhầm vũng nước không,
# và Recall mất bao nhiêu (bài học TN4: ảnh nền > ~36% làm giảm Recall)?
#
# | Cấu hình | Train | Ghi chú |
# |---|---|---|
# | TN5-0 = TN4-1 | TN2 + ảnh ổ gà thực địa TN4 | **dùng lại 3 mô hình TN4-1** (output notebook 04), chỉ đánh giá lại |
# | TN5-1 | TN4-1 + ảnh CÓ ổ gà của TN5 (gốc + 3 bản) | 3 seed |
# | TN5-2 | TN5-1 + ảnh NỀN ướt của TN5 (gốc + 2 bản), **tỷ lệ ảnh nền ≤ 35%** | 3 seed |
#
# Mọi cấu hình dùng cùng tham số huấn luyện như bài báo và cùng tập kiểm định. **Chọn cấu hình trên tập kiểm định**
# (Huế cũ 113 + kiểm định thực địa TN4 + kiểm định TN5 nếu có), ghi `selection.json` **trước** khi chạy tập test.
#
# **Cài đặt**: GPU T4 x2, Internet On. **Input cần gắn**:
# 1. `pothole-code` (bản mới nhất)
# 2. Output notebook **01** (`exp_data.tar`)
# 3. Dataset **tn4-newdata** và dataset **tn5-newdata** (`dist/tn5_newdata.zip` từ `python -m tools.build_tn5_data`)
# 4. Output notebook **04** (`results_tn4.tar` – 3 mô hình TN4-1)
# 5. *(Phiên sau, nếu hết giờ)* output version 06 trước (`results_tn5.tar`)

# %%
HOURS_BUDGET = 8.0
ULTRALYTICS = "8.4.178"
SEEDS = [42, 123, 2026]
MAX_BG_RATIO = 0.35
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)

# %%
import glob, json, os, shutil, tarfile, time
from pathlib import Path
T_START = time.time(); DEADLINE = T_START + HOURS_BUDGET * 3600


def find(pattern, what, need=True):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits or not need, f"Không thấy {what} ({pattern})"
    return [Path(h) for h in hits]


CODE_SRC = find("/kaggle/input/**/tools/build_tn5_data.py", "mã nguồn pothole-code (bản có build_tn5_data.py)")[0].parent.parent
EXP_TAR = find("/kaggle/input/**/exp_data.tar", "output notebook 01 (exp_data.tar)")[0]
TN4_TARS = [p for p in find("/kaggle/input/**/results_tn4.tar", "output notebook 04 (results_tn4.tar)") if p.is_file()]
NEW4 = find("/kaggle/input/**/tn4_newdata/counts.json", "dataset tn4-newdata")[0].parent
NEW5 = [p.parent for p in find("/kaggle/input/**/counts.json", "dataset tn5-newdata")       # CLI có thể bỏ thư mục gốc tn5_newdata/
        if any((p.parent / "train_pos" / "images").glob("tn5_*"))]
assert NEW5, "Không thấy dataset tn5-newdata (thư mục có train_pos/images/tn5_*.jpg)"
NEW5 = NEW5[0]
PREV = find("/kaggle/input/**/results_tn5.tar", "kết quả TN5 phiên trước", need=False)
WORK = Path("/kaggle/working")
CODE, EXP5, RES5, WEIGHTS = WORK / "code", WORK / "exp_tn5", WORK / "results_tn5", WORK / "weights"
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
os.chdir(CODE); sys.path.insert(0, str(CODE))
shutil.copy(EXP_TAR.parent / "plan" / "train.yaml", CODE / "configs" / "train.yaml")   # đúng tham số của bài báo
import torch
N_GPU = torch.cuda.device_count(); assert N_GPU >= 1, "Chưa bật GPU"
print(json.loads((NEW5 / "counts.json").read_text(encoding="utf-8"))["splits"])
HAS_VAL5 = any((NEW5 / "val" / "images").glob("*")) if (NEW5 / "val").exists() else False
HAS_TEST5 = any((NEW5 / "test" / "images").glob("*")) if (NEW5 / "test").exists() else False
print("TN5 có kiểm định:", HAS_VAL5, "| có test ướt:", HAS_TEST5)

# %% [markdown]
# ## Bước 1 – Ghép dữ liệu: TN4-1 (= TN2 + ảnh ổ gà thực địa TN4, giữ nguyên) + TN5

# %%
import yaml, hashlib
TN2 = "P0000_H0250"
OLD = WORK / "old"
if not (OLD / "exp_data" / TN2).exists():
    with tarfile.open(EXP_TAR) as tf:
        tf.extractall(OLD, members=[m for m in tf.getmembers()
                                    if m.name.startswith((f"exp_data/{TN2}/", "exp_data/hue_val_decision/", "exp_data/hue_test/"))])
O = OLD / "exp_data"


def copy_split(src, dst, keep=None):
    n = 0
    for sub in ("images", "labels"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
        if not (src / sub).exists():          # TN5 có thể không có train_neg / val / test
            continue
        for f in (src / sub).iterdir():
            if keep is not None and not keep(f.stem):
                continue
            assert not (dst / sub / f.name).exists(), f"trùng tên {f.name}"
            shutil.copy2(f, dst / sub / f.name); n += sub == "images"
    return n


def write_yaml(d, train="train/images", val="val/images", test=None):
    y = {"path": d.as_posix(), "train": train, "val": val, "names": {0: "pothole"}, "nc": 1}
    if test:
        y["test"] = test
    (d / "data.yaml").write_text(yaml.safe_dump(y, sort_keys=False), encoding="utf-8")


def n_bg(d):
    return sum(1 for f in (d / "labels").glob("*.txt") if not f.read_text().strip())


def capped_negatives(n_total, n_bg_now):
    """Chọn ẢNH GỐC nền TN5 (kèm mọi bản tăng cường của nó) sao cho tỷ lệ ảnh nền ≤ MAX_BG_RATIO; thứ tự cố định (hash)."""
    from collections import Counter
    per = Counter(f.stem.split("__")[0] for f in (NEW5 / "train_neg" / "images").glob("*"))
    stems = sorted(per, key=lambda s: hashlib.sha1(f"2026|{s}".encode()).hexdigest())
    chosen = set()
    for s in stems:
        if (n_bg_now + per[s]) / (n_total + per[s]) > MAX_BG_RATIO:
            break
        chosen.add(s); n_bg_now += per[s]; n_total += per[s]
    return chosen


if not (EXP5 / "TN5_2" / "data.yaml").exists():
    shutil.rmtree(EXP5, ignore_errors=True)
    for cfg_id in ("TN5_1", "TN5_2"):
        d = EXP5 / cfg_id
        n_old = copy_split(O / TN2 / "train", d / "train") + copy_split(NEW4 / "train_pos", d / "train")   # = TN4-1
        n_new = copy_split(NEW5 / "train_pos", d / "train")
        info = {}
        if cfg_id == "TN5_2":
            cur_total = n_old + n_new; cur_bg = n_bg(d / "train")
            keep = capped_negatives(cur_total, cur_bg)
            n_new += copy_split(NEW5 / "train_neg", d / "train", lambda st: st.split("__")[0] in keep)
            info = {"tn5_negative_originals_used": len(keep),
                    "tn5_negative_originals_available": len({f.stem.split('__')[0] for f in (NEW5 / 'train_neg' / 'images').glob('*')})}
        copy_split(O / TN2 / "val", d / "val"); copy_split(NEW4 / "val", d / "val")
        if HAS_VAL5:
            copy_split(NEW5 / "val", d / "val")
        write_yaml(d)
        counts = {"train_images_total": n_old + n_new, "train_images_tn4_1": n_old, "train_images_tn5": n_new,
                  "train_background_images": n_bg(d / "train"), "val_images": len(list((d / "val" / "images").glob("*"))), **info}
        counts["background_ratio"] = round(counts["train_background_images"] / counts["train_images_total"], 3)
        (d / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        print(cfg_id, counts)
    d = EXP5 / "hue_val_decision"; copy_split(O / "hue_val_decision" / "val", d / "val"); copy_split(NEW4 / "val", d / "val")
    if HAS_VAL5:
        copy_split(NEW5 / "val", d / "val")
    write_yaml(d, "val/images", "val/images")
    d = EXP5 / "test_old"; copy_split(O / "hue_test" / "test", d / "test"); write_yaml(d, "test/images", "test/images", "test/images")
    d = EXP5 / "test_tn4"; copy_split(NEW4 / "test", d / "test"); write_yaml(d, "test/images", "test/images", "test/images")
    if HAS_TEST5:
        d = EXP5 / "test_wet"; copy_split(NEW5 / "test", d / "test"); write_yaml(d, "test/images", "test/images", "test/images")
    st = {s: {f.stem.split("__")[0] for f in (NEW5 / s / "images").glob("*")} for s in ("train_pos", "train_neg", "val", "test")
          if (NEW5 / s / "images").exists()}
    ks = list(st)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not st[ks[i]] & st[ks[j]], f"rò rỉ {ks[i]}/{ks[j]}"
    print("OK – không rò rỉ giữa train/val/test của TN5")

# %%
plan = {"data_seed": 2026, "experiment": "TN5", "runs": []}
for cfg_id in ("TN5_1", "TN5_2"):
    c = json.loads((EXP5 / cfg_id / "counts.json").read_text())
    for s in SEEDS:
        plan["runs"].append({"run_id": f"yolo11n__{cfg_id}__s{s}", "model": "yolo11n", "data_id": cfg_id, "seed": s,
                             "train_images": c["train_images_total"]})
PLAN = WORK / "plan_tn5.json"; PLAN.write_text(json.dumps(plan, indent=2))
prev = []
for i, t in enumerate(p for p in PREV if p.is_file()):
    d = WORK / "_prev" / str(i); d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(d)
    prev.append(str(d / "results_tn5"))
prev += [str(Path(d).parent) for d in glob.glob("/kaggle/input/**/results_tn5/runs", recursive=True) if Path(d).is_dir()]   # Kaggle đã tự giải nén tar
subprocess.run([sys.executable, "-m", "src.run_queue", "import", "--results", str(RES5), "--previous", *prev], check=True)
subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RES5)], check=True)

# %% [markdown]
# ## Bước 2 – Trọng số khởi tạo + chạy thử 1 epoch (mong đợi: `SMOKE OK`)

# %%
from ultralytics import YOLO
cfg = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
WEIGHTS.mkdir(exist_ok=True); os.chdir(WEIGHTS); YOLO(cfg["models"]["yolo11n"]); os.chdir(CODE)
smoke = yaml.safe_load(open(CODE / "configs" / "train.yaml")); smoke["train"].update(epochs=1, plots=False)
yaml.safe_dump(smoke, open(WORK / "train_smoke.yaml", "w"))
rid = plan["runs"][-1]["run_id"]
r = subprocess.run([sys.executable, "-m", "src.train", "--plan", str(PLAN), "--run-id", rid, "--exp-data", str(EXP5),
                    "--results", str(WORK / "smoke"), "--weights-dir", str(WEIGHTS),
                    "--train-cfg", str(WORK / "train_smoke.yaml"), "--device", "0"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert json.loads((WORK / "smoke" / "runs" / rid / "run.json").read_text())["status"] == "done"
shutil.rmtree(WORK / "smoke"); print("SMOKE OK")

# %% [markdown]
# ## Bước 3 – Huấn luyện TN5-1, TN5-2 (3 seed) trên mọi GPU

# %%
procs = []
for g in range(N_GPU):
    cmd = [sys.executable, "-m", "src.run_queue", "worker", "--gpu", str(g), "--deadline", str(DEADLINE),
           "--plan", str(PLAN), "--exp-data", str(EXP5), "--results", str(RES5), "--weights-dir", str(WEIGHTS),
           "--train-cfg", str(CODE / "configs" / "train.yaml"), "--epochs", str(cfg["train"]["epochs"]), "--code-dir", str(CODE)]
    procs.append(subprocess.Popen(cmd, stdout=open(WORK / f"worker{g}.log", "w"), stderr=subprocess.STDOUT)); time.sleep(20)
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(f"--- {(time.time() - T_START) / 3600:.2f} h", flush=True)
    subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RES5)])
for g in range(N_GPU):
    print((WORK / f"worker{g}.log").read_text()[-2000:])

# %% [markdown]
# ## Bước 4 – Đánh giá trên TẬP KIỂM ĐỊNH, chọn cấu hình (chưa đụng tập test)

# %%
from src.evaluate import evaluate
import numpy as np
ev = cfg["eval"]
COMMON = dict(imgsz=cfg["train"]["imgsz"], device=0, conf_fixed=ev["conf_fixed"], iou_match=ev["iou_match"],
              nms_iou=ev["nms_iou"], batch=ev["batch"])
MODELS = {}
for s in SEEDS:   # TN5-0 = 3 mô hình TN4-1 của notebook 04
    for t in TN4_TARS:
        with tarfile.open(t) as tf:
            m = f"results_tn4/runs/yolo11n__TN4_1__s{s}/weights/best.pt"
            if m in tf.getnames():
                tf.extract(m, WORK / "tn4_weights"); MODELS[("TN5_0", s)] = WORK / "tn4_weights" / m; break
for r_ in plan["runs"]:
    rj = RES5 / "runs" / r_["run_id"] / "run.json"
    if rj.exists() and json.loads(rj.read_text())["status"] == "done":
        MODELS[(r_["data_id"], r_["seed"])] = RES5 / "runs" / r_["run_id"] / "weights" / "best.pt"
print("mô hình có sẵn:", sorted(MODELS))
CONFIGS = ("TN5_0", "TN5_1", "TN5_2")


def summ(res):
    fc = res["fixed_conf"]
    return {"precision": fc["precision"], "recall": fc["recall"], "f1": fc["f1"], "map50": res["ultralytics"]["map50"],
            "map50_95": res["ultralytics"]["map50_95"], "neg_false_alarm": fc["negative_images_with_false_alarm"],
            "neg_images": fc["negative_images"]}


EVAL = {}
for (c, s), w in sorted(MODELS.items()):
    EVAL[(c, s, "hue_val_decision")] = summ(evaluate(w, EXP5 / "hue_val_decision" / "data.yaml", "val", **COMMON))


def agg(c, name, k):
    v = [EVAL[(c, s, name)][k] for s in SEEDS if (c, s, name) in EVAL]
    return (float(np.mean(v)) if v else float("nan"), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))


cands = [c for c in CONFIGS if agg(c, "hue_val_decision", "map50")[2] == len(SEEDS)]
choice = max(cands, key=lambda c: agg(c, "hue_val_decision", "map50")[0])
best_seed = max(SEEDS, key=lambda s: EVAL[(choice, s, "hue_val_decision")]["map50"])
selection = {"rule": "mAP@50 trung bình 3 seed trên tập kiểm định (Huế cũ 113 + thực địa TN4" + (" + TN5)" if HAS_VAL5 else ")"),
             "chosen_config": choice, "chosen_seed_for_demo": best_seed,
             "val_decision_map50": {c: agg(c, "hue_val_decision", "map50")[:2] for c in cands},
             "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
RES5.mkdir(exist_ok=True); (RES5 / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2))
print(json.dumps(selection, ensure_ascii=False, indent=2))

# %% [markdown]
# ## Bước 5 – Tập test (chỉ báo cáo): test cũ 80 ảnh, test thực địa TN4, test ướt TN5 (nếu có)

# %%
TESTS = ["test_old", "test_tn4"] + (["test_wet"] if HAS_TEST5 else [])
for (c, s), w in sorted(MODELS.items()):
    for name in TESTS:
        rd = RES5 / "preds" / f"{c}_s{s}"; rd.mkdir(parents=True, exist_ok=True)
        EVAL[(c, s, name)] = summ(evaluate(w, EXP5 / name / "data.yaml", "test", preds_out=rd / f"preds_{name}.json", **COMMON))
rows = [{"config": c, "seed": s, "set": n, **v} for (c, s, n), v in sorted(EVAL.items())]
import csv
with open(RES5 / "tn5_per_run.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
NAMES = {"hue_val_decision": "Kiểm định (dùng để chọn)", "test_old": "Test cũ 80 ảnh (như bài báo)",
         "test_tn4": "Test thực địa TN4", "test_wet": "Test mặt đường ướt TN5"}
md = ["# Kết quả TN5 (trung bình ± độ lệch chuẩn qua 3 seed, %)", "",
      f"Cấu hình được chọn theo tập kiểm định: **{choice}** (mô hình demo: seed {best_seed}).", ""]
for c in ("TN5_1", "TN5_2"):
    md.append(f"- {c}: " + json.dumps(json.loads((EXP5 / c / 'counts.json').read_text()), ensure_ascii=False))
md.append("")
for n in ["hue_val_decision"] + TESTS:
    md += [f"## {NAMES[n]}", "", "| Cấu hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Ảnh nền báo nhầm |", "|---|---|---|---|---|---|---|"]
    for c in CONFIGS:
        if agg(c, n, "map50")[2] == 0:
            continue
        cell = lambda k: "{:.1f} ± {:.1f}".format(*(100 * x for x in agg(c, n, k)[:2])).replace(".", ",")
        fa = agg(c, n, "neg_false_alarm"); ni = int(agg(c, n, "neg_images")[0])
        md.append(f"| {c} | {cell('precision')} | {cell('recall')} | {cell('f1')} | {cell('map50')} | {cell('map50_95')} | "
                  + f"{fa[0]:.1f}".replace(".", ",") + f"/{ni} |")
    md.append("")
(RES5 / "summary_tn5.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))
shutil.copy2(MODELS[(choice, best_seed)], WORK / f"best_{choice}_s{best_seed}.pt")

# %%
for d in (EXP5, OLD, WEIGHTS, CODE, WORK / "_prev", WORK / "tn4_weights", RES5 / "_tmp_ultralytics", RES5 / "claims"):
    shutil.rmtree(d, ignore_errors=True)
shutil.copy2(RES5 / "summary_tn5.md", WORK / "summary_tn5.md")
with tarfile.open(WORK / "results_tn5.tar", "w") as tf:
    tf.add(RES5, arcname="results_tn5")
shutil.rmtree(RES5)
print("số file output:", sum(1 for p in WORK.rglob("*") if p.is_file()))
print("Tải về: summary_tn5.md, best_*.pt (mô hình demo), results_tn5.tar")
