# %% [markdown]
# # 04 – Thí nghiệm 4 (TN4): bổ sung dữ liệu thực địa vào TN2 (GPU T4 × 2)
#
# **Câu hỏi**: thêm ảnh ổ gà chụp từ xe máy (TN4-1), thêm ảnh nền "khó" – nắp cống, vết nứt, vạch sơn, nước
# đọng… (TN4-2) và thêm ảnh nền bị làm nhòe mạnh như video rung (TN4-3) có giúp mô hình chỉ dùng dữ liệu Huế (TN2)
# bắt được nhiều ổ gà hơn / bớt báo nhầm không? Ảnh có ổ gà mới: gốc + 3 bản tăng cường (nhòe nhẹ, ổ gà vẫn rõ).
#
# | Cấu hình | Train | Ghi chú |
# |---|---|---|
# | TN4-0 = TN2 | 250 ảnh Huế cũ (×3 tăng cường) | **dùng lại 3 mô hình TN2 đã có**, chỉ đánh giá lại |
# | TN4-1 | TN2 + ảnh CÓ ổ gà mới (×3, có nhòe chuyển động) | 3 seed |
# | TN4-2 | TN4-1 + ảnh NỀN khó mới (×3) | 3 seed |
# | TN4-3 | TN4-2 + ảnh nền bị làm **nhòe mạnh** (nhãn rỗng): 2 bản/ảnh nền mới + 1 bản/ảnh nền TN2 cũ | 3 seed – chống nhận nhầm vệt nhòe video |
# | TN4-4 | **cân bằng**: TN4-1 + ảnh nền khó mới (chỉ ảnh gốc, không tăng cường) + 1 bản nhòe mạnh/ảnh nền mới; tỷ lệ ảnh nền ~32% | 3 seed |
#
# TN4-4 được thêm sau khi TN4-2/TN4-3 cho thấy (trên cả tập kiểm định) ảnh nền giảm báo nhầm nhưng làm giảm Recall khi
# tỷ lệ ảnh nền trong train lên 36–45%. Gắn output version 04 trước (`results_tn4.tar`) -> TN4-1..3 không chạy lại.
#
# Mọi cấu hình dùng **cùng** tập valid (valid TN2 + valid mới) và cùng tham số huấn luyện như bài báo.
# Chọn cấu hình **trên tập kiểm định Huế (cũ 113 ảnh + mới)**, ghi lại lựa chọn **trước** khi chạy tập test.
#
# **Cài đặt**: GPU T4 x2, Internet On. **Input cần gắn**:
# 1. `pothole-code` (bản mới nhất – có `tools/build_tn4_data.py`, `data_tools/augment.py` mới)
# 2. Output notebook **01** (có `exp_data.tar`) – lấy đúng dữ liệu TN2, tập kiểm định và tập test 80 ảnh cũ
# 3. Output notebook **02** (có `results.tar`) – lấy 3 mô hình TN2 để so sánh
# 4. Dataset **tn4-newdata** (file `dist/tn4_newdata.zip` tạo trên máy bằng `python -m tools.build_tn4_data`)
# 5. *(Phiên thứ 2 trở đi, nếu hết giờ)* output của version 04 trước (`results_tn4.tar`)

# %%
HOURS_BUDGET = 8.0
ULTRALYTICS = "8.4.178"
SEEDS = [42, 123, 2026]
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


CODE_SRC = find("/kaggle/input/**/data_tools/common.py", "mã nguồn pothole-code")[0].parent.parent
EXP_TAR = find("/kaggle/input/**/exp_data.tar", "output notebook 01 (exp_data.tar)")[0]
NB02_TARS = [t for t in find("/kaggle/input/**/results.tar", "output notebook 02 (results.tar)")]
NEW = find("/kaggle/input/**/tn4_newdata/counts.json", "dataset tn4-newdata")[0].parent
PREV_TN4 = find("/kaggle/input/**/results_tn4.tar", "kết quả TN4 phiên trước", need=False)
WORK = Path("/kaggle/working")
CODE, EXP4, RES4, WEIGHTS = WORK / "code", WORK / "exp_tn4", WORK / "results_tn4", WORK / "weights"
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
os.chdir(CODE); sys.path.insert(0, str(CODE))
shutil.copy(EXP_TAR.parent / "plan" / "train.yaml", CODE / "configs" / "train.yaml")   # đúng tham số của bài báo
import torch
N_GPU = torch.cuda.device_count(); assert N_GPU >= 1, "Chưa bật GPU"
print("code", CODE_SRC, "| exp_data", EXP_TAR, "| new", NEW, "| GPU", N_GPU)
print(json.loads((NEW / "counts.json").read_text(encoding="utf-8"))["splits"])

# %% [markdown]
# ## Bước 1 – Ghép dữ liệu: TN2 (giữ nguyên, kể cả ảnh tăng cường) + dữ liệu mới

# %%
import yaml
TN2 = "P0000_H0250"
OLD = WORK / "old"
if not (OLD / "exp_data" / TN2).exists():
    with tarfile.open(EXP_TAR) as tf:
        tf.extractall(OLD, members=[m for m in tf.getmembers()
                                    if m.name.startswith((f"exp_data/{TN2}/", "exp_data/hue_val_decision/", "exp_data/hue_test/"))])
O = OLD / "exp_data"


def copy_split(src, dst, keep=None):
    """Chép images/labels (không đổi tên; tên ảnh cũ và mới không trùng nhau vì ảnh mới có tiền tố tn4_).
    keep(stem) -> bool: chỉ chép các file được chọn (TN4-4: ảnh nền gốc, 1 bản nhòe mạnh)."""
    n = 0
    for sub in ("images", "labels"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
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


def make_blur_negatives(src, dst):
    """Ảnh nền GỐC (nhãn rỗng, không phải bản __aug) của TN2 -> 1 bản nhòe mạnh, nhãn rỗng (data_tools.augment.blur_negative)."""
    from PIL import Image
    from data_tools.augment import blur_negative, copy_rng
    n = 0
    for lb in sorted((src / "labels").glob("*.txt")):
        if "__aug" in lb.stem or lb.read_text().strip():
            continue
        im = Image.open(src / "images" / f"{lb.stem}.jpg").convert("RGB")
        bim, _ = blur_negative(im, copy_rng(2026, "blurneg|tn2|" + lb.stem, 1))
        bim.save(dst / "images" / f"{lb.stem}__blurneg1.jpg", quality=95)
        (dst / "labels" / f"{lb.stem}__blurneg1.txt").write_text("")
        n += 1
    print("ảnh nền nhòe mạnh từ TN2 cũ:", n)
    return n


def n_bg(d):
    return sum(1 for f in (d / "labels").glob("*.txt") if not f.read_text().strip())


if not (EXP4 / "TN4_4" / "data.yaml").exists():
    shutil.rmtree(EXP4, ignore_errors=True)
    ORIG_ONLY = lambda stem: "__" not in stem                 # ảnh gốc, bỏ bản tăng cường
    ONE_BLUR = lambda stem: stem.endswith("__blurneg1")       # 1 bản nhòe mạnh / ảnh nền
    CONFIGS = {"TN4_1": [("train_pos", None)],
               "TN4_2": [("train_pos", None), ("train_neg", None)],
               "TN4_3": [("train_pos", None), ("train_neg", None), ("train_blurneg", None)],
               "TN4_4": [("train_pos", None), ("train_neg", ORIG_ONLY), ("train_blurneg", ONE_BLUR)]}
    for cfg_id, parts in CONFIGS.items():
        d = EXP4 / cfg_id
        n_old = copy_split(O / TN2 / "train", d / "train")
        n_new = sum(copy_split(NEW / p, d / "train", keep) for p, keep in parts)
        if cfg_id == "TN4_3":   # thêm 1 bản nhòe mạnh cho mỗi ảnh nền GỐC của TN2 cũ (nhãn rỗng)
            n_new += make_blur_negatives(O / TN2 / "train", d / "train")
        copy_split(O / TN2 / "val", d / "val"); copy_split(NEW / "val", d / "val")
        write_yaml(d)
        counts = {"train_images_total": n_old + n_new, "train_images_tn2": n_old, "train_images_new": n_new,
                  "train_background_images": n_bg(d / "train"),
                  "val_images": len(list((d / "val" / "images").glob("*"))), "parts": [p for p, _ in parts]}
        counts["background_ratio"] = round(counts["train_background_images"] / counts["train_images_total"], 3)
        (d / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        print(cfg_id, counts)
    # tập kiểm định dùng để LỰA CHỌN: kiểm định Huế cũ (113) + valid mới
    d = EXP4 / "hue_val_decision"; copy_split(O / "hue_val_decision" / "val", d / "val"); copy_split(NEW / "val", d / "val")
    write_yaml(d, train="val/images", val="val/images")
    d = EXP4 / "val_new"; copy_split(NEW / "val", d / "val"); write_yaml(d, train="val/images", val="val/images")
    d = EXP4 / "test_old"; copy_split(O / "hue_test" / "test", d / "test"); write_yaml(d, "test/images", "test/images", "test/images")
    d = EXP4 / "test_new"; copy_split(NEW / "test", d / "test"); write_yaml(d, "test/images", "test/images", "test/images")
    # kiểm tra: không ảnh mới nào ở 2 tập
    stems = {s: {f.stem.split("__")[0] for f in (NEW / s / "images").glob("*")} for s in ("train_pos", "train_neg", "val", "test")}
    stems["train_neg"] |= {f.stem.split("__")[0] for f in (NEW / "train_blurneg" / "images").glob("*")}
    ks = list(stems)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not stems[ks[i]] & stems[ks[j]], f"rò rỉ {ks[i]}/{ks[j]}"
    print("OK – không rò rỉ giữa train/val/test của dữ liệu mới")

# %%
plan = {"data_seed": 2026, "experiment": "TN4", "runs": []}
for cfg_id in ("TN4_1", "TN4_2", "TN4_3", "TN4_4"):
    c = json.loads((EXP4 / cfg_id / "counts.json").read_text())
    for s in SEEDS:
        plan["runs"].append({"run_id": f"yolo11n__{cfg_id}__s{s}", "model": "yolo11n", "data_id": cfg_id, "seed": s,
                             "train_images": c["train_images_total"]})
PLAN = WORK / "plan_tn4.json"; PLAN.write_text(json.dumps(plan, indent=2))
prev = []
for i, t in enumerate(PREV_TN4):
    d = WORK / "_prev_tn4" / str(i); d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(d)
    prev.append(str(d / "results_tn4"))
subprocess.run([sys.executable, "-m", "src.run_queue", "import", "--results", str(RES4), "--previous", *prev], check=True)
subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RES4)], check=True)

# %% [markdown]
# ## Bước 2 – Trọng số khởi tạo + chạy thử 1 epoch (mong đợi: `SMOKE OK`)

# %%
from ultralytics import YOLO
cfg = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
WEIGHTS.mkdir(exist_ok=True); os.chdir(WEIGHTS); YOLO(cfg["models"]["yolo11n"]); os.chdir(CODE)
smoke = yaml.safe_load(open(CODE / "configs" / "train.yaml")); smoke["train"].update(epochs=1, plots=False)
yaml.safe_dump(smoke, open(WORK / "train_smoke.yaml", "w"))
rid = plan["runs"][-1]["run_id"]
r = subprocess.run([sys.executable, "-m", "src.train", "--plan", str(PLAN), "--run-id", rid, "--exp-data", str(EXP4),
                    "--results", str(WORK / "smoke"), "--weights-dir", str(WEIGHTS),
                    "--train-cfg", str(WORK / "train_smoke.yaml"), "--device", "0"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert json.loads((WORK / "smoke" / "runs" / rid / "run.json").read_text())["status"] == "done"
shutil.rmtree(WORK / "smoke"); print("SMOKE OK")

# %% [markdown]
# ## Bước 3 – Huấn luyện TN4-1…TN4-4 (3 seed) trên mọi GPU – run đã xong ở phiên trước được bỏ qua

# %%
procs = []
for g in range(N_GPU):
    cmd = [sys.executable, "-m", "src.run_queue", "worker", "--gpu", str(g), "--deadline", str(DEADLINE),
           "--plan", str(PLAN), "--exp-data", str(EXP4), "--results", str(RES4), "--weights-dir", str(WEIGHTS),
           "--train-cfg", str(CODE / "configs" / "train.yaml"), "--epochs", str(cfg["train"]["epochs"]), "--code-dir", str(CODE)]
    procs.append(subprocess.Popen(cmd, stdout=open(WORK / f"worker{g}.log", "w"), stderr=subprocess.STDOUT)); time.sleep(20)
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(f"--- {(time.time() - T_START) / 3600:.2f} h", flush=True)
    subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RES4)])
for g in range(N_GPU):
    print((WORK / f"worker{g}.log").read_text()[-2000:])

# %% [markdown]
# ## Bước 4 – Đánh giá trên TẬP KIỂM ĐỊNH, chọn cấu hình (chưa đụng tập test)

# %%
from src.evaluate import evaluate
ev = cfg["eval"]; DEV = 0
COMMON = dict(imgsz=cfg["train"]["imgsz"], device=DEV, conf_fixed=ev["conf_fixed"], iou_match=ev["iou_match"],
              nms_iou=ev["nms_iou"], batch=ev["batch"])
MODELS = {}
for s in SEEDS:   # TN4-0 = 3 mô hình TN2 đã huấn luyện ở notebook 02
    for t in NB02_TARS:
        with tarfile.open(t) as tf:
            m = f"results/runs/yolo11n__{TN2}__s{s}/weights/best.pt"
            if m in tf.getnames():
                tf.extract(m, WORK / "tn2_weights"); MODELS[("TN4_0", s)] = WORK / "tn2_weights" / m; break
for r_ in plan["runs"]:
    rj = RES4 / "runs" / r_["run_id"] / "run.json"
    if rj.exists() and json.loads(rj.read_text())["status"] == "done":
        MODELS[(r_["data_id"], r_["seed"])] = RES4 / "runs" / r_["run_id"] / "weights" / "best.pt"
print("mô hình có sẵn:", sorted(MODELS))


def summarize_fc(res):
    fc = res["fixed_conf"]
    return {"precision": fc["precision"], "recall": fc["recall"], "f1": fc["f1"],
            "map50": res["ultralytics"]["map50"], "map50_95": res["ultralytics"]["map50_95"],
            "neg_false_alarm": fc["negative_images_with_false_alarm"], "neg_images": fc["negative_images"]}


EVAL = {}
for (c, s), w in sorted(MODELS.items()):
    for name in ("hue_val_decision", "val_new"):
        EVAL[(c, s, name)] = summarize_fc(evaluate(w, EXP4 / name / "data.yaml", "val", **COMMON))
import numpy as np
def agg(c, name, k):
    v = [EVAL[(c, s, name)][k] for s in SEEDS if (c, s, name) in EVAL]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
cands = [c for c in ("TN4_0", "TN4_1", "TN4_2", "TN4_3", "TN4_4") if agg(c, "hue_val_decision", "map50")[2] == len(SEEDS)]
choice = max(cands, key=lambda c: agg(c, "hue_val_decision", "map50")[0])
best_seed = max(SEEDS, key=lambda s: EVAL[(choice, s, "hue_val_decision")]["map50"])
selection = {"rule": "mAP@50 trung bình 3 seed trên tập kiểm định Huế (cũ 113 + mới)", "chosen_config": choice,
             "chosen_seed_for_demo": best_seed,
             "val_decision_map50": {c: agg(c, "hue_val_decision", "map50")[:2] for c in cands},
             "decided_at": time.strftime("%Y-%m-%d %H:%M:%S")}
RES4.mkdir(exist_ok=True); (RES4 / "selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2))
print(json.dumps(selection, ensure_ascii=False, indent=2))

# %% [markdown]
# ## Bước 5 – Tập test (chỉ báo cáo): test cũ 80 ảnh + test mới

# %%
for (c, s), w in sorted(MODELS.items()):
    for name in ("test_old", "test_new"):
        EVAL[(c, s, name)] = summarize_fc(evaluate(w, EXP4 / name / "data.yaml", "test", **COMMON))
rows = [{"config": c, "seed": s, "set": n, **v} for (c, s, n), v in sorted(EVAL.items())]
import csv
with open(RES4 / "tn4_per_run.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
NAMES = {"hue_val_decision": "Kiểm định Huế (cũ + mới) – dùng để chọn", "val_new": "Kiểm định mới",
         "test_old": "Test cũ 80 ảnh (như bài báo)", "test_new": "Test mới (ảnh thực địa)"}
md = ["# Kết quả TN4 (trung bình ± độ lệch chuẩn qua 3 seed, %)", "",
      f"Cấu hình được chọn theo tập kiểm định: **{choice}** (mô hình demo: seed {best_seed}).", ""]
for n, title in NAMES.items():
    md += [f"## {title}", "", "| Cấu hình | Precision | Recall | F1 | mAP@50 | mAP@50-95 | Ảnh nền báo nhầm |", "|---|---|---|---|---|---|---|"]
    for c in ("TN4_0", "TN4_1", "TN4_2", "TN4_3", "TN4_4"):
        if agg(c, n, "map50")[2] == 0:
            continue
        cell = lambda k: "{:.1f} ± {:.1f}".format(*(100 * x for x in agg(c, n, k)[:2])).replace(".", ",")
        fa = agg(c, n, "neg_false_alarm"); ni = int(agg(c, n, "neg_images")[0])
        md.append(f"| {c} | {cell('precision')} | {cell('recall')} | {cell('f1')} | {cell('map50')} | {cell('map50_95')} | "
                  f"{fa[0]:.1f}/{ni} |")
    md.append("")
(RES4 / "summary_tn4.md").write_text("\n".join(md), encoding="utf-8"); print("\n".join(md))
shutil.copy2(MODELS[(choice, best_seed)], WORK / f"best_{choice}_s{best_seed}.pt")

# %%
# Đóng gói (Kaggle lưu tối đa ~500 file output)
for d in (EXP4, OLD, WEIGHTS, CODE, WORK / "_prev_tn4", WORK / "tn2_weights", RES4 / "_tmp_ultralytics", RES4 / "claims"):
    shutil.rmtree(d, ignore_errors=True)
shutil.copy2(RES4 / "summary_tn4.md", WORK / "summary_tn4.md")
with tarfile.open(WORK / "results_tn4.tar", "w") as tf:
    tf.add(RES4, arcname="results_tn4")
shutil.rmtree(RES4)
print("số file output:", sum(1 for p in WORK.rglob("*") if p.is_file()))
print("Tải về: summary_tn4.md, best_*.pt (mô hình demo), results_tn4.tar")
