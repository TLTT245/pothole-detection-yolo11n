# %% [markdown]
# # 05 – Kiểm định chéo theo nhóm (5 fold) – khóa luận chương 3
#
# Xác nhận lại kết luận Giai đoạn 1–3 của bài báo khi **mỗi ảnh Huế đều được dùng làm test đúng một lần**
# (448 ảnh thay vì 80) và khi **mọi cấu hình dừng sớm trên cùng một tập kiểm định Huế** (hết vấn đề valid 107/113).
#
# **Cài đặt**: Accelerator = **GPU T4 x2**, Internet = **On**. Chạy bằng **Save Version → Save & Run All (Commit)**.
#
# **Input cần gắn (Add Input)**:
# 1. `pothole-code` (zip mới nhất của Rebuild-Project: `python tools/package_code.py`)
# 2. `hue-clean` và `pothole-public-clean` (giống notebook 01)
# 3. Output của notebook **01** (để lấy `registry/manifest.csv` – đúng nhóm ảnh đã dùng trong bài báo)
# 4. *(Phiên thứ 2 trở đi, nếu phiên trước chưa xong)* output của version 05 trước (`results_cv.tar`)
#
# **Ước tính**: 7 cấu hình × 5 fold × 1 seed = 35 lần huấn luyện ≈ 10 giờ GPU ≈ 5–6 giờ trên T4 × 2.
#
# **Output**: `results_cv.tar` (mọi run: best.pt, run.json, dự đoán từng ảnh), `summary/cv_tables.md` (bảng cho khóa luận),
# `cv_prep/` (folds.csv, báo cáo chia fold, kế hoạch). Tải về và giải nén vào `kaggle_outputs/nb05/`.

# %%
HOURS_BUDGET = 11.0      # giờ tối đa cho cả notebook, chừa ~1 h an toàn (Kaggle cắt ở 12 h)
ULTRALYTICS = "8.4.178"  # trùng configs/train.yaml và máy Windows
HUE_DIR = None           # None = tự tìm (giống notebook 01)
PUBLIC_DIR = None
BOOTSTRAP = 2000

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)

# %%
import glob, json, os, shutil, tarfile, time
from pathlib import Path
T_START = time.time()
DEADLINE = T_START + HOURS_BUDGET * 3600

def find_one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"Không thấy {what} ({pattern})"
    return Path(hits[0])

def yolo_roots():
    roots = set()
    for d in glob.glob("/kaggle/input/**/images", recursive=True):
        p = Path(d).parent
        roots.add(p.parent if p.name in ("train", "valid", "val", "test") else p)
    return sorted(roots)

CODE_SRC = find_one("/kaggle/input/**/data_tools/make_cv_data.py", "mã nguồn MỚI (có make_cv_data.py)").parent.parent
REGISTRY = find_one("/kaggle/input/**/registry/manifest.csv", "output notebook 01 (registry/manifest.csv)").parent
if HUE_DIR is None:
    c = [r for r in yolo_roots() if "hue" in str(r).lower()]
    assert len(c) == 1, f"Đặt HUE_DIR. Ứng viên: {c}"
    HUE_DIR = str(c[0])
if PUBLIC_DIR is None:
    c = [r for r in yolo_roots() if "hue" not in str(r).lower() and "test" not in str(r).lower()]
    assert len(c) == 1, f"Đặt PUBLIC_DIR. Ứng viên: {c}"
    PUBLIC_DIR = str(c[0])
WORK = Path("/kaggle/working")
CODE, PREP, CVDATA = WORK / "code", WORK / "cv_prep", WORK / "cv_data"
RESULTS, WEIGHTS = WORK / "results_cv", WORK / "weights"
if CODE.exists():
    shutil.rmtree(CODE)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
os.chdir(CODE)
sys.path.insert(0, str(CODE))
print("code:", CODE_SRC, "\nregistry:", REGISTRY, "\nHUE_DIR:", HUE_DIR, "\nPUBLIC_DIR:", PUBLIC_DIR)

import torch
from src.seed_utils import environment
print(environment())
N_GPU = torch.cuda.device_count()
assert N_GPU >= 1, "Chưa bật GPU (Settings → Accelerator → GPU T4 x2)"

# %% [markdown]
# ## Bước 1 – Chia 5 fold theo nhóm + kế hoạch
# **Kiểm tra**: mỗi fold ≈ 90 ảnh, số ảnh nền và ổ gà gần bằng nhau; dòng `passed`; N (ảnh Huế train) ≈ 260.
# Chia fold **không** dùng kết quả mô hình (chỉ dùng nhóm ảnh, số ảnh nền, số ổ gà).

# %%
import yaml
from data_tools.common import read_csv, write_json
from data_tools.make_folds import build as build_folds, report_markdown
from data_tools.make_cv_data import make_cv_plan
cv_cfg = yaml.safe_load(open(CODE / "configs" / "cv.yaml", encoding="utf-8"))
shutil.rmtree(PREP, ignore_errors=True)
folds, frep = build_folds(REGISTRY, PREP, cv_cfg["k_folds"], cv_cfg["fold_seed"], 3000)
print(report_markdown(frep))
manifest = read_csv(REGISTRY / "manifest.csv")
plan = make_cv_plan(manifest, read_csv(PREP / "folds.csv"), cv_cfg)
write_json(PREP / "cv_plan.json", plan)
shutil.copy(CODE / "configs" / "cv.yaml", PREP / "cv.yaml")
shutil.copy(CODE / "configs" / "train.yaml", PREP / "train.yaml")
PLAN = PREP / "cv_plan.json"
print("Kích thước:", plan["sizes"], "\nSố ảnh mỗi fold:", plan["fold_sets"])
print(len(plan["datasets"]), "bộ dữ liệu,", len(plan["runs"]), "lần huấn luyện")

# %% [markdown]
# ## Bước 2 – Dựng dữ liệu (song song 4 CPU) + kiểm tra rò rỉ
# Mỗi fold: `F{f}_test` (test), `F{f}_innerval` (kiểm định trong, dùng chung), và mỗi cấu hình một thư mục train
# (ảnh gốc + 2 bản tăng cường). **Kiểm tra**: dòng `OK – không rò rỉ`.

# %%
from concurrent.futures import ProcessPoolExecutor
from data_tools.make_cv_data import build_fold_eval_sets, build_cv_dataset
roots = {"hue": HUE_DIR, "public": PUBLIC_DIR}
t0 = time.time()
print(build_fold_eval_sets(plan, manifest, roots, CVDATA))

def _build(item):
    did, spec = item
    c = build_cv_dataset(did, spec, plan, manifest, roots, CVDATA)
    return did, {k: v for k, v in c.items() if not k.endswith("_ids") and k != "spec"}

with ProcessPoolExecutor(max_workers=4) as ex:
    built = dict(ex.map(_build, plan["datasets"].items()))
import pandas as pd
display(pd.DataFrame(built).T)
print(f"({time.time() - t0:.0f}s)")

# kiểm tra: test của các fold rời nhau và phủ hết ảnh Huế; không nhóm nào vừa train vừa test/kiểm định trong
grp = {r["image_id"]: r["group"] for r in manifest}
all_test = []
for f in range(plan["k_folds"]):
    s_test = json.loads((CVDATA / f"F{f}_test" / "set.json").read_text())
    s_in = json.loads((CVDATA / f"F{f}_innerval" / "set.json").read_text())
    all_test += s_test["image_ids"]
    assert not {grp[i] for i in s_test["image_ids"]} & {grp[i] for i in s_in["image_ids"]}
assert len(all_test) == len(set(all_test)) == len(folds), "test các fold phải rời nhau và phủ hết ảnh Huế"
print(f"OK – không rò rỉ; {len(all_test)} ảnh Huế, mỗi ảnh nằm trong test của đúng 1 fold")

# %% [markdown]
# ## Bước 3 – Nhập kết quả phiên trước, tải trọng số, chạy thử 1 epoch
# **Kiểm tra**: `SMOKE OK`. Kết quả chạy thử bị xóa ngay.

# %%
prev = []
for i, t in enumerate(p for p in sorted(glob.glob("/kaggle/input/**/results_cv.tar", recursive=True)) if Path(p).is_file()):
    d = WORK / "_prev" / str(i)
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(d)
    prev.append(str(d / "results_cv"))
print("Kết quả cũ:", prev)
prev += [str(Path(d).parent) for d in glob.glob("/kaggle/input/**/results_cv/runs", recursive=True) if Path(d).is_dir()]   # Kaggle đã tự giải nén tar
subprocess.run([sys.executable, "-m", "src.run_queue", "import", "--results", str(RESULTS), "--previous", *prev], check=True)
subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RESULTS)], check=True)

from ultralytics import YOLO
cfg = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
WEIGHTS.mkdir(exist_ok=True)
os.chdir(WEIGHTS)
for name in {c["model"] for c in plan["configs"]}:
    YOLO(cfg["models"][name])
os.chdir(CODE)

smoke = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
smoke["train"].update(epochs=1, plots=False)
yaml.safe_dump(smoke, open(WORK / "train_smoke.yaml", "w"))
rid = plan["runs"][0]["run_id"]
r = subprocess.run([sys.executable, "-m", "src.train", "--plan", str(PLAN), "--run-id", rid, "--exp-data", str(CVDATA),
                    "--results", str(WORK / "results_smoke"), "--weights-dir", str(WEIGHTS),
                    "--train-cfg", str(WORK / "train_smoke.yaml"), "--device", "0"], capture_output=True, text=True)
print(r.stdout[-2500:], r.stderr[-2500:])
rec = json.loads((WORK / "results_smoke" / "runs" / rid / "run.json").read_text())
assert rec["status"] == "done", rec.get("traceback")
assert (WORK / "results_smoke" / "runs" / rid / "preds_test_fold.json").exists()
print("SMOKE OK – evals:", list(rec["evals"]))
shutil.rmtree(WORK / "results_smoke")

# %% [markdown]
# ## Bước 4 – Huấn luyện trên mọi GPU (thứ tự: fold 0 → 4, trong mỗi fold đủ 7 cấu hình)
# Log: `results_cv/logs/<run_id>.log`. Run lỗi được đánh dấu `failed`, phiên sau tự chạy lại.

# %%
procs = []
for g in range(N_GPU):
    cmd = [sys.executable, "-m", "src.run_queue", "worker", "--gpu", str(g), "--deadline", str(DEADLINE),
           "--plan", str(PLAN), "--exp-data", str(CVDATA), "--results", str(RESULTS), "--weights-dir", str(WEIGHTS),
           "--train-cfg", str(CODE / "configs" / "train.yaml"), "--epochs", str(cfg["train"]["epochs"]),
           "--code-dir", str(CODE)]
    procs.append(subprocess.Popen(cmd, stdout=open(WORK / f"worker{g}.log", "w"), stderr=subprocess.STDOUT))
    time.sleep(20)
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(f"--- {(time.time() - T_START) / 3600:.2f} h", flush=True)
    subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RESULTS)])
for g in range(N_GPU):
    print((WORK / f"worker{g}.log").read_text()[-3000:])

# %% [markdown]
# ## Bước 5 – Bảng kết quả + đóng gói
# `summary/cv_tables.md`: (A) trung bình ± độ lệch chuẩn qua 5 fold, (B) so sánh cặp với TN2_Hue trong cùng fold,
# (C) gộp dự đoán ngoài fold + khoảng tin cậy 95% bootstrap theo nhóm, (D) bootstrap ghép cặp.
# Nếu còn run chưa xong, bảng ghi rõ; gắn output này làm input và chạy lại notebook để hoàn tất.

# %%
subprocess.run([sys.executable, "-m", "src.cv_summarize", "--plan", str(PLAN), "--folds", str(PREP / "folds.csv"),
                "--results", str(RESULTS), "--bootstrap", str(BOOTSTRAP)], check=True)
for d in (CVDATA, WEIGHTS, RESULTS / "_tmp_ultralytics", RESULTS / "claims", CODE, WORK / "_prev"):
    shutil.rmtree(d, ignore_errors=True)
shutil.copytree(PREP, RESULTS / "cv_prep", dirs_exist_ok=True)
shutil.copytree(RESULTS / "summary", WORK / "summary", dirs_exist_ok=True)
with tarfile.open(WORK / "results_cv.tar", "w") as tf:
    tf.add(RESULTS, arcname="results_cv")
shutil.rmtree(RESULTS)
n_files = sum(1 for p in WORK.rglob("*") if p.is_file())
print(f"results_cv.tar: {(WORK / 'results_cv.tar').stat().st_size / 2**20:.0f} MB | số file output: {n_files}")
assert n_files < 450
