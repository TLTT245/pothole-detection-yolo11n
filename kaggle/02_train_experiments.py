# %% [markdown]
# # 02 – Huấn luyện đa seed (GPU T4 × 2)
#
# **Cài đặt notebook**: Accelerator = **GPU T4 x2**, Internet = **On**, Persistence: không cần.
# Chạy bằng **Save Version → Save & Run All (Commit)** để phiên chạy nền tối đa 12 giờ, không phụ thuộc trình duyệt.
#
# **Input cần gắn**:
# 1. `pothole-code` (mã nguồn)
# 2. Output của notebook **01** (chứa `registry/`, `plan/`, `exp_data.tar`)
# 3. *(Phiên thứ 2 trở đi)* output của các version 02 trước → các run đã xong được nhập lại, không chạy lại.
#
# **Cơ chế an toàn**:
# - Mỗi run = (mô hình, bộ dữ liệu, seed) có thư mục riêng; run đã xong không bao giờ bị ghi đè.
# - 2 worker (mỗi GPU một worker) lấy việc theo thứ tự: seed 42 → 123 → 2026; trong mỗi seed: Giai đoạn 1, 2, 3, 0.
# - Không khởi động run mới nếu ước tính vượt hạn `HOURS_BUDGET` (Kaggle cắt phiên ở 12 h và sẽ mất output).

# %%
HOURS_BUDGET = 11.0          # thời gian tối đa cho cả notebook (giờ), chừa ~1 h an toàn
ULTRALYTICS = "8.4.178"      # phải trùng configs/train.yaml và máy Windows

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)

# %%
import glob, json, os, shutil, time
from pathlib import Path
T_START = time.time()
DEADLINE = T_START + HOURS_BUDGET * 3600

def find_one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True))
    assert hits, f"Không thấy {what} ({pattern})"
    return Path(hits[0])

CODE_SRC = find_one("/kaggle/input/**/data_tools/common.py", "mã nguồn").parent.parent
# output notebook 01 = thư mục chứa exp_data.tar (output của 02 cũng có plan/ nhưng không có exp_data.tar)
PREP = find_one("/kaggle/input/**/exp_data.tar", "output notebook 01 (exp_data.tar)").parent
WORK = Path("/kaggle/working")
CODE, RESULTS, EXP, WEIGHTS = WORK / "code", WORK / "results", WORK / "exp_data", WORK / "weights"
if CODE.exists():
    shutil.rmtree(CODE)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
os.chdir(CODE)
sys.path.insert(0, str(CODE))
print("code:", CODE_SRC, "\nprep:", PREP)

import torch, ultralytics
from src.seed_utils import environment
print(environment())
N_GPU = torch.cuda.device_count()
print("GPU:", [torch.cuda.get_device_name(i) for i in range(N_GPU)])
assert N_GPU >= 1, "Chưa bật GPU (Settings → Accelerator → GPU T4 x2)"

# %% [markdown]
# ## Bước 1 – Chép dữ liệu đã dựng, sửa đường dẫn trong data.yaml, nhập kết quả cũ
# **Kiểm tra**: số run `done` nhập từ phiên trước (0 ở phiên đầu).

# %%
import yaml
for sub in ("registry", "plan"):
    if (WORK / sub).exists():
        shutil.rmtree(WORK / sub)
    shutil.copytree(PREP / sub, WORK / sub)
import tarfile
if not EXP.exists():
    with tarfile.open(PREP / "exp_data.tar") as tf:
        tf.extractall(WORK)
for y in EXP.glob("*/data.yaml"):           # đường dẫn tuyệt đối trỏ sang thư mục làm việc mới
    d = yaml.safe_load(open(y))
    d["path"] = y.parent.as_posix()
    yaml.safe_dump(d, open(y, "w"), sort_keys=False)
# dùng đúng cấu hình đã lưu cùng kế hoạch (tránh lệch nếu mã nguồn được sửa sau)
shutil.copy(WORK / "plan" / "train.yaml", CODE / "configs" / "train.yaml")
PLAN = WORK / "plan" / "plan.json"
plan = json.loads(PLAN.read_text())

# kết quả các version 02 trước: results.tar -> giải nén vào _prev/<i>/results
prev = []
for i, t in enumerate(sorted(glob.glob("/kaggle/input/**/results.tar", recursive=True))):
    d = WORK / "_prev" / str(i)
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(d)
    prev.append(str(d / "results"))
print("Kết quả cũ:", prev)
subprocess.run([sys.executable, "-m", "src.run_queue", "import", "--results", str(RESULTS), "--previous", *prev], check=True)
subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RESULTS)], check=True)

# %% [markdown]
# ## Bước 2 – Tải trọng số khởi tạo (một lần, tránh 2 tiến trình tải cùng lúc)

# %%
from ultralytics import YOLO
cfg = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
WEIGHTS.mkdir(exist_ok=True)
os.chdir(WEIGHTS)
for name, w in cfg["models"].items():
    YOLO(w)  # tải về thư mục hiện tại
    print(name, (WEIGHTS / w).exists())
os.chdir(CODE)

# %% [markdown]
# ## Bước 2b – Chạy thử 1 epoch (≈2 phút) để chắc chắn toàn bộ pipeline chạy được trước khi chạy 11 giờ
# **Kết quả mong đợi**: dòng `SMOKE OK`. Kết quả chạy thử bị xóa ngay, không lẫn vào kết quả thật.

# %%
smoke_cfg = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
smoke_cfg["train"].update(epochs=1, plots=False)
yaml.safe_dump(smoke_cfg, open(WORK / "train_smoke.yaml", "w"))
rid = plan["runs"][0]["run_id"]
r = subprocess.run([sys.executable, "-m", "src.train", "--plan", str(PLAN), "--run-id", rid, "--exp-data", str(EXP),
                    "--results", str(WORK / "results_smoke"), "--weights-dir", str(WEIGHTS),
                    "--train-cfg", str(WORK / "train_smoke.yaml"), "--device", "0"], capture_output=True, text=True)
print(r.stdout[-2500:], r.stderr[-2500:])
rec = json.loads((WORK / "results_smoke" / "runs" / rid / "run.json").read_text())
assert rec["status"] == "done", rec.get("traceback")
print("SMOKE OK – decision-val keys:", list(rec["eval_val_decision"]["fixed_conf"])[:6])
shutil.rmtree(WORK / "results_smoke")

# %% [markdown]
# ## Bước 3 – Chạy hàng đợi trên mọi GPU
# Log từng run: `results/logs/<run_id>.log`. Cell in trạng thái mỗi 5 phút.
# **Nếu một run lỗi**: run đó được đánh dấu `failed` (có traceback trong `run.json`), các run khác vẫn chạy.
# Phiên sau sẽ tự chạy lại run lỗi/chưa chạy.

# %%
epochs = cfg["train"]["epochs"]
procs = []
for g in range(N_GPU):
    cmd = [sys.executable, "-m", "src.run_queue", "worker", "--gpu", str(g), "--deadline", str(DEADLINE),
           "--plan", str(PLAN), "--exp-data", str(EXP), "--results", str(RESULTS), "--weights-dir", str(WEIGHTS),
           "--train-cfg", str(CODE / "configs" / "train.yaml"), "--epochs", str(epochs), "--code-dir", str(CODE)]
    procs.append(subprocess.Popen(cmd, stdout=open(WORK / f"worker{g}.log", "w"), stderr=subprocess.STDOUT))
    time.sleep(20)  # lệch pha để 2 worker không cache RAM cùng lúc
while any(p.poll() is None for p in procs):
    time.sleep(300)
    el = (time.time() - T_START) / 3600
    print(f"--- {el:.2f} h", flush=True)
    subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RESULTS)])
for g in range(N_GPU):
    print((WORK / f"worker{g}.log").read_text()[-3000:])

# %% [markdown]
# ## Bước 4 – Tổng hợp trên tập validation Huế dùng chung (chưa đụng tới tập test)

# %%
subprocess.run([sys.executable, "-m", "src.summarize", "--plan", str(PLAN), "--results", str(RESULTS),
                "--table2", str(WORK / "plan" / "table2_counts.csv")], check=True)

# %%
# Dọn dẹp + đóng gói (Kaggle chỉ lưu tối đa ~500 file output):
#   results.tar  = toàn bộ run (best.pt, run.json, đường huấn luyện...) -> gắn làm input cho phiên 02 sau / notebook 03
#   summary/     = bảng + hình (bản xem nhanh, cũng nằm trong results.tar)
for d in (EXP, WEIGHTS, RESULTS / "_tmp_ultralytics", RESULTS / "claims", CODE, WORK / "_prev"):
    shutil.rmtree(d, ignore_errors=True)
if (RESULTS / "summary").exists():
    shutil.copytree(RESULTS / "summary", WORK / "summary", dirs_exist_ok=True)
with tarfile.open(WORK / "results.tar", "w") as tf:
    tf.add(RESULTS, arcname="results")
shutil.rmtree(RESULTS)
n_files = sum(1 for p in WORK.rglob("*") if p.is_file())
print(f"results.tar: {(WORK / 'results.tar').stat().st_size / 2**20:.0f} MB | số file output: {n_files}")
print(subprocess.run(["du", "-sh", str(WORK)], capture_output=True, text=True).stdout)
