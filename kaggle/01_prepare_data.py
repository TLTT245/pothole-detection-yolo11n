# %% [markdown]
# # 01 – Kiểm tra dữ liệu, chia tập và dựng dữ liệu thí nghiệm (CPU, không tốn quota GPU)
#
# **Mục đích**: audit 2 nguồn dữ liệu, gom nhóm ảnh, chia *train/valid = 70:30 theo nhóm*, kiểm tra rò rỉ,
# tính kế hoạch thí nghiệm (Bảng 2) và dựng sẵn mọi bộ dữ liệu huấn luyện (kể cả ảnh tăng cường).
#
# **Cài đặt notebook**: Accelerator = **None (CPU)**, Internet = **On** (tải trọng số ResNet18 để gom nhóm ảnh Huế;
# nếu tắt Internet, code tự chuyển sang đặc trưng màu sắc đơn giản và ghi lại điều đó).
#
# **Input cần gắn (Add Input)**:
# 1. Dataset mã nguồn `pothole-code` (zip của thư mục Rebuild-Project)
# 2. `hue-clean` (448 ảnh Huế đã chuẩn hóa bằng normalize_dataset.py)
# 3. `pothole-public-clean` (1.285 ảnh công khai đã chuẩn hóa)
#
# Tập test Huế (80 ảnh) được tách ngay trong notebook này **theo nhóm, trước khi chia train/valid**.
#
# **Output** (`/kaggle/working`): `registry/` (manifest + báo cáo), `plan/` (plan.json, table2_counts.csv),
# `exp_data.tar` (các bộ dữ liệu đã dựng, đóng gói 1 file vì Kaggle chỉ lưu tối đa ~500 file output). Sau khi chạy xong: **Save Version → Save & Run All**, rồi gắn output
# của version đó làm input cho notebook 02.

# %%
# ===== CẤU HÌNH: sửa 2 dòng dưới nếu tự động tìm sai =====
HUE_DIR = None      # ví dụ "/kaggle/input/hue-clean/hue_clean"
PUBLIC_DIR = None   # ví dụ "/kaggle/input/pothole-public-clean/public_clean"
HUE_TEST = (56, 24) # tập test Huế tách theo nhóm: 56 ảnh có ổ gà + 24 ảnh không có ổ gà

import glob, os, shutil, sys, time
from pathlib import Path

def find_code():
    hits = glob.glob("/kaggle/input/**/data_tools/common.py", recursive=True)
    assert hits, "Không thấy mã nguồn: hãy gắn dataset pothole-code"
    return Path(hits[0]).parent.parent

def yolo_roots():
    """Thư mục gốc của mọi dataset YOLO (thư mục chứa train/valid/test hoặc images/)."""
    roots = set()
    for d in glob.glob("/kaggle/input/**/images", recursive=True):
        p = Path(d).parent
        roots.add(p.parent if p.name in ("train", "valid", "val", "test") else p)
    return sorted(roots)

CODE_SRC = find_code()
print("code:", CODE_SRC)
print("Các dataset YOLO tìm thấy:")
for r in yolo_roots():
    print("  ", r, "->", sum(1 for _ in r.rglob("images/*")), "ảnh")
if HUE_DIR is None:
    c = [r for r in yolo_roots() if "hue" in str(r).lower()]
    assert len(c) == 1, f"Không xác định được thư mục Huế, hãy đặt HUE_DIR. Ứng viên: {c}"
    HUE_DIR = str(c[0])
if PUBLIC_DIR is None:
    c = [r for r in yolo_roots() if "hue" not in str(r).lower() and "test" not in str(r).lower()]
    assert len(c) == 1, f"Không xác định được thư mục công khai, hãy đặt PUBLIC_DIR. Ứng viên: {c}"
    PUBLIC_DIR = str(c[0])
print("HUE_DIR    =", HUE_DIR)
print("PUBLIC_DIR =", PUBLIC_DIR)

# %%
# Chép mã nguồn sang thư mục làm việc (input là read-only) và ghi lại phiên bản môi trường
WORK = Path("/kaggle/working")
CODE = WORK / "code"
if CODE.exists():
    shutil.rmtree(CODE)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
os.chdir(CODE)
sys.path.insert(0, str(CODE))
import numpy, PIL, platform
print("python", platform.python_version(), "| numpy", numpy.__version__, "| Pillow", PIL.__version__)

# %% [markdown]
# ## Bước 1 – Registry: audit, gom nhóm, tách test 80 ảnh, chia 70:30 theo nhóm, kiểm tra rò rỉ
# **Kết quả mong đợi**: `hue/test` = 80 ảnh (24 ảnh nền), dòng `Leakage assertions: passed` (không nhóm/ảnh trùng nào
# nằm ở hai trong ba tập train / valid / test).
# **Nếu lỗi**: `looks_augmented` = True → bạn đã tải bản có tăng cường, hãy export lại bản không tăng cường;
# lỗi assertion → gửi lại file `registry/registry_report.json`.

# %%
from data_tools.build_registry import build, report_markdown
t0 = time.time()
records, report = build(HUE_DIR, PUBLIC_DIR, WORK / "registry", val_frac=0.30, split_seed=2026, hue_test=HUE_TEST)
print(report_markdown(report))
print(f"({time.time() - t0:.0f}s)")

# %%
# Báo cáo audit từng nguồn (ảnh lỗi, nhãn sai, trùng lặp, ảnh nền, kích thước hộp)
for name in ("hue", "public"):
    print((WORK / "registry" / "audit" / f"audit_{name}.md").read_text(encoding="utf-8")[:3000])
    print("-" * 80)

# %% [markdown]
# ## Bước 2 – Kế hoạch thí nghiệm (Bảng 2 mới)
# Số ảnh tính theo **ảnh gốc**; cột `train_after_aug` = số ảnh train sau tăng cường offline.
# **Kiểm tra**: TN1/TN2/TN3 và 4 tỷ lệ có cùng `train_orig_total`; `val_capped` nên là False.

# %%
import yaml, json
from data_tools.common import read_csv, write_csv, write_json
from data_tools.make_experiment_data import make_plan, table2_rows
manifest = read_csv(WORK / "registry" / "manifest.csv")
exp = yaml.safe_load(open(CODE / "configs" / "experiments.yaml", encoding="utf-8"))
plan = make_plan(manifest, exp)
write_json(WORK / "plan" / "plan.json", plan)
rows = table2_rows(plan, manifest)
write_csv(WORK / "plan" / "table2_counts.csv", rows)
shutil.copy(CODE / "configs" / "experiments.yaml", WORK / "plan" / "experiments.yaml")
shutil.copy(CODE / "configs" / "train.yaml", WORK / "plan" / "train.yaml")
import pandas as pd
display(pd.DataFrame(rows))
print("Pools:", plan["pools"], "| sizes:", plan["sizes"])
print(len(plan["runs"]), "lần huấn luyện riêng biệt")

# %% [markdown]
# ## Bước 3 – Dựng các bộ dữ liệu (song song 4 CPU)
# Mỗi `data_id` (ví dụ `P0140_H0140` = 140 ảnh công khai + 140 ảnh Huế) được dựng một lần, gồm ảnh gốc
# đã thu nhỏ cạnh dài 640, ảnh tăng cường (chỉ train) và tập valid (không tăng cường).
# **Kiểm tra**: `train_originals` khớp kế hoạch; `train_images_total = train_originals × 3`.

# %%
from concurrent.futures import ProcessPoolExecutor
from data_tools.make_experiment_data import build_dataset, build_decision_val, build_hue_test
roots = {"hue": HUE_DIR, "public": PUBLIC_DIR}
EXP = WORK / "exp_data"

def _build(item):
    did, spec = item
    c = build_dataset(did, spec, manifest, roots, EXP, plan["data_seed"], plan["augmentation"])
    return did, {k: v for k, v in c.items() if not k.endswith("_ids") and k != "spec"}

t0 = time.time()
with ProcessPoolExecutor(max_workers=4) as ex:
    built = dict(ex.map(_build, plan["datasets"].items()))
build_decision_val(manifest, roots, EXP)
print("hue test:", build_hue_test(manifest, roots, EXP), json.loads((EXP / 'hue_test' / 'test_set.json').read_text())['images'], 'ảnh')
display(pd.DataFrame(built).T)
print(f"({time.time() - t0:.0f}s)")

# %%
# Kiểm tra cuối: không ảnh gốc nào vừa ở train vừa ở valid trong bất kỳ bộ nào; decision-val = toàn bộ Huế pool_val
dec = {r["image_id"] for r in manifest if r["source"] == "hue" and r["role"] == "pool_val"}
for did in plan["datasets"]:
    c = json.loads((EXP / did / "counts.json").read_text())
    tr, va = set(c["train_image_ids"]), set(c["val_image_ids"])
    assert not tr & va, did
    assert not tr & dec, f"{did}: ảnh train nằm trong decision-val"
test_ids = {r["image_id"] for r in manifest if r["role"] == "test"}
for did in plan["datasets"]:
    c = json.loads((EXP / did / "counts.json").read_text())
    assert not (set(c["train_image_ids"]) | set(c["val_image_ids"])) & test_ids, f"{did}: ảnh test lọt vào train/valid"
assert not dec & test_ids
n_dec = len(list((EXP / "hue_val_decision" / "val" / "images").glob("*.jpg")))
assert n_dec == len(dec)
print(f"OK – không rò rỉ train/valid/test; decision-val Huế = {n_dec} ảnh gốc; test Huế = {len(test_ids)} ảnh")
shutil.rmtree(CODE)  # không cần lưu bản sao mã nguồn trong output

# %% [markdown]
# ## Bước 4 – Đóng gói output (Kaggle chỉ lưu tối đa ~500 file output; exp_data có hàng nghìn file)
# **Kết quả mong đợi**: output chỉ còn `registry/`, `plan/`, `exp_data.tar` và dòng `số file output: ...` < 500.

# %%
import tarfile
with tarfile.open(WORK / "exp_data.tar", "w") as tf:   # không nén: ảnh JPEG đã nén sẵn
    tf.add(EXP, arcname="exp_data")
shutil.rmtree(EXP)
n_files = sum(1 for p in WORK.rglob("*") if p.is_file())
print(f"exp_data.tar: {(WORK / 'exp_data.tar').stat().st_size / 2**20:.0f} MB | số file output: {n_files}")
assert n_files < 450, "quá nhiều file output"
