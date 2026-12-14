# %% [markdown]
# # 03 – Đánh giá trên tập kiểm thử Huế độc lập + tổng hợp bảng cho bài báo
#
# Chỉ chạy notebook này **sau khi** mọi cấu hình đã được huấn luyện xong và các lựa chọn (mô hình, tỷ lệ)
# đã được chốt trên tập validation. Tập test chỉ được dùng **một lần** để báo cáo; không quay lại chỉnh cấu hình.
#
# **Cài đặt**: GPU T4 (hoặc CPU – chậm hơn, ~1 phút/mô hình), Internet = On.
# **Input**: `pothole-code`, output notebook **01** (registry/plan), output của **mọi version 02**,
# (tùy chọn) dataset tập test bên ngoài.

# %%
TEST_DIR = None          # None = dùng tập test Huế 80 ảnh tách sẵn ở notebook 01 (exp_data/hue_test).
                         # Chỉ đặt đường dẫn nếu muốn đánh giá thêm một tập test bên ngoài (sẽ kiểm tra rò rỉ).
ULTRALYTICS = "8.4.178"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)

# %%
import glob, json, os, shutil
from pathlib import Path
CODE_SRC = Path(sorted(glob.glob("/kaggle/input/**/data_tools/common.py", recursive=True))[0]).parent.parent
PREP = Path(sorted(glob.glob("/kaggle/input/**/exp_data.tar", recursive=True))[0]).parent  # output notebook 01
WORK = Path("/kaggle/working")
CODE, RESULTS = WORK / "code", WORK / "results"
if CODE.exists():
    shutil.rmtree(CODE)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns("*.ipynb", "__pycache__"))
os.chdir(CODE)
sys.path.insert(0, str(CODE))
for sub in ("registry", "plan"):
    shutil.rmtree(WORK / sub, ignore_errors=True)
    shutil.copytree(PREP / sub, WORK / sub)
shutil.copy(WORK / "plan" / "train.yaml", CODE / "configs" / "train.yaml")
print("TEST_DIR =", TEST_DIR or "(tập test Huế tách theo nhóm từ notebook 01)")
import tarfile
prev = []
for i, t in enumerate(sorted(glob.glob("/kaggle/input/**/results.tar", recursive=True))):
    d = WORK / "_prev" / str(i)
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(t) as tf:
        tf.extractall(d)
    prev.append(str(d / "results"))
assert prev, "Chưa gắn output của notebook 02 (results.tar)"
subprocess.run([sys.executable, "-m", "src.run_queue", "import", "--results", str(RESULTS), "--previous", *prev], check=True)
PLAN = WORK / "plan" / "plan.json"
subprocess.run([sys.executable, "-m", "src.run_queue", "status", "--plan", str(PLAN), "--results", str(RESULTS)], check=True)

# %% [markdown]
# ## Bước 1 – Chuẩn bị tập test
# Mặc định: 80 ảnh Huế (56 có ổ gà, 24 không) tách theo nhóm ở notebook 01 – không nhóm, ảnh trùng hay gần trùng nào
# với train/valid (đã kiểm tra bằng assertion). Nếu đặt TEST_DIR: tập ngoài được audit + kiểm tra rò rỉ, ảnh trùng bị loại.

# %%
if TEST_DIR is None:
    with tarfile.open(PREP / "exp_data.tar") as tf:   # chỉ lấy tập test
        tf.extractall(WORK, members=[m for m in tf.getmembers() if m.name.startswith("exp_data/hue_test")])
    TEST_PREP = WORK / "exp_data" / "hue_test"
    import yaml as _y
    d = _y.safe_load(open(TEST_PREP / "data.yaml")); d["path"] = TEST_PREP.as_posix()
    _y.safe_dump(d, open(TEST_PREP / "data.yaml", "w"), sort_keys=False)
    rep = {k: v for k, v in json.loads((TEST_PREP / "test_set.json").read_text()).items() if k != "image_ids"}
else:
    from data_tools.leakage_check import check_and_prepare
    TEST_PREP = WORK / "hue_test_external"
    rep = check_and_prepare(WORK / "registry", TEST_DIR, TEST_PREP)
    print((TEST_PREP / "test_leakage_report.md").read_text()[:4000])
print({k: v for k, v in rep.items() if k not in ("leaks", "audit")})

# %% [markdown]
# ## Bước 2 – Đánh giá mọi mô hình đã huấn luyện trên tập test (conf cố định từ configs/train.yaml)

# %%
import yaml, torch
from src.evaluate import evaluate
from data_tools.common import write_json
cfg = yaml.safe_load(open(CODE / "configs" / "train.yaml"))
ev = cfg["eval"]
device = 0 if torch.cuda.is_available() else "cpu"
done = [p.parent for p in sorted((RESULTS / "runs").glob("*/run.json"))
        if json.loads(p.read_text())["status"] == "done"]
for i, rd in enumerate(done, 1):
    out = rd / "eval_test.json"
    if out.exists():
        continue
    res = evaluate(rd / "weights" / "best.pt", TEST_PREP / "data.yaml", "test", imgsz=cfg["train"]["imgsz"],
                   device=device, conf_fixed=ev["conf_fixed"], iou_match=ev["iou_match"], nms_iou=ev["nms_iou"],
                   batch=ev["batch"], plots_dir=rd / "test_plots")
    res["test_report"] = {k: v for k, v in rep.items() if k not in ("leaks", "audit")}
    write_json(out, res)
    fc = res["fixed_conf"]
    print(f"[{i}/{len(done)}] {rd.name}: mAP50={res['ultralytics']['map50']:.3f} P={fc['precision']:.3f} "
          f"R={fc['recall']:.3f} F1={fc['f1']:.3f}")

# %% [markdown]
# ## Bước 3 – Bảng và hình cho bài báo
# `results/summary/paper_tables.md` chứa Bảng 2, 4–7 (validation và test, trung bình ± độ lệch chuẩn),
# `results/summary/plots/` chứa biểu đồ cột và đường huấn luyện, `run_status.csv` liệt kê run thành công/thất bại.

# %%
subprocess.run([sys.executable, "-m", "src.summarize", "--plan", str(PLAN), "--results", str(RESULTS),
                "--table2", str(WORK / "plan" / "table2_counts.csv")], check=True)
shutil.copytree(TEST_PREP, RESULTS / "summary" / "test_set_report",
                ignore=shutil.ignore_patterns("images", "labels", "*.cache"), dirs_exist_ok=True)
shutil.make_archive(str(WORK / "paper_results"), "zip", RESULTS / "summary")
for d in (CODE, WORK / "_prev", WORK / "exp_data"):
    shutil.rmtree(d, ignore_errors=True)
shutil.copytree(RESULTS / "summary", WORK / "summary", dirs_exist_ok=True)
with tarfile.open(WORK / "results.tar", "w") as tf:   # run + eval_test.json, giữ dưới 500 file output
    tf.add(RESULTS, arcname="results")
shutil.rmtree(RESULTS)
print("số file output:", sum(1 for p in WORK.rglob("*") if p.is_file()))
print("Tải về: /kaggle/working/paper_results.zip")
