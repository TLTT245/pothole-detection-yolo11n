"""Tự động hoá Kaggle bằng CLI CHÍNH THỨC (`pip install kaggle`): tải dữ liệu lên, chạy notebook GPU T4×2, tải output về.

Đăng nhập 1 lần (mở trình duyệt, bấm Allow):      kaggle auth login
  (hoặc cách cũ: Kaggle → Settings → API → Create New Token → lưu C:\\Users\\<bạn>\\.kaggle\\kaggle.json)

Lệnh:
  python -m tools.kaggle_auto discover                 # liệt kê dataset/notebook của bạn, ghi configs/kaggle.yaml (đoán slug)
  python -m tools.kaggle_auto dataset code             # tạo/cập nhật dataset từ dist/pothole-code.zip
  python -m tools.kaggle_auto dataset tn5              # ... từ dist/tn5_newdata.zip
  python -m tools.kaggle_auto run 05                   # đẩy kaggle/05_cv.ipynb, chạy GPU, chờ xong, tải output về
  python -m tools.kaggle_auto run 06 --no-wait         # chỉ đẩy & chạy; sau đó: status 06 / fetch 06
  python -m tools.kaggle_auto status 05
  python -m tools.kaggle_auto fetch 05                 # tải output về kaggle_outputs/05/<thời điểm>/
  python -m tools.kaggle_auto resume 05                # phiên trước hết giờ: đưa results_*.tar thành dataset rồi chạy tiếp

Mọi slug nằm trong configs/kaggle.yaml – sửa tay nếu `discover` đoán sai. Không có mật khẩu/token nào được ghi ở đây.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "kaggle.yaml"
STAGE = ROOT / "dist" / "kaggle_stage"
OUT = ROOT / "kaggle_outputs"

# dataset logic name -> (file trong dist/, slug mặc định, tiêu đề)
DATASETS = {
    "code": ("pothole-code.zip", "pothole-code", "pothole-code"),
    "hue": ("hue_clean.zip", "hue-clean", "hue-clean"),
    "public": ("public_clean.zip", "pothole-public-clean", "pothole-public-clean"),
    "tn4": ("tn4_newdata.zip", "tn4-newdata", "tn4-newdata"),
    "tn5": ("tn5_newdata.zip", "tn5-newdata", "tn5-newdata"),
}
# notebook -> file, slug mặc định, input dataset, input là output của notebook khác, dataset "phiên trước"
NOTEBOOKS = {
    "01": {"file": "01_prepare_data.ipynb", "slug": "pothole-01-prepare-data", "datasets": ["code", "hue", "public"], "kernels": []},
    "02": {"file": "02_train_experiments.ipynb", "slug": "pothole-02-train-experiments", "datasets": ["code"], "kernels": ["01"]},
    "03": {"file": "03_evaluate_test.ipynb", "slug": "pothole-03-evaluate-test", "datasets": ["code"], "kernels": ["01", "02"]},
    "04": {"file": "04_tn4.ipynb", "slug": "pothole-04-tn4", "datasets": ["code", "tn4"], "kernels": ["01", "02"]},
    "05": {"file": "05_cv.ipynb", "slug": "pothole-05-cv", "datasets": ["code", "hue", "public"], "kernels": ["01"],
           "prev": "results_cv.tar"},
    "06": {"file": "06_tn5.ipynb", "slug": "pothole-06-tn5", "datasets": ["code", "tn4", "tn5"], "kernels": ["01", "04"],
           "prev": "results_tn5.tar"},
}
ACCELERATOR = "NvidiaTeslaT4"     # = GPU T4 x2


def kaggle(*args, check=True, capture=True) -> str:
    exe = shutil.which("kaggle")
    cmd = [exe, *args] if exe else [sys.executable, "-m", "kaggle.cli", *args]
    r = subprocess.run(cmd, capture_output=capture, text=True, encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        if "Authentication required" in out or "401" in out:
            sys.exit("Chưa đăng nhập Kaggle. Chạy:  kaggle auth login   (mở trình duyệt, bấm Allow) rồi chạy lại.")
        sys.exit(f"kaggle {' '.join(args)} lỗi:\n{out}")
    return out


def load_cfg() -> dict:
    if CFG.exists():
        return yaml.safe_load(CFG.read_text(encoding="utf-8")) or {}
    return {}


def save_cfg(cfg: dict):
    CFG.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def need_cfg() -> dict:
    cfg = load_cfg()
    if not cfg.get("username"):
        cfg = discover()
    return cfg


def _csv_rows(text: str) -> list[dict]:
    lines = [l for l in text.splitlines() if l and not l.startswith(("Warning", "Next Page"))]
    i = next((k for k, l in enumerate(lines) if l.startswith("ref")), None)
    return list(csv.DictReader(io.StringIO("\n".join(lines[i:])))) if i is not None else []


def discover() -> dict:
    ds = _csv_rows(kaggle("datasets", "list", "--mine", "--csv", "--page-size", "100"))
    ks = _csv_rows(kaggle("kernels", "list", "--mine", "--csv", "--page-size", "100"))
    refs = [r["ref"] for r in ds + ks if "/" in r.get("ref", "")]
    cfg = load_cfg()
    user = cfg.get("username") or (refs[0].split("/")[0] if refs else None)
    if not user:
        out = kaggle("config", "view", check=False)
        user = next((l.split(":", 1)[1].strip() for l in out.splitlines() if l.strip().startswith("- username")), None)
    if not user:
        sys.exit("Không xác định được username Kaggle – ghi tay `username:` vào configs/kaggle.yaml")
    cfg["username"] = user
    cfg.setdefault("datasets", {}); cfg.setdefault("kernels", {})
    dslugs = [r["ref"].split("/", 1)[1] for r in ds]
    kslugs = [r["ref"].split("/", 1)[1] for r in ks]      # mới nhất trước
    # nhận diện THEO NỘI DUNG (slug notebook trên Kaggle thường là tên ngẫu nhiên kiểu notebook2ce03c79bd)
    dsig = {"code": ["pothole-code/"], "hue": ["hue_clean/"], "public": ["public_clean/"],
            "tn4": ["tn4_newdata/"], "tn5": ["tn5_newdata/"]}
    for slug in dslugs:
        files = kaggle("datasets", "files", f"{user}/{slug}", "--page-size", "5", check=False)
        for k, sig in dsig.items():
            if k not in cfg["datasets"] and any(x in files for x in sig):
                cfg["datasets"][k] = slug; print(f"  dataset {k:7s} = {slug}")
    ksig = {"06": ["results_tn5.tar"], "05": ["results_cv.tar"], "04": ["results_tn4.tar"],
            "02": ["results.tar"], "01": ["exp_data.tar"]}      # 01: có exp_data.tar nhưng KHÔNG có results*.tar
    for slug in kslugs:
        listing = kaggle("kernels", "files", f"{user}/{slug}", "--csv", check=False).splitlines()
        names = {r.get("name", "") for r in csv.DictReader(io.StringIO("\n".join(l for l in listing if "," in l)))}
        for k, sig in ksig.items():
            if any(x in names for x in sig):
                if k == "01" and any(n.startswith("results") for n in names):
                    continue
                if k not in cfg["kernels"]:
                    cfg["kernels"][k] = slug; print(f"  notebook {k} = {slug}  ({', '.join(sorted(names & set(sig)))})")
                break
    for k, (_, default, _) in DATASETS.items():
        cfg["datasets"].setdefault(k, default)
    for k, nb in NOTEBOOKS.items():
        cfg["kernels"].setdefault(k, nb["slug"])
    save_cfg(cfg)
    print(f"username: {user}")
    print("Dataset của bạn:", dslugs or "(không có)")
    print("Notebook của bạn:", kslugs or "(không có)")
    print(f"Đã ghi {CFG.relative_to(ROOT)} – KIỂM TRA slug notebook 01/02/04 (output của chúng là input của 05/06):")
    print(yaml.safe_dump({"datasets": cfg["datasets"], "kernels": cfg["kernels"]}, sort_keys=False))
    return cfg


def dataset_exists(user: str, slug: str) -> bool:
    out = kaggle("datasets", "status", f"{user}/{slug}", check=False)
    return "ready" in out.lower() or "pending" in out.lower()


def upload_dataset(key: str, src: Path | None = None, note: str = "cập nhật tự động"):
    cfg = need_cfg()
    user = cfg["username"]
    fname, default, title = DATASETS.get(key, (None, key, key))
    slug = cfg["datasets"].get(key, default)
    src = Path(src) if src else ROOT / "dist" / fname
    assert src.exists(), f"không thấy {src}"
    d = STAGE / "datasets" / slug
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    if src.is_dir():
        shutil.copytree(src, d / src.name)
    elif src.suffix.lower() == ".zip":          # giải nén → thư mục, CLI tải lên dạng --dir-mode zip (Kaggle giữ cấu trúc)
        import zipfile
        with zipfile.ZipFile(src) as zf:
            zf.extractall(d)
    else:
        shutil.copy2(src, d / src.name)
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    if dataset_exists(user, slug):
        print(f"cập nhật dataset {user}/{slug} ← {src.name}")
        print(kaggle("datasets", "version", "-p", str(d), "-m", note, "-r", "zip"))
    else:
        print(f"tạo dataset RIÊNG TƯ {user}/{slug} ← {src.name}")
        print(kaggle("datasets", "create", "-p", str(d), "-r", "zip"))
    for _ in range(60):                       # chờ Kaggle xử lý xong để notebook thấy bản mới
        st = kaggle("datasets", "status", f"{user}/{slug}", check=False).lower()
        if "ready" in st:
            print("dataset sẵn sàng"); return f"{user}/{slug}"
        time.sleep(20)
    print("cảnh báo: dataset chưa 'ready' sau 20 phút, vẫn tiếp tục")
    return f"{user}/{slug}"


def push(nb: str, extra_datasets: list[str] | None = None, no_run=False):
    cfg = need_cfg(); user = cfg["username"]; spec = NOTEBOOKS[nb]
    slug = cfg["kernels"].get(nb, spec["slug"])
    d = STAGE / "kernels" / slug
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    shutil.copy2(ROOT / "kaggle" / spec["file"], d / spec["file"])
    dsrc = [f"{user}/{cfg['datasets'].get(k, DATASETS[k][1])}" for k in spec["datasets"]] + (extra_datasets or [])
    ksrc = [f"{user}/{cfg['kernels'].get(k, NOTEBOOKS[k]['slug'])}" for k in spec["kernels"]]
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": spec["file"], "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "dataset_sources": dsrc, "kernel_sources": ksrc,
            "competition_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"đẩy notebook {user}/{slug}\n  dataset: {dsrc}\n  output notebook: {ksrc}")
    args = ["kernels", "push", "-p", str(d)] + (["--no-run"] if no_run else ["--accelerator", ACCELERATOR])
    print(kaggle(*args))
    return f"{user}/{slug}"


def status(nb: str) -> str:
    cfg = need_cfg()
    ref = f"{cfg['username']}/{cfg['kernels'].get(nb, NOTEBOOKS[nb]['slug'])}"
    out = kaggle("kernels", "status", ref, check=False).strip()
    low = out.lower()
    for s in ("complete", "error", "cancel", "running", "queued"):
        if s in low:
            return s
    return out


def wait(nb: str, poll=300, max_hours=12.5):
    t0 = time.time()
    while time.time() - t0 < max_hours * 3600:
        s = status(nb)
        print(f"[{time.strftime('%H:%M')}] {nb}: {s}", flush=True)
        if s in ("complete", "error", "cancel"):
            return s
        time.sleep(poll)
    return "timeout"


def fetch(nb: str) -> Path:
    cfg = need_cfg()
    ref = f"{cfg['username']}/{cfg['kernels'].get(nb, NOTEBOOKS[nb]['slug'])}"
    dst = OUT / nb / time.strftime("%Y%m%d_%H%M")
    dst.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", ref, "-p", str(dst), "-o"))
    files = sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file())
    print(f"đã tải {len(files)} file vào {dst.relative_to(ROOT)}: {files[:12]}{' …' if len(files) > 12 else ''}")
    for md in dst.glob("summary*.md"):
        print("\n" + md.read_text(encoding="utf-8")[:4000])
    return dst


def resume(nb: str):
    """Phiên trước hết giờ: lấy results_*.tar từ output gần nhất → dataset '<slug>-prev' → chạy lại (notebook tự bỏ qua run đã xong)."""
    spec = NOTEBOOKS[nb]; assert spec.get("prev"), f"notebook {nb} không hỗ trợ chạy tiếp"
    last = sorted((OUT / nb).glob("*/" + spec["prev"])) if (OUT / nb).exists() else []
    if not last:
        last = sorted(fetch(nb).glob(spec["prev"]))
    assert last, f"output chưa có {spec['prev']}"
    cfg = need_cfg()
    key = f"{nb}_prev"; cfg["datasets"].setdefault(key, f"{cfg['kernels'].get(nb, spec['slug'])}-prev"); save_cfg(cfg)
    DATASETS[key] = (None, cfg["datasets"][key], cfg["datasets"][key])
    ref = upload_dataset(key, last[-1], note="kết quả phiên trước")
    return run(nb, extra=[ref])


def run(nb: str, extra=None, no_wait=False, upload_code=True):
    if upload_code:
        subprocess.run([sys.executable, str(ROOT / "tools" / "package_code.py")], check=True, cwd=ROOT)
        upload_dataset("code", note=f"code cho notebook {nb}")
    push(nb, extra)
    if no_wait:
        print(f"đang chạy trên Kaggle. Xem: python -m tools.kaggle_auto status {nb}  |  tải: fetch {nb}")
        return None
    time.sleep(60)
    s = wait(nb)
    dst = fetch(nb)
    if s != "complete":
        print(f"CẢNH BÁO: notebook kết thúc với trạng thái '{s}' – xem log trong {dst} hoặc trên web Kaggle.")
    return dst


def main():
    for st in (sys.stdout, sys.stderr):       # console Windows cp1252 không in được tiếng Việt
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    p = sub.add_parser("dataset"); p.add_argument("key", help="code | hue | public | tn4 | tn5"); p.add_argument("--src")
    for name in ("run", "push", "status", "wait", "fetch", "resume"):
        p = sub.add_parser(name); p.add_argument("nb", choices=sorted(NOTEBOOKS))
        if name == "run":
            p.add_argument("--no-wait", action="store_true"); p.add_argument("--no-upload-code", action="store_true")
        if name == "push":
            p.add_argument("--no-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "discover":
        discover()
    elif a.cmd == "dataset":
        upload_dataset(a.key, a.src)
    elif a.cmd == "run":
        run(a.nb, no_wait=a.no_wait, upload_code=not a.no_upload_code)
    elif a.cmd == "push":
        push(a.nb, no_run=a.no_run)
    elif a.cmd == "status":
        print(status(a.nb))
    elif a.cmd == "wait":
        print(wait(a.nb))
    elif a.cmd == "fetch":
        fetch(a.nb)
    elif a.cmd == "resume":
        resume(a.nb)


if __name__ == "__main__":
    main()
