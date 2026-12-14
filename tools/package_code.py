"""Zip the code for upload as the Kaggle dataset 'pothole-code' (no data, no results, no weights).

    python tools/package_code.py            -> dist/pothole-code.zip
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["configs", "data_tools", "src", "kaggle", "tools", "README.md", "PROJECT_CONTEXT.md"]
SKIP_SUFFIX = {".pyc", ".pt", ".jpg", ".png"}

out = ROOT / "dist" / "pothole-code.zip"
out.parent.mkdir(exist_ok=True)
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        p = ROOT / item
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        for f in files:
            if f.suffix in SKIP_SUFFIX or "__pycache__" in f.parts:
                continue
            z.write(f, Path("pothole-code") / f.relative_to(ROOT))
            n += 1
print(f"{out}  ({n} files, {out.stat().st_size / 1024:.0f} KB)")
