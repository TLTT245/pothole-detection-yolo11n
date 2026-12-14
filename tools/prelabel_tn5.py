"""TN5 – gán nhãn bán tự động cho ảnh crawl (thay cho Roboflow khi cần):

  1. python -m tools.prelabel_tn5 propose   → mô hình TN4-1 đề xuất hộp (conf ≥ 0.05) → data/tn5_raw/web/proposals.json
                                              + tờ duyệt 2×2 (hộp đánh số, thước 0–1 ở mép) → data/tn5_raw/web/review_sheets/
  2. Người duyệt ghi quyết định vào data/tn5_raw/web/label_decisions.json:
        {"tn5w_0001.jpg": {"keep": [0, 2], "add": [[x1, y1, x2, y2]], "note": "..."},   # toạ độ chuẩn hoá 0–1
         "tn5w_0002.jpg": {"null": true},          # ảnh không có ổ gà (Mark Null)
         "tn5w_0003.jpg": {"drop": "lý do"}}       # bỏ ảnh (mơ hồ, logo che, không phải mặt đường…)
  3. python -m tools.prelabel_tn5 apply     → data/tn5_export/web/train/{images,labels} (định dạng YOLO11) + gallery
     rồi python -m tools.build_tn5_data như quy trình Roboflow.

Hộp "keep" lấy nguyên toạ độ mô hình; hộp "add" là toạ độ người duyệt ước lượng (kém chính xác hơn) – ghi rõ trong khóa luận
rằng nhãn ảnh web được gán bán tự động và chỉ dùng để HUẤN LUYỆN.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "tn5_raw" / "web"
PROP = RAW / "proposals.json"
DEC = RAW / "label_decisions.json"
EXPORT = ROOT / "data" / "tn5_export" / "web" / "train"
WEIGHTS = ROOT / "models" / "yolo11n_TN4_1_s2026.pt"


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def propose(conf=0.05, per_sheet=4, cell_w=760):
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    imgs = sorted((RAW / "images").glob("*.jpg"))
    props = {}
    for p in imgs:
        r = model.predict(str(p), imgsz=640, conf=conf, iou=0.6, device="cpu", verbose=False)[0]
        boxes = []
        for b, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist()):
            boxes.append({"id": len(boxes), "xyxyn": [round(v, 4) for v in b], "conf": round(c, 3)})
        props[p.name] = boxes
    PROP.write_text(json.dumps(props, indent=1), encoding="utf-8")
    render_sheets(props, RAW / "review_sheets", per_sheet, cell_w)
    print(f"{len(imgs)} ảnh, {sum(len(v) for v in props.values())} hộp đề xuất -> {PROP}")


def draw_cell(path: Path, boxes, cell_w, title, final=False):
    im = Image.open(path).convert("RGB")
    s = cell_w / im.width
    im = im.resize((cell_w, round(im.height * s)))
    m = 26                                         # lề cho thước toạ độ
    cv = Image.new("RGB", (cell_w + 2 * m, im.height + 2 * m + 22), "white")
    cv.paste(im, (m, m + 22))
    d = ImageDraw.Draw(cv)
    d.text((m, 2), title, fill="black", font=font(18))
    f = font(13)
    for k in range(11):                            # thước 0..1 trên 4 cạnh
        x = m + k * cell_w / 10; y = m + 22 + k * im.height / 10
        d.line([(x, m + 22 - 6), (x, m + 22)], fill="black"); d.line([(x, m + 22 + im.height), (x, m + 28 + im.height)], fill="black")
        d.line([(m - 6, y), (m, y)], fill="black"); d.line([(m + cell_w, y), (m + cell_w + 6, y)], fill="black")
        d.text((x - 6, m + 30 + im.height), f"{k}", fill="black", font=f)
        d.text((2, y - 7), f"{k}", fill="black", font=f)
    for b in boxes:
        x1, y1, x2, y2 = b["xyxyn"]
        X1, Y1, X2, Y2 = m + x1 * cell_w, m + 22 + y1 * im.height, m + x2 * cell_w, m + 22 + y2 * im.height
        col = (0, 220, 0) if final else ((0, 230, 0) if b["conf"] >= 0.5 else (255, 200, 0) if b["conf"] >= 0.25 else (255, 60, 255))
        d.rectangle([X1, Y1, X2, Y2], outline=col, width=3)
        lab = b.get("label") or f"{b['id']}:{b['conf']:.2f}"
        d.rectangle([X1, max(m + 22, Y1 - 18), X1 + 9 * len(lab) + 4, max(m + 22, Y1 - 18) + 18], fill=col)
        d.text((X1 + 2, max(m + 22, Y1 - 18)), lab, fill="black", font=font(15))
    return cv


def render_sheets(items: dict, out: Path, per_sheet=4, cell_w=760, final=False, titles=None):
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    names = sorted(items)
    cols = 2
    for i in range(0, len(names), per_sheet):
        cells = [draw_cell(RAW / "images" / n, items[n], cell_w, (titles or {}).get(n, n), final) for n in names[i:i + per_sheet]]
        rows = [cells[j:j + cols] for j in range(0, len(cells), cols)]
        W = max(sum(c.width for c in r) for r in rows); H = sum(max(c.height for c in r) for r in rows)
        sheet = Image.new("RGB", (W, H), (200, 200, 200)); y = 0
        for r in rows:
            x = 0
            for c in r:
                sheet.paste(c, (x, y)); x += c.width
            y += max(c.height for c in r)
        sheet.save(out / f"sheet_{i // per_sheet + 1:02d}.jpg", quality=88)
    print(f"tờ duyệt -> {out} ({(len(names) + per_sheet - 1) // per_sheet} tờ)")


def apply():
    props = json.loads(PROP.read_text(encoding="utf-8"))
    dec = json.loads(DEC.read_text(encoding="utf-8"))
    missing = sorted(set(props) - set(dec))
    if missing:
        sys.exit(f"Chưa có quyết định cho {len(missing)} ảnh: {missing[:10]}")
    shutil.rmtree(EXPORT.parent, ignore_errors=True)
    (EXPORT / "images").mkdir(parents=True); (EXPORT / "labels").mkdir(parents=True)
    final, stats = {}, {"pos_images": 0, "null_images": 0, "dropped": 0, "boxes_model": 0, "boxes_added": 0}
    for name, dd in sorted(dec.items()):
        if "drop" in dd:
            stats["dropped"] += 1; continue
        boxes = []
        if not dd.get("null"):
            byid = {b["id"]: b for b in props[name]}
            for k in dd.get("keep", []):
                boxes.append({"xyxyn": byid[k]["xyxyn"], "label": f"m{k}", "conf": 1}); stats["boxes_model"] += 1
            for j, b in enumerate(dd.get("add", [])):
                x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in b)
                assert x2 > x1 and y2 > y1, f"{name}: hộp add sai {b}"
                boxes.append({"xyxyn": [x1, y1, x2, y2], "label": f"a{j}", "conf": 1}); stats["boxes_added"] += 1
            assert boxes, f"{name}: không null nhưng không có hộp"
        stats["pos_images" if boxes else "null_images"] += 1
        shutil.copy2(RAW / "images" / name, EXPORT / "images" / name)
        lines = [f"0 {(b['xyxyn'][0] + b['xyxyn'][2]) / 2:.6f} {(b['xyxyn'][1] + b['xyxyn'][3]) / 2:.6f} "
                 f"{b['xyxyn'][2] - b['xyxyn'][0]:.6f} {b['xyxyn'][3] - b['xyxyn'][1]:.6f}" for b in boxes]
        (EXPORT / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
        final[name] = boxes
    (EXPORT.parent / "data.yaml").write_text("train: train/images\nval: train/images\nnc: 1\nnames: ['pothole']\n", encoding="utf-8")
    titles = {n: f"{n}  {'NULL' if not b else str(len(b)) + ' hộp'}  {dec[n].get('note', '')}"[:80] for n, b in final.items()}
    render_sheets(final, RAW / "final_sheets", final=True, titles=titles)
    (RAW / "label_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False), "->", EXPORT)


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["propose", "apply", "sheets"])
    ap.add_argument("--conf", type=float, default=0.05)
    a = ap.parse_args()
    if a.cmd == "propose":
        propose(a.conf)
    elif a.cmd == "sheets":
        render_sheets(json.loads(PROP.read_text(encoding="utf-8")), RAW / "review_sheets")
    else:
        apply()
