"""Tạo trang HTML để gắn nhãn ĐIỀU KIỆN cho từng ảnh (ướt, vũng nước, ổ gà đọng nước, nhòe, tối, ảnh báo chí).

    python -m tools.condition_sheet --root data/hue_clean --out data/conditions_hue.html [--existing data/conditions.csv]

Mở file HTML bằng trình duyệt -> tích các ô cho từng ảnh (hộp đỏ = nhãn ổ gà) -> bấm "Tải conditions.csv" -> lưu
thành data/conditions.csv. Ảnh không tích ô nào = "khô, rõ". Có thể tạo nhiều trang (Huế cũ, ảnh thực địa, ảnh nước)
rồi gộp CSV (cột key = tên file không đuôi, phải duy nhất). --existing nạp lại nhãn đã gắn để sửa tiếp.

Gắn nhãn theo NỘI DUNG ẢNH, trước khi xem kết quả mô hình trên ảnh đó.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_tools.common import parse_label_file, read_csv  # noqa: E402

TAGS = [("wet", "Ướt"), ("puddle", "Vũng nước"), ("water_pothole", "Ổ gà đọng nước"), ("blur", "Nhòe/rung"),
        ("dark", "Tối"), ("web", "Ảnh báo/MXH")]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PAGE = """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Gắn nhãn điều kiện ảnh</title>
<style>
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f4f4f4;color:#222}
header{position:sticky;top:0;background:#fff;padding:10px 16px;border-bottom:1px solid #ccc;z-index:5;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button{padding:6px 12px;font-size:14px;cursor:pointer}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;padding:12px}
.card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:6px}
.card.tagged{border-color:#1a73e8;box-shadow:0 0 0 1px #1a73e8}
.wrap{position:relative;width:100%;line-height:0}
.wrap img{width:100%;height:auto;display:block}
.box{position:absolute;border:2px solid red;box-sizing:border-box}
.name{font-size:12px;margin:4px 0;color:#555}
label{font-size:13px;margin-right:8px;white-space:nowrap}
input[type=text]{width:100%;font-size:12px;box-sizing:border-box}
</style></head><body>
<header><b>__TITLE__</b><span id="stat"></span>
<button onclick="dl()">Tải conditions.csv</button>
<label><input type="checkbox" id="onlyTagged" onchange="filt()"> chỉ ảnh đã gắn</label>
<label><input type="checkbox" id="hideBoxes" onchange="document.body.classList.toggle('nobox')"> ẩn hộp</label>
<span style="font-size:12px;color:#666">Không tích ô nào = khô, rõ. Ổ gà đọng nước nên tích cả "Ướt" nếu mặt đường ướt.</span>
</header>
<style>.nobox .box{display:none}</style>
<div id="grid"></div>
<script>
const TAGS=__TAGS__; const DATA=__DATA__;
const grid=document.getElementById('grid');
function card(d,i){
  const c=document.createElement('div');c.className='card';c.id='c'+i;
  let boxes=d.boxes.map(b=>`<div class="box" style="left:${(b[0]-b[2]/2)*100}%;top:${(b[1]-b[3]/2)*100}%;width:${b[2]*100}%;height:${b[3]*100}%"></div>`).join('');
  let cbs=TAGS.map(t=>`<label><input type="checkbox" data-t="${t[0]}" ${d.tags.includes(t[0])?'checked':''} onchange="upd(${i})"> ${t[1]}</label>`).join('');
  c.innerHTML=`<div class="wrap"><img loading="lazy" src="${d.src}">${boxes}</div><div class="name">${d.key} · ${d.boxes.length} ổ gà</div>${cbs}<input type="text" placeholder="ghi chú" value="${d.note}" onchange="DATA[${i}].note=this.value">`;
  grid.appendChild(c); mark(i);
}
function upd(i){DATA[i].tags=[...document.querySelectorAll('#c'+i+' input[data-t]:checked')].map(x=>x.dataset.t);mark(i);stat();}
function mark(i){document.getElementById('c'+i).classList.toggle('tagged',DATA[i].tags.length>0);}
function stat(){document.getElementById('stat').textContent=`${DATA.length} ảnh · ${DATA.filter(d=>d.tags.length).length} đã gắn nhãn`;}
function filt(){const on=document.getElementById('onlyTagged').checked;DATA.forEach((d,i)=>document.getElementById('c'+i).style.display=(on&&!d.tags.length)?'none':'');}
function dl(){
  const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
  const csv='key,tags,note\\n'+DATA.map(d=>[d.key,d.tags.join(';'),d.note].map(q).join(',')).join('\\n')+'\\n';
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+csv],{type:'text/csv'}));
  a.download='conditions.csv';a.click();
}
DATA.forEach(card);stat();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="thư mục YOLO có images/ (và labels/ nếu có)")
    ap.add_argument("--out", required=True, help="file HTML")
    ap.add_argument("--existing", help="conditions.csv đã có (nạp lại nhãn)")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    old = {r["key"]: r for r in read_csv(a.existing)} if a.existing and Path(a.existing).exists() else {}
    data = []
    for p in sorted((root / "images").iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        boxes, _ = parse_label_file(root / "labels" / (p.stem + ".txt"))
        o = old.get(p.stem, {})
        data.append({"key": p.stem, "src": Path(os.path.relpath(p, out.parent)).as_posix(),
                     "boxes": [[round(v, 4) for v in b[1:]] for b in boxes],
                     "tags": [t for t in (o.get("tags") or "").split(";") if t], "note": html.escape(o.get("note", ""))})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(PAGE.replace("__TITLE__", html.escape(str(root)))
                   .replace("__TAGS__", json.dumps(TAGS, ensure_ascii=False))
                   .replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"{len(data)} ảnh -> {out} (mở bằng trình duyệt)")


if __name__ == "__main__":
    main()
