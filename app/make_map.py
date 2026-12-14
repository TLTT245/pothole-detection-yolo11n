"""Ghép tọa độ GPS (file .gpx ghi trên iPhone) cho các ổ gà đã ghi, gộp ổ gà trùng và xuất bản đồ.

    python -m app.make_map outputs\\20261114_160530_CAM_HUE_01 --gpx hanh_trinh.gpx [--offset 0] [--merge-m 8]

Đầu vào : <phiên>/potholes_raw.csv (+ ảnh potholes/*.jpg) do app.main --save tạo ra.
Đầu ra  : <phiên>/map/ban_do_o_ga.html (mở bằng trình duyệt), potholes.csv, potholes.geojson, potholes.kml.
Tọa độ là vị trí của điện thoại lúc thấy ổ gà rõ nhất (sai số GPS ~5–10 m; ổ gà thường ở phía trước vài mét).
"""
from __future__ import annotations

import argparse
import base64
import bisect
import csv
import html
import json
import math
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import cv2


# ----------------------------------------------------------------- GPX
def _parse_time(s: str) -> float:
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:          # GPX chuẩn là UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def read_gpx(path) -> list:
    """Trả về danh sách (epoch, lat, lon) đã sắp xếp theo thời gian (trkpt, rtept hoặc wpt có <time>)."""
    root = ET.parse(path).getroot()
    pts = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("trkpt", "rtept", "wpt"):
            continue
        t = next((c.text for c in el if c.tag.split("}")[-1] == "time" and c.text), None)
        if t is None:
            continue
        pts.append((_parse_time(t), float(el.get("lat")), float(el.get("lon"))))
    pts.sort()
    return pts


def read_track(path) -> list:
    """Hành trình GPS: file .gpx (app ghi GPS trên iPhone) hoặc .jsonl (app.gps_live, nhận trực tiếp khi chạy)."""
    if str(path).lower().endswith(".jsonl"):
        from .gps_live import read_jsonl_track
        return read_jsonl_track(path)
    return read_gpx(path)


def locate(pts, t: float, max_gap: float = 15.0):
    """Nội suy tuyến tính vị trí tại thời điểm t. None nếu t nằm ngoài hành trình hoặc 2 điểm GPS quá xa nhau về thời gian."""
    times = [p[0] for p in pts]
    i = bisect.bisect_left(times, t)
    if i == 0 or i == len(pts):
        edge = pts[0] if i == 0 else pts[-1]
        return (edge[1], edge[2], abs(t - edge[0])) if abs(t - edge[0]) <= max_gap else None
    (t0, a0, o0), (t1, a1, o1) = pts[i - 1], pts[i]
    if t1 - t0 > max_gap:
        return None
    k = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
    return a0 + k * (a1 - a0), o0 + k * (o1 - o0), min(t - t0, t1 - t)


def dist_m(a, b) -> float:
    R = 6371000.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


# ----------------------------------------------------------------- gộp ổ gà trùng
def merge(rows, radius_m: float):
    """Gộp các ổ gà ghi được cách nhau < radius_m thành một điểm trên bản đồ.

    GPS là vị trí điện thoại (sai số 5–10 m) nên không tách được các ổ gà sát nhau, cũng không phân biệt được
    "ổ gà khác" với "cùng ổ gà thấy lại". Mỗi điểm giữ danh sách ID ổ gà đã ghi (merged_ids) và ảnh của chúng.
    """
    clusters = []
    for r in sorted(rows, key=lambda r: -float(r["best_conf"])):
        p = (r["lat"], r["lon"])
        c = next((c for c in clusters if dist_m(p, (c["lat"], c["lon"])) < radius_m), None)
        if c is None:
            clusters.append(dict(r, sightings=1, merged_ids=r["pothole_id"], members=[r]))
        else:
            c["sightings"] += 1
            c["merged_ids"] += "," + r["pothole_id"]
            c["members"].append(r)
    clusters.sort(key=lambda c: float(c["epoch"]))
    for i, c in enumerate(clusters, 1):
        c["map_id"] = f"OG{i:03d}"
    return clusters


# ----------------------------------------------------------------- xuất file
def thumb_b64(img_path: Path, max_side=360) -> str:
    im = cv2.imread(str(img_path))
    if im is None:
        return ""
    h, w = im.shape[:2]
    k = min(1.0, max_side / max(h, w))
    if k < 1:
        im = cv2.resize(im, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


HTML = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bản đồ ổ gà</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{margin:0;height:100%;font-family:system-ui,Segoe UI,Arial,sans-serif;background:#fff;color:#1f2933}
 #map{position:absolute;top:56px;bottom:0;left:0;right:0}
 header{height:56px;display:flex;align-items:center;gap:16px;padding:0 16px;border-bottom:1px solid #d9dee3;box-sizing:border-box}
 header b{font-size:16px} header span{color:#52606d;font-size:13px}
 .pop img{max-width:300px;border-radius:4px;display:block;margin-top:6px} .pop td{padding:1px 6px 1px 0;font-size:12px}
</style></head><body>
<header><b>Bản đồ ổ gà</b><span id="sum"></span></header>
<div id="map"></div>
<script>
const DATA = __DATA__;
const TRACK = __TRACK__;
const map = L.map('map');
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  {maxZoom: 19, attribution: '&copy; OpenStreetMap'}).addTo(map);
const bounds = [];
if (TRACK.length) { const pl = L.polyline(TRACK, {color: '#2a78d6', weight: 4, opacity: .7}).addTo(map); bounds.push(...TRACK); }
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
for (const p of DATA) {
  const m = L.circleMarker([p.lat, p.lon], {radius: 8, color: '#fff', weight: 2, fillColor: '#d6342a', fillOpacity: .95}).addTo(map);
  m.bindPopup(`<div class="pop"><b>${esc(p.id)}</b><table>
   <tr><td>Thời gian</td><td>${esc(p.time)}</td></tr>
   <tr><td>Độ tin cậy</td><td>${(p.conf*100).toFixed(0)}%</td></tr>
   <tr><td>Số ổ gà ghi nhận</td><td>${p.sightings} (${esc(p.ids)})</td></tr>
   <tr><td>Tọa độ</td><td>${p.lat.toFixed(6)}, ${p.lon.toFixed(6)}</td></tr></table>
   <a href="https://www.google.com/maps?q=${p.lat},${p.lon}" target="_blank" rel="noopener">Mở trên Google Maps</a>
   ${p.imgs.map(i => `<img src="data:image/jpeg;base64,${i}">`).join('')}</div>`, {maxWidth: 320, maxHeight: 420});
  bounds.push([p.lat, p.lon]);
}
if (bounds.length) map.fitBounds(bounds, {padding: [30, 30]}); else map.setView([16.4637, 107.5909], 13);
document.getElementById('sum').textContent =
  `${DATA.length} điểm · ${DATA.reduce((s, p) => s + p.sightings, 0)} ổ gà ghi nhận · __SESSION__`;
</script></body></html>
"""


def write_outputs(session: Path, clusters, pts, out: Path):
    out.mkdir(exist_ok=True)
    cols = ["map_id", "time_local", "time_utc", "lat", "lon", "best_conf", "sightings", "merged_ids", "gps_gap_s", "image"]
    with open(out / "potholes.csv", "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: mở đúng tiếng Việt bằng Excel
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for c in clusters:
            w.writerow({**c, "lat": f"{c['lat']:.7f}", "lon": f"{c['lon']:.7f}"})
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
         "properties": {k: c[k] for k in ("map_id", "time_local", "best_conf", "sightings", "image")}} for c in clusters]}
    (out / "potholes.geojson").write_text(json.dumps(gj, ensure_ascii=False, indent=1), encoding="utf-8")
    pm = "".join(
        f"<Placemark><name>{c['map_id']}</name><description>{html.escape(c['time_local'])} – độ tin cậy "
        f"{float(c['best_conf']):.2f}, {c['sightings']} ổ gà ghi nhận ({c['merged_ids']})</description>"
        f"<Point><coordinates>{c['lon']:.7f},{c['lat']:.7f},0</coordinates></Point></Placemark>" for c in clusters)
    (out / "potholes.kml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>O ga - {session.name}</name>{pm}</Document></kml>", encoding="utf-8")
    # từng ổ gà (trước khi gộp) kèm tọa độ – không mất thông tin khi gộp
    with open(out / "potholes_all.csv", "w", newline="", encoding="utf-8-sig") as f:
        allc = ["map_id", "pothole_id", "time_local", "lat", "lon", "best_conf", "hits", "gps_gap_s", "image"]
        w = csv.DictWriter(f, fieldnames=allc, extrasaction="ignore")
        w.writeheader()
        for c in clusters:
            for m in sorted(c["members"], key=lambda m: m["pothole_id"]):
                w.writerow({**m, "map_id": c["map_id"], "lat": f"{m['lat']:.7f}", "lon": f"{m['lon']:.7f}"})
    data = [dict(id=c["map_id"], lat=c["lat"], lon=c["lon"], conf=float(c["best_conf"]), sightings=c["sightings"],
                 ids=c["merged_ids"], time=c["time_local"].replace("T", " ")[:19],
                 imgs=[t for t in (thumb_b64(session / m["image"])
                                   for m in sorted(c["members"], key=lambda m: -float(m["best_conf"]))[:4]) if t])
            for c in clusters]
    step = max(1, len(pts) // 3000)               # giản lược đường đi cho nhẹ file
    track = [[round(a, 6), round(o, 6)] for _, a, o in pts[::step]]
    page = (HTML.replace("__DATA__", json.dumps(data)).replace("__TRACK__", json.dumps(track))
            .replace("__SESSION__", html.escape(session.name)))
    (out / "ban_do_o_ga.html").write_text(page, encoding="utf-8")
    return out / "ban_do_o_ga.html"


def build(session, gpx, offset=0.0, merge_m=8.0, max_gap=15.0):
    session = Path(session)
    raw = list(csv.DictReader(open(session / "potholes_raw.csv", encoding="utf-8")))
    pts = read_track(gpx)
    if not pts:
        raise SystemExit("File GPS không có điểm nào kèm thời gian (GPX: <time>; JSONL: độ chính xác ≤ 30 m).")
    located, missing = [], []
    for r in raw:
        loc = locate(pts, float(r["epoch"]) + offset, max_gap)
        if loc is None:
            missing.append(r)
        else:
            r["lat"], r["lon"], r["gps_gap_s"] = loc[0], loc[1], round(loc[2], 1)
            located.append(r)
    clusters = merge(located, merge_m)
    html_path = write_outputs(session, clusters, pts, session / "map")
    fmt = lambda e: datetime.fromtimestamp(e).strftime("%H:%M:%S")
    rep = dict(potholes_recorded=len(raw), located=len(located), outside_gpx=len(missing),
               on_map_after_merge=len(clusters), merge_radius_m=merge_m, offset_s=offset,
               gpx_points=len(pts), gpx_range_local=f"{fmt(pts[0][0])} – {fmt(pts[-1][0])}",
               potholes_range_local=(f"{fmt(min(float(r['epoch']) for r in raw))} – {fmt(max(float(r['epoch']) for r in raw))}"
                                     if raw else "-"))
    (session / "map" / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return html_path, rep


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    p = argparse.ArgumentParser(description="Ghép GPS và tạo bản đồ ổ gà")
    p.add_argument("session", help="thư mục phiên trong outputs/ (có potholes_raw.csv)")
    p.add_argument("--gpx", "--gps", dest="gpx", required=True,
                   help="file .gpx (app GPS trên iPhone) hoặc gps_track.jsonl (app.gps_live)")
    p.add_argument("--offset", type=float, default=0.0, help="giây cộng thêm nếu đồng hồ máy tính lệch với GPS")
    p.add_argument("--merge-m", type=float, default=8.0, help="gộp ổ gà cách nhau dưới N mét")
    p.add_argument("--open", action="store_true", help="mở bản đồ bằng trình duyệt")
    a = p.parse_args(argv)
    path, rep = build(a.session, a.gpx, a.offset, a.merge_m)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if rep["outside_gpx"]:
        print(f"Cảnh báo: {rep['outside_gpx']} ổ gà nằm ngoài thời gian của file GPX – kiểm tra lại file GPX "
              "hoặc đồng hồ máy tính (dùng --offset).")
    print("Bản đồ:", path)
    if a.open:
        import webbrowser
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
