"""Nhận GPS trực tiếp từ điện thoại (Safari/Chrome) trong lúc chạy – thay cho file GPX ghi riêng.

    python -m app.gps_live --out outputs\\gps_test.jsonl [--port 5000] [--tunnel]
    (hoặc tự bật cùng app: python -m app.main phone CAM_HUE_01 --save --gps-live)

Trang trên điện thoại:  https://<địa chỉ tunnel>/camera  -> MỘT trang vừa phát camera (VDO.Ninja) vừa gửi GPS
                        https://<địa chỉ tunnel>/        -> chỉ gửi GPS
iPhone chỉ cho trang web lấy GPS khi trang chạy HTTPS -> cần tunnel HTTPS tới máy tính. --tunnel tự chạy
`cloudflared tunnel --url http://127.0.0.1:<port>` nếu máy đã cài (winget install Cloudflare.cloudflared) và in địa chỉ.

Mỗi mẫu GPS = 1 dòng JSON (gps_track.jsonl): phone_epoch (lúc điện thoại đo), received_epoch (lúc máy tính nhận),
latitude, longitude, accuracy (m). app.make_map đọc được trực tiếp file này (như file .gpx).
Chuyển từ CAM_CODE/gps_server.py (phiên bản 1, Flask) sang thư viện chuẩn, giữ nguyên API POST /api/gps.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).resolve().parent / "static"
PAGES = {"/": "gps.html", "/gps": "gps.html", "/camera": "camera_gps.html", "/camera-gps": "camera_gps.html"}
log = logging.getLogger("gps_live")


def parse_sample(data: dict, received: float) -> dict:
    lat, lon, acc = float(data["latitude"]), float(data["longitude"]), float(data["accuracy"])
    ts = str(data["timestamp"])
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamp phải có múi giờ (vd. hậu tố Z)")
    pe = dt.timestamp()
    if not all(map(math.isfinite, (lat, lon, acc, pe))):
        raise ValueError("GPS có giá trị không hợp lệ")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or acc < 0:
        raise ValueError("tọa độ / độ chính xác ngoài giới hạn")
    return {"phone_epoch": round(pe, 3), "received_epoch": round(received, 3),
            "received_utc": datetime.fromtimestamp(received, timezone.utc).isoformat(timespec="milliseconds"),
            "phone_time": ts, "latitude": lat, "longitude": lon, "accuracy": acc,
            "phone_to_laptop_delay_s": round(received - pe, 3)}


class GPSServer:
    """Máy chủ HTTP nhỏ chạy ở luồng nền; ghi mỗi mẫu GPS vào out_file (JSONL)."""

    def __init__(self, out_file: Path, port: int = 5000, host: str = "127.0.0.1"):
        self.out = Path(out_file)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.count, self.last, self._last_warn = 0, None, 0.0
        self._lock = threading.Lock()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):   # không in mỗi request
                pass

            def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                page = PAGES.get(self.path.split("?")[0])
                if page is None:
                    return self._send(404, b'{"error": "not found"}')
                self._send(200, (STATIC / page).read_bytes(), "text/html; charset=utf-8")

            def do_POST(self):
                if self.path.split("?")[0] != "/api/gps":
                    return self._send(404, b'{"error": "not found"}')
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    if n <= 0 or n > 10_000:
                        raise ValueError("dữ liệu rỗng hoặc quá lớn")
                    s = parse_sample(json.loads(self.rfile.read(n)), time.time())
                except KeyError as e:
                    return self._send(400, json.dumps({"error": f"thiếu trường {e.args[0]}"}, ensure_ascii=False).encode())
                except (ValueError, TypeError, OverflowError, json.JSONDecodeError) as e:
                    return self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False).encode())
                srv._write(s)
                self._send(200, b'{"status": "success"}')

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.tunnel_proc, self.public_url = None, None

    def _write(self, s: dict):
        with self._lock:
            with open(self.out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            self.count += 1
            self.last = s
        if s["phone_to_laptop_delay_s"] > 5 and time.time() - self._last_warn > 30:   # tối đa 1 cảnh báo / 30 s
            self._last_warn = time.time()
            log.warning("GPS đến trễ %.1f s so với lúc điện thoại đo – kiểm tra mạng/đồng hồ", s["phone_to_laptop_delay_s"])

    def status(self) -> str:
        if not self.last:
            return "GPS: chưa nhận"
        age = time.time() - self.last["received_epoch"]
        return f"GPS: {self.count} mẫu, ±{self.last['accuracy']:.0f} m, {age:.0f}s trước"

    def start(self, tunnel: bool = False):
        self.thread.start()
        log.info("Máy chủ GPS: http://127.0.0.1:%d  (ghi vào %s)", self.port, self.out)
        if tunnel:
            self.start_tunnel()
        return self

    def start_tunnel(self, timeout: float = 30.0):
        exe = shutil.which("cloudflared")
        if not exe:
            log.warning("Không thấy cloudflared. Cài: winget install Cloudflare.cloudflared – hoặc tự tạo tunnel HTTPS tới "
                        "http://127.0.0.1:%d", self.port)
            return None
        self.tunnel_proc = subprocess.Popen([exe, "tunnel", "--url", f"http://127.0.0.1:{self.port}"],
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                            encoding="utf-8", errors="replace")
        t0 = time.time()
        while time.time() - t0 < timeout and self.tunnel_proc.poll() is None:
            line = self.tunnel_proc.stdout.readline()
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                self.public_url = m.group(0)
                log.info("Mở trên điện thoại (camera + GPS): %s/camera   (chỉ GPS: %s/)", self.public_url, self.public_url)
                threading.Thread(target=self.tunnel_proc.stdout.read, daemon=True).start()  # xả log còn lại
                return self.public_url
        log.warning("cloudflared không trả về địa chỉ trong %.0f s", timeout)
        return None

    def stop(self):
        self.httpd.shutdown()
        if self.tunnel_proc and self.tunnel_proc.poll() is None:
            self.tunnel_proc.terminate()


def read_jsonl_track(path, max_accuracy: float = 30.0, time_field: str = "phone_epoch") -> list:
    """(epoch, lat, lon) đã sắp xếp; bỏ mẫu có độ chính xác kém hơn max_accuracy mét (như read_gpx của make_map)."""
    pts = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        s = json.loads(line)
        if float(s.get("accuracy", 0)) > max_accuracy:
            continue
        pts.append((float(s[time_field]), float(s["latitude"]), float(s["longitude"])))
    pts.sort()
    return pts


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=f"outputs/gps_{datetime.now():%Y%m%d_%H%M%S}.jsonl")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--tunnel", action="store_true", help="tự chạy cloudflared để có địa chỉ HTTPS cho điện thoại")
    a = p.parse_args(argv)
    srv = GPSServer(Path(a.out), a.port).start(a.tunnel)
    try:
        while True:
            time.sleep(10)
            log.info(srv.status())
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
        log.info("Đã lưu %d mẫu GPS vào %s", srv.count, srv.out)


if __name__ == "__main__":
    main()
