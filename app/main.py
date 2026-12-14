"""Phát hiện ổ gà trên Windows (CPU): ảnh / thư mục ảnh / video / webcam / camera điện thoại (VDO.Ninja).

Ví dụ:
    python -m app.main image  duong_dan\\anh.jpg            (hoặc một thư mục ảnh)
    python -m app.main video  duong_dan\\video.mp4 --save
    python -m app.main webcam 0
    python -m app.main phone  CAM_HUE_01 --password CHANGE_ME
Phím tắt trong cửa sổ: Q/ESC thoát · SPACE tạm dừng · S chụp ảnh · + / - đổi ngưỡng confidence
                       (chế độ ảnh: phím bất kỳ = ảnh tiếp theo, B = ảnh trước).
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .detector import AsyncDetector, Detector, draw
from .potholes import PotholeLogger

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "yolo11n_TN4_1_s2026.pt"   # TN4-1, chọn theo tập kiểm định (trước đây: yolo11n_XL_s42.pt)
LOGGER_OPTS: dict = {}   # ngưỡng xác nhận ổ gà (đặt từ dòng lệnh trong main)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WIN = "Phat hien o ga - Q de thoat"
log = logging.getLogger("app")


# ------------------------------------------------------------------ tiện ích
class Recorder:
    """Lưu ảnh/video đã vẽ khung và nhật ký phát hiện (CSV) vào outputs/<thời điểm>/."""

    def __init__(self, enabled: bool, tag: str):
        self.dir = ROOT / "outputs" / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"
        self.enabled = enabled
        self.writer = None
        self.csv = None
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._f = open(self.dir / "detections.csv", "w", newline="", encoding="utf-8")
            self.csv = csv.writer(self._f)
            self.csv.writerow(["time", "source", "frame", "x1", "y1", "x2", "y2", "confidence"])

    def log_boxes(self, source, frame_id, boxes, conf):
        if not self.csv:
            return
        t = datetime.now().isoformat(timespec="milliseconds")
        for b in boxes:
            x1, y1, x2, y2, s = b[:5]
            if s >= conf:
                self.csv.writerow([t, source, frame_id, round(x1), round(y1), round(x2), round(y2), round(s, 3)])

    def video(self, img, fps):
        if not self.enabled:
            return
        if self.writer is None:
            h, w = img.shape[:2]
            self.writer = cv2.VideoWriter(str(self.dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        self.writer.write(img)

    def snapshot(self, img, name=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self.dir / (name or f"snap_{datetime.now():%H%M%S_%f}.jpg")
        cv2.imwrite(str(p), img)
        return p

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.csv:
            self._f.close()
        if self.enabled:
            log.info("Đã lưu kết quả vào %s", self.dir)


def fit_window(img, max_w=1280, max_h=720):
    h, w = img.shape[:2]
    k = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img


def handle_conf_key(key, conf):
    if key in (ord("+"), ord("=")):
        return min(0.95, round(conf + 0.05, 2))
    if key in (ord("-"), ord("_")):
        return max(0.10, round(conf - 0.05, 2))
    return conf


# ------------------------------------------------------------------ chế độ ảnh
def run_images(det, path, conf, save, show):
    p = Path(path)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p]
    if not files:
        log.error("Không có ảnh trong %s", p); return
    rec = Recorder(save or not show, "images")
    i, results = 0, {}
    while 0 <= i < len(files):
        f = files[i]
        img = cv2.imread(str(f))
        if img is None:
            log.warning("Không đọc được %s", f); i += 1; continue
        if f not in results:
            results[f] = det(img)
            rec.log_boxes(f.name, 0, results[f], conf)
        out, n = draw(img.copy(), results[f], conf, f"{f.name}  [{i + 1}/{len(files)}]  potholes: {{n}}  conf>={conf:.2f}  {det.last_ms:.0f} ms")
        log.info("%s: %d ổ gà (conf >= %.2f)", f.name, n, conf)
        if rec.enabled:
            rec.snapshot(out, f.stem + "_det.jpg")
        if not show:
            i += 1; continue
        cv2.imshow(WIN, fit_window(out))
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        new = handle_conf_key(key, conf)
        if new != conf:
            conf = new; continue
        i = i - 1 if key in (ord("b"), ord("B")) else i + 1
        i = max(i, 0)
    rec.close()


# ------------------------------------------------------------------ chế độ video file
def window_closed() -> bool:
    """Người dùng bấm nút X của cửa sổ video -> thoát đúng cách (đóng file video, ghi nốt ổ gà)."""
    try:
        return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run_video(det, path, conf, save, show, video_start=None, time_offset=0.0, gate=None, roi_top=0.3,
              stride=1, gpx=None):
    """Xử lý video quay sẵn (khuyên dùng: quay trên iPhone 1080p/60fps rồi xử lý trên máy tính).

    video_start: epoch lúc bắt đầu quay; None -> tự đọc từ file iPhone (.MOV/.MP4).
    stride: chỉ nhận diện 1 trên N khung (nhanh hơn; vẫn lấy đúng thời điểm từng khung).
    gpx: nếu có, tự tạo bản đồ sau khi xử lý xong.
    """
    from .video_meta import creation_time
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        log.error("Không mở được video %s", path); return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if video_start is None:
        video_start, src = creation_time(path)
        if video_start:
            log.info("Giờ bắt đầu quay đọc từ file (%s): %s", src, datetime.fromtimestamp(video_start).isoformat(timespec="seconds"))
    rec = Recorder(save, f"{Path(path).stem}_{getattr(det, 'name', 'video')}")
    plog = PotholeLogger(rec.dir, f"video:{Path(path).name}", time_offset=time_offset, **LOGGER_OPTS) if save else None
    if plog and video_start is None:
        log.warning("Không có giờ bắt đầu quay: ổ gà vẫn được đánh ID nhưng không ghép được GPS (dùng --video-start).")
    base = video_start or 0.0
    if plog:   # để tools/eval_video_events.py đổi thời điểm ổ gà (epoch) về giây trong video
        plog.add_meta(video=str(Path(path).resolve()), video_start_epoch=base, fps=fps, frames=total, stride=stride,
                      conf=conf, roi_top=roi_top, gate=gate is not None and getattr(gate, "enabled", True),
                      weights=str(getattr(det, "weights", getattr(det, "name", ""))))
    out_fps = fps / stride
    k, paused, t0, out = 0, False, time.time(), None
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break
                k += 1
                if (k - 1) % stride:
                    continue
                t_frame = base + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0   # đúng cả với video VFR của iPhone
                good = gate.check(frame) if gate is not None else True
                boxes = det.track(frame, roi_top) if good else []
                if plog and good:
                    plog.update(frame, boxes, t_frame, conf)
                rec.log_boxes(Path(path).name, k, boxes, conf)
                note = "" if good else f"  [skip: {gate.last['reason']}]"   # OpenCV không vẽ được chữ có dấu
                saved = f"  potholes confirmed: {len(plog.confirmed)}" if plog else ""
                out, n = draw(frame, boxes, conf, f"frame {k}/{total}  boxes: {{n}}{saved}  conf>={conf:.2f}  "
                                                  f"{det.last_ms:.0f} ms{note}",
                              label_of=plog.label if plog else None)
                if roi_top > 0:   # vạch giới hạn vùng mặt đường
                    y = int(roi_top * out.shape[0]); cv2.line(out, (0, y), (out.shape[1], y), (0, 200, 255), 1)
                rec.video(out, out_fps)
                if not show and (k // stride) % 50 == 0:
                    log.info("frame %d/%d (%.1f frame/s)", k, total, (k / stride) / (time.time() - t0))
            if show and out is not None:
                cv2.imshow(WIN, fit_window(out))
                key = cv2.waitKey(1 if not paused else 50) & 0xFF
                if key in (ord("q"), 27) or window_closed():
                    break
                if key == ord(" "):
                    paused = not paused
                if key in (ord("s"), ord("S")):
                    log.info("Đã lưu %s", rec.snapshot(out))
                conf = handle_conf_key(key, conf)
    finally:
        cap.release(); rec.close()
        if gate is not None:
            log.info("Lọc khung hình: %s", gate.summary())
        if plog:
            plog.close()
            log.info("Đã ghi %d ổ gà (loại %d track thoáng qua) vào %s", plog.count, plog.rejected, rec.dir / "potholes_raw.csv")
            if gpx and video_start:
                from . import make_map
                html_path, rep = make_map.build(rec.dir, gpx)
                log.info("Bản đồ: %s (%d điểm, %d ổ gà ngoài thời gian GPX)", html_path, rep["on_map_after_merge"], rep["outside_gpx"])


# ------------------------------------------------------------------ nguồn trực tiếp
class WebcamSource:
    def __init__(self, index: int):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        self._lock, self._frame, self._seq = threading.Lock(), None, 0
        self._stop = threading.Event()
        self.status = "CONNECTED" if self.cap.isOpened() else "KHONG MO DUOC WEBCAM"
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop.is_set() and self.cap.isOpened():
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._seq = f, self._seq + 1
            else:
                time.sleep(0.02)

    def get_frame(self):
        with self._lock:
            return self._frame, self._seq

    def stop(self):
        self._stop.set(); time.sleep(0.1); self.cap.release()


class PhoneSource:
    def __init__(self, stream_id: str, password: str):
        from .phone_receiver import CameraReceiver
        self.rx = CameraReceiver(stream_id, stream_id, password=password)
        self.rx.start()

    @property
    def status(self):
        return self.rx.status

    def get_frame(self):
        f, seq, _ = self.rx.get_frame()
        return f, seq

    def frame_time(self):
        """Thời điểm máy tính nhận frame (epoch); trễ hơn lúc chụp khoảng 0,3–1 s (bù bằng --time-offset)."""
        return self.rx.get_frame()[2] or None

    def stop(self):
        self.rx.stop()


def run_live(det, source, name, conf, save, rec_fps=15.0, time_offset=0.0, gate=None, roi_top=0.3,
             gps_port=None, gps_tunnel=False):
    """gps_port: bật máy chủ GPS trực tiếp (app.gps_live) – điện thoại gửi GPS về <phiên>/gps_track.jsonl và bản đồ
    được tạo tự động khi dừng. Cần --save (để có thư mục phiên)."""
    rec = Recorder(save, name)
    plog = PotholeLogger(rec.dir, name, time_offset=time_offset, **LOGGER_OPTS) if save else None
    gps = None
    if gps_port is not None:
        if not save:
            log.warning("--gps-live cần --save để có thư mục phiên: bỏ qua GPS trực tiếp")
        else:
            from .gps_live import GPSServer
            gps = GPSServer(rec.dir / "gps_track.jsonl", gps_port).start(gps_tunnel)
            plog.add_meta(gps_live=True, gps_file="gps_track.jsonl")
    state = {"conf": conf}
    adet = AsyncDetector(det, use_track=True, gate=gate, roi_top=roi_top,
                         on_result=(lambda f, b, t: plog.update(f, b, t, state["conf"])) if plog else None)
    paused, last_rec, last_log, last_seq = False, 0.0, 0.0, -1
    t_frames = []
    try:
        while True:
            frame, seq = source.get_frame()
            if frame is None:
                img = np.zeros((360, 640, 3), np.uint8)
                cv2.putText(img, f"{name}: {source.status}", (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                cv2.imshow(WIN, img)
                if (cv2.waitKey(100) & 0xFF) in (ord("q"), 27) or window_closed():
                    break
                continue
            if seq != last_seq and not paused:
                adet.submit(frame, seq, getattr(source, "frame_time", lambda: None)())
                last_seq = seq
            det_seq, boxes = adet.result()
            now = time.time()
            t_frames = [t for t in t_frames if now - t < 2] + [now]
            saved = f"  potholes confirmed: {len(plog.confirmed)}" if plog else ""
            skip = f"  [skip: {gate.last['reason']}]" if gate is not None and not gate.last["ok"] else ""
            res = f"{frame.shape[1]}x{frame.shape[0]}"
            out, n = draw(frame.copy(), boxes, conf,
                          f"{name} {source.status} {res}  boxes: {{n}}{saved}  conf>={conf:.2f}  "
                          f"infer {det.last_ms:.0f} ms  lag {max(0, seq - det_seq)} fr{skip}"
                          + (f"  {gps.status()}" if gps else ""),
                          label_of=plog.label if plog else None)
            if roi_top > 0:
                y = int(roi_top * out.shape[0]); cv2.line(out, (0, y), (out.shape[1], y), (0, 200, 255), 1)
            if rec.enabled and now - last_rec >= 1 / rec_fps:
                rec.video(out, rec_fps); last_rec = now
            if n and now - last_log >= 1.0:   # nhật ký tối đa 1 lần/giây
                rec.log_boxes(name, seq, boxes, conf); last_log = now
            cv2.imshow(WIN, fit_window(out))
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27) or window_closed():
                break
            if key == ord(" "):
                paused = not paused
            if key in (ord("s"), ord("S")):
                log.info("Đã lưu %s", rec.snapshot(out))
            conf = handle_conf_key(key, conf)
            state["conf"] = conf
    finally:
        adet.stop(); source.stop(); rec.close()
        if gate is not None:
            log.info("Lọc khung hình: %s", gate.summary())
        if plog:
            plog.close()
            log.info("Đã ghi %d ổ gà (loại %d track thoáng qua) vào %s", plog.count, plog.rejected, rec.dir / "potholes_raw.csv")
            if gps is None:
                log.info("Tạo bản đồ: python -m app.make_map \"%s\" --gpx <file.gpx>", rec.dir)
        if gps is not None:
            gps.stop()
            log.info("Đã nhận %d mẫu GPS -> %s", gps.count, gps.out)
            if plog and plog.count and gps.count:
                from . import make_map
                try:
                    html_path, rep = make_map.build(rec.dir, gps.out, offset=time_offset)
                    log.info("Bản đồ: %s (%d điểm, %d ổ gà ngoài thời gian GPS)", html_path,
                             rep["on_map_after_merge"], rep["outside_gpx"])
                except SystemExit as e:
                    log.warning("Chưa tạo được bản đồ: %s", e)


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("aiortc", "aioice", "av", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    from . import phone_config
    p = argparse.ArgumentParser(description="Phát hiện ổ gà (YOLO, CPU)")
    p.add_argument("mode", choices=["image", "video", "webcam", "phone"])
    p.add_argument("target", help="ảnh/thư mục | file video | số webcam (0) | Stream ID điện thoại")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--conf", type=float, default=None,
                   help="ngưỡng confidence: mặc định 0,5 cho ảnh (như bài báo), 0,3 cho video/điện thoại "
                        "(theo dõi từ ngưỡng thấp, xác nhận bằng --min-hits/--min-mean-conf)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--save", action="store_true", help="lưu ảnh/video đã vẽ khung + detections.csv vào outputs/")
    p.add_argument("--no-show", action="store_true", help="không mở cửa sổ (xử lý hàng loạt)")
    p.add_argument("--openvino", action="store_true", help="dùng OpenVINO để chạy nhanh hơn trên CPU Intel (cần pip install openvino)")
    p.add_argument("--password", default=phone_config.VDO_PASSWORD, help="mật khẩu VDO.Ninja (giống link điện thoại)")
    p.add_argument("--time-offset", type=float, default=0.0,
                   help="cộng vào thời điểm ghi ổ gà (giây), vd. -0.5 để bù độ trễ truyền video điện thoại")
    p.add_argument("--video-start", default=None,
                   help="chế độ video: giờ bắt đầu quay theo giờ máy, vd. \"2026-11-14 16:05:30\" "
                        "(bỏ trống: tự đọc từ file video iPhone)")
    p.add_argument("--gpx", default=None, help="chế độ video: file .gpx để tự tạo bản đồ sau khi xử lý")
    p.add_argument("--stride", type=int, default=1, help="chế độ video: nhận diện 1 trên N khung (2 = nhanh gấp đôi)")
    p.add_argument("--roi-top", type=float, default=0.15,
                   help="bỏ ổ gà có tâm nằm ở phần trên ảnh (0,15 = 15%% trên cùng: trời, xe phía xa); 0 = tắt")
    p.add_argument("--no-gate", action="store_true", help="tắt lọc khung nhòe/rung")
    p.add_argument("--blur-ratio", type=float, default=0.35,
                   help="bỏ khung có độ nét < tỷ lệ này × trung vị gần đây (tăng lên = lọc mạnh hơn)")
    p.add_argument("--max-shift", type=float, default=0.06,
                   help="bỏ khung khi camera dịch > tỷ lệ này × chiều rộng giữa 2 khung (giảm xuống = lọc rung mạnh hơn)")
    p.add_argument("--gps-live", type=int, nargs="?", const=5000, default=None, metavar="PORT",
                   help="webcam/điện thoại: nhận GPS trực tiếp từ điện thoại (cổng, mặc định 5000), tự tạo bản đồ khi dừng")
    p.add_argument("--tunnel", action="store_true", help="kèm --gps-live: tự chạy cloudflared để có địa chỉ HTTPS")
    p.add_argument("--min-hits", type=int, default=5, help="số lần thấy tối thiểu để ghi 1 ổ gà")
    p.add_argument("--min-duration", type=float, default=0.3, help="thời gian tối thiểu (giây) một ổ gà phải xuất hiện")
    p.add_argument("--min-mean-conf", type=float, default=0.4, help="độ tin cậy trung bình tối thiểu của 1 ổ gà")
    a = p.parse_args(argv)
    LOGGER_OPTS.update(min_hits=a.min_hits, min_mean_conf=a.min_mean_conf, min_duration=a.min_duration)
    if a.conf is None:
        a.conf = 0.5 if a.mode == "image" else 0.3
    video_start = datetime.fromisoformat(a.video_start).timestamp() if a.video_start else None
    from .quality import FrameGate
    gate = FrameGate(a.blur_ratio, a.max_shift, a.roi_top, enabled=not a.no_gate)

    log.info("Nạp mô hình %s ...", a.weights)
    det = Detector(a.weights, imgsz=a.imgsz, openvino=a.openvino)
    log.info("Sẵn sàng (CPU, %.0f ms/ảnh lần khởi động)", det.last_ms)
    try:
        if a.mode == "image":
            run_images(det, a.target, a.conf, a.save, not a.no_show)
        elif a.mode == "video":
            run_video(det, a.target, a.conf, a.save, not a.no_show, video_start, a.time_offset, gate, a.roi_top,
                      max(1, a.stride), a.gpx)
        elif a.mode == "webcam":
            run_live(det, WebcamSource(int(a.target)), f"webcam{a.target}", a.conf, a.save,
                     time_offset=a.time_offset, gate=gate, roi_top=a.roi_top,
                     gps_port=a.gps_live, gps_tunnel=a.tunnel)
        else:
            log.info("Mở link sau trên điện thoại:\n  %s", phone_config.phone_link(a.target, a.password))
            run_live(det, PhoneSource(a.target, a.password), a.target, a.conf, a.save,
                     time_offset=a.time_offset, gate=gate, roi_top=a.roi_top,
                     gps_port=a.gps_live, gps_tunnel=a.tunnel)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
