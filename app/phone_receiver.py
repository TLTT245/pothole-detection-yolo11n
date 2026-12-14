"""Nhận video từ VDO.Ninja bằng SDK Python chính thức (vdoninja, chạy trên aiortc).

Mỗi CameraReceiver chạy trong một luồng (thread) riêng cùng vòng lặp asyncio riêng,
có bộ đệm "frame mới nhất" và trạng thái riêng, nên nhiều camera không ảnh hưởng nhau.

Luồng dữ liệu: SDK phát sự kiện "track" -> đọc track.recv() liên tục -> đổi sang
ảnh BGR của OpenCV -> ghi đè vào một ô nhớ duy nhất (chỉ giữ frame mới nhất).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from typing import Optional

import cv2
import numpy as np
from aiortc.mediastreams import MediaStreamError

from . import phone_config as config
from .vdoninja import StreamNotYetAvailable, VDONinja

log = logging.getLogger("vdo_receiver")

# Các trạng thái hiển thị
CONNECTING = "CONNECTING"          # đang kết nối tới server tín hiệu
WAITING = "WAITING"                # đã vào server, chờ điện thoại phát
CONNECTED = "CONNECTED"            # đang nhận frame
DISCONNECTED = "DISCONNECTED"      # từng nhận được frame nhưng đã mất
STOPPED = "STOPPED"


class CameraReceiver:
    def __init__(
        self,
        name: str,
        stream_id: str,
        host: str = config.VDO_HOST,
        password: Optional[str] = config.VDO_PASSWORD,
        max_width: int = config.MAX_FRAME_WIDTH,
    ) -> None:
        self.name = name
        self.stream_id = stream_id
        self.host = host
        self.password = password if password else False  # False = không mật khẩu (không khuyến khích)
        self.max_width = max_width

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_time = 0.0
        self._seq = 0
        self._frame_times: deque = deque(maxlen=90)
        self._status = CONNECTING
        self._message = "Đang khởi động"
        self._had_frames = False
        self._last_logged_ok = 0.0
        self._last_error = ""

        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._reader_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------ API công khai
    def start(self) -> None:
        self._thread = threading.Thread(target=self._thread_main, name=f"recv-{self.name}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 8.0) -> None:
        loop, ev = self._loop, self._stop_event
        if loop and ev:
            loop.call_soon_threadsafe(ev.set)
        if self._thread:
            self._thread.join(timeout)
        self._set_status(STOPPED, "Đã dừng")

    def get_frame(self):
        """Trả về (frame BGR hoặc None, số thứ tự frame, thời điểm nhận). Không sao chép dữ liệu."""
        with self._lock:
            return self._frame, self._seq, self._frame_time

    @property
    def status(self) -> str:
        with self._lock:
            if self._status == CONNECTED and time.time() - self._frame_time > config.STALE_AFTER_S:
                return DISCONNECTED
            return self._status

    @property
    def message(self) -> str:
        with self._lock:
            return self._message

    @property
    def video_fps(self) -> float:
        with self._lock:
            ts = list(self._frame_times)
        now = time.time()
        ts = [t for t in ts if now - t <= 2.0]
        if len(ts) < 2:
            return 0.0
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0

    @property
    def resolution(self) -> str:
        with self._lock:
            f = self._frame
        return f"{f.shape[1]}x{f.shape[0]}" if f is not None else "-"

    # ------------------------------------------------------------- nội bộ
    def _set_status(self, status: str, message: str = "") -> None:
        with self._lock:
            changed = status != self._status
            self._status = status
            if message:
                self._message = message
        if changed:
            log.info("[%s] %s - %s", self.name, status, message)

    def _thread_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._stop_event = asyncio.Event()
        try:
            self._loop.run_until_complete(self._run())
        except Exception:
            log.exception("[%s] receiver thread crashed", self.name)
        finally:
            self._loop.close()

    async def _run(self) -> None:
        """Vòng ngoài: nếu phiên bị hỏng hẳn thì dựng lại SDK sau vài giây."""
        backoff = 2.0
        while not self._stop_event.is_set():
            try:
                await self._session()
                backoff = 2.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # lỗi mạng, server tín hiệu từ chối...
                self._last_error = str(exc)
                log.warning("[%s] phiên kết nối lỗi: %s", self.name, exc)
                self._set_status(DISCONNECTED if self._had_frames else CONNECTING, f"Lỗi: {exc}")
            if self._stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except asyncio.TimeoutError:
                pass
            backoff = min(backoff * 1.5, 15.0)
        self._set_status(STOPPED, "Đã dừng")

    async def _session(self) -> None:
        dead = asyncio.Event()  # bật lên khi SDK từ bỏ việc nối lại server tín hiệu
        sdk = VDONinja(
            self.host,
            password=self.password,
            label=f"receiver-{self.name}",
            view_retry_interval=config.VIEW_RETRY_INTERVAL_S,
        )

        def on_track(ev) -> None:
            if ev.track is None or ev.track.kind != "video":
                return
            log.info("[%s] nhận video track từ peer %s", self.name, ev.uuid)
            if self._reader_task and not self._reader_task.done():
                self._reader_task.cancel()
            self._reader_task = asyncio.ensure_future(self._read_frames(ev.track))

        def on_peer_gone(ev) -> None:
            log.info("[%s] sự kiện %s (%s)", self.name, ev.type, getattr(ev, "reason", None) or "")
            self._set_status(DISCONNECTED if self._had_frames else WAITING, "Điện thoại ngắt kết nối, đang chờ kết nối lại")

        sdk.on("track", on_track)
        sdk.on("peerDisconnected", on_peer_gone)
        sdk.on("connectionFailed", on_peer_gone)
        sdk.on("reconnecting", lambda ev: self._set_status(CONNECTING, "Mất kết nối server tín hiệu, đang nối lại"))
        sdk.on("reconnected", lambda ev: self._request_view(sdk))
        sdk.on("reconnectFailed", lambda ev: dead.set())
        sdk.on("error", lambda ev: log.warning("[%s] SDK error: %s", self.name, ev.message or ev.error))

        self._set_status(CONNECTING, f"Đang kết nối server tín hiệu {self.host}")
        await sdk.connect()
        log.info("[%s] đã vào server tín hiệu, xin luồng %s", self.name, self.stream_id)
        self._set_status(WAITING, f"Đang chờ điện thoại phát Stream ID {self.stream_id}")
        await self._view_once(sdk)

        lost_since: Optional[float] = None
        try:
            while not self._stop_event.is_set() and not dead.is_set():
                await asyncio.sleep(1.0)
                age = time.time() - self._frame_time if self._frame_time else None
                if age is not None and age > config.STALE_AFTER_S:
                    lost_since = lost_since or time.time()
                    self._set_status(DISCONNECTED, f"Không nhận được frame {age:.0f}s")
                    if time.time() - lost_since > config.FORCE_RECONNECT_AFTER_S:
                        log.warning("[%s] mất frame quá lâu, yêu cầu lại luồng", self.name)
                        lost_since = time.time()
                        await sdk.stop_viewing(self.stream_id)
                        await self._view_once(sdk)
                else:
                    lost_since = None
            if dead.is_set():
                raise RuntimeError("SDK không nối lại được server tín hiệu")
        finally:
            if self._reader_task and not self._reader_task.done():
                self._reader_task.cancel()
            try:
                await asyncio.wait_for(sdk.disconnect(), timeout=5.0)
            except Exception:
                pass

    def _request_view(self, sdk: VDONinja) -> None:
        asyncio.ensure_future(self._view_once(sdk))

    async def _view_once(self, sdk: VDONinja) -> None:
        try:
            # audio=False: không nhận âm thanh, tránh hàng đợi âm thanh phình ra và đỡ tốn CPU
            await sdk.view(self.stream_id, audio=False, video=True, timeout=config.VIEW_TIMEOUT_S)
        except StreamNotYetAvailable:
            # SDK vẫn giữ yêu cầu và tự nối khi điện thoại phát (cứ VIEW_RETRY_INTERVAL_S giây hỏi lại).
            log.info("[%s] chưa có người phát %s, đang chờ", self.name, self.stream_id)
            self._set_status(DISCONNECTED if self._had_frames else WAITING, f"Chưa thấy Stream ID {self.stream_id}, đang chờ điện thoại")
        except Exception as exc:
            log.warning("[%s] view() lỗi: %s", self.name, exc)

    async def _read_frames(self, track) -> None:
        """Đọc liên tục để hàng đợi của aiortc không bị đầy; chỉ giữ frame mới nhất."""
        try:
            while True:
                av_frame = await track.recv()
                img = av_frame.to_ndarray(format="bgr24")
                if self.max_width and img.shape[1] > self.max_width:
                    h = int(img.shape[0] * self.max_width / img.shape[1])
                    img = cv2.resize(img, (self.max_width, h), interpolation=cv2.INTER_AREA)
                now = time.time()
                with self._lock:
                    self._frame = img
                    self._frame_time = now
                    self._seq += 1
                    self._frame_times.append(now)
                    first = not self._had_frames
                    self._had_frames = True
                    # Nhận frame sau khi đang ở trạng thái khác CONNECTED (kể cả khi chỉ bị coi là "stale")
                    resumed = self._status != CONNECTED or (now - self._last_logged_ok) > config.STALE_AFTER_S
                    self._status = CONNECTED
                    self._last_logged_ok = now
                    if resumed:
                        self._message = f"Đang nhận video {img.shape[1]}x{img.shape[0]}"
                if first:
                    log.info("[%s] ĐÃ NHẬN FRAME ĐẦU TIÊN (%dx%d)", self.name, img.shape[1], img.shape[0])
                elif resumed:
                    log.info("[%s] ĐÃ KẾT NỐI LẠI, video chạy tiếp (%dx%d)", self.name, img.shape[1], img.shape[0])
        except MediaStreamError:
            log.info("[%s] video track kết thúc", self.name)
            self._set_status(DISCONNECTED, "Video track kết thúc")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("[%s] lỗi khi đọc frame: %s", self.name, exc)
            self._set_status(DISCONNECTED, f"Lỗi đọc frame: {exc}")
