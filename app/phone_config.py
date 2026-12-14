"""Cấu hình nhận video điện thoại qua VDO.Ninja (lấy từ dự án Cam giai đoạn 1)."""
import os

VDO_HOST = os.environ.get("VDO_HOST", "wss://wss.vdo.ninja")
# PHẢI GIỐNG HỆT &password=... trong link trên điện thoại. Nên đổi mật khẩu riêng (chỉ chữ và số).
VDO_PASSWORD = os.environ.get("VDO_PASSWORD", "CHANGE_ME")
STALE_AFTER_S = 4.0            # quá N giây không có frame mới -> coi là mất kết nối
FORCE_RECONNECT_AFTER_S = 10.0
VIEW_RETRY_INTERVAL_S = 3.0
VIEW_TIMEOUT_S = 10.0
MAX_FRAME_WIDTH = 960          # thu nhỏ frame để giảm tải CPU


def phone_link(stream_id: str, password: str = VDO_PASSWORD) -> str:
    """Link mở trên điện thoại (Chrome/Safari) để phát camera sau."""
    pw = f"&password={password}" if password else ""
    return f"https://vdo.ninja/?push={stream_id}{pw}&webcam&facing=rear&width=1280&height=720&fps=30"
