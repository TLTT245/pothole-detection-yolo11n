"""Đọc thời điểm bắt đầu quay từ file video iPhone (.MOV/.MP4) để ghép GPS tự động.

Ưu tiên khóa 'com.apple.quicktime.creationdate' (giờ địa phương kèm múi giờ, iPhone ghi lúc bắt đầu quay);
nếu không có thì dùng creation_time của hộp 'mvhd' (UTC, độ phân giải 1 giây).
"""
from __future__ import annotations

import re
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

EPOCH_1904 = datetime(1904, 1, 1, tzinfo=timezone.utc)


def _atoms(f, start, end):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return
        size, typ = struct.unpack(">I4s", hdr)
        hlen = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]; hlen = 16
        elif size == 0:
            size = end - pos
        if size < hlen:
            return
        yield typ, pos, pos + hlen, pos + size
        pos += size


def creation_time(path) -> tuple[float | None, str]:
    """Trả về (epoch, nguồn). epoch=None nếu không đọc được."""
    path = Path(path)
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        moov = next(((s, e) for t, _, s, e in _atoms(f, 0, end) if t == b"moov"), None)
        if moov is None:
            return None, "không thấy moov"
        f.seek(moov[0])
        data = f.read(min(moov[1] - moov[0], 8 * 2**20))
    i = data.find(b"com.apple.quicktime.creationdate")
    if i >= 0:
        m = re.search(rb"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})([+-]\d{2}):?(\d{2})", data[i:])
        if m:
            dt = datetime.fromisoformat(m.group(1).decode() + m.group(2).decode() + ":" + m.group(3).decode())
            return dt.timestamp(), "com.apple.quicktime.creationdate"
    j = data.find(b"mvhd")
    if j >= 4:
        ver = data[j + 4]
        secs = struct.unpack(">Q", data[j + 8:j + 16])[0] if ver == 1 else struct.unpack(">I", data[j + 8:j + 12])[0]
        if secs:
            return (EPOCH_1904 + timedelta(seconds=secs)).timestamp(), "mvhd (UTC)"
    return None, "không có thời gian tạo"


if __name__ == "__main__":
    import sys
    t, src = creation_time(sys.argv[1])
    print(datetime.fromtimestamp(t).isoformat() if t else None, src)
