"""Offline augmentation, applied ONLY to training images, AFTER the train/val split.

The four operations described in the paper: rotation, brightness, blur, noise.
Every augmented copy is generated from (data_seed, image_id, copy index) -> identical across
training seeds, configurations and Kaggle sessions.
"""
from __future__ import annotations

import hashlib
import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DEFAULT_AUG = {
    "rotation_deg": 15.0, "p_rotation": 0.7,
    "brightness": 0.25, "p_brightness": 0.8,
    "blur_radius_max": 1.5, "p_blur": 0.4,
    "noise_sigma_max": 8.0, "p_noise": 0.4,
    "min_visible": 0.45,   # drop a rotated box if less than 45% of it stays inside the image
}


# Cấu hình tăng cường cho dữ liệu bổ sung TN4: 4 phép cũ + nhòe chuyển động
TN4_AUG = {**DEFAULT_AUG, "p_motion_blur": 0.5, "motion_blur_min": 0.008, "motion_blur_max": 0.035}


def motion_blur(img: Image.Image, length: int, angle_deg: float) -> Image.Image:
    """Nhòe chuyển động thẳng: tích chập với vệt dài `length` pixel theo góc `angle_deg` (0° = ngang)."""
    import cv2
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    k /= max(k.sum(), 1e-6)
    a = cv2.filter2D(np.asarray(img), -1, k, borderType=cv2.BORDER_REFLECT)
    return Image.fromarray(a)


def blur_negative(img: Image.Image, rng: random.Random):
    """Ảnh NỀN bị nhòe mạnh như khung hình video khi xe rung / chạy nhanh (TN4-3). Chỉ dùng cho ảnh KHÔNG có ổ gà:
    nhãn giữ rỗng -> dạy mô hình rằng vệt nhòe, mảng mờ, vệt tối kéo dài KHÔNG phải ổ gà.

    Khác với nhòe nhẹ trong TN4_AUG (áp cho cả ảnh có ổ gà, ổ gà vẫn nhìn rõ): ở đây vệt nhòe dài 4–10% cạnh ảnh,
    có thể kèm mất nét (defocus) và rung xoay nhẹ – mức mà ổ gà trên ảnh thật cũng không còn nhận ra được.
    """
    ops = []
    w, h = img.size
    if rng.random() < 0.6:   # rung: xoay + dịch nhẹ
        ang = rng.uniform(-6, 6)
        img = img.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=(114, 114, 114),
                         translate=(rng.uniform(-0.03, 0.03) * w, rng.uniform(-0.03, 0.03) * h))
        ops.append(f"shake{ang:+.1f}")
    length = max(5, int(round(max(w, h) * rng.uniform(0.04, 0.10))))
    ang = rng.uniform(0, 180) if rng.random() < 0.35 else rng.uniform(60, 120)
    img = motion_blur(img, length, ang)
    ops.append(f"mblur{length}@{ang:.0f}")
    if rng.random() < 0.4:   # mất nét
        r = rng.uniform(1.5, 4.0)
        img = img.filter(ImageFilter.GaussianBlur(r))
        ops.append(f"defocus{r:.1f}")
    if rng.random() < 0.6:
        f = 1 + rng.uniform(-0.3, 0.3)
        img = ImageEnhance.Brightness(img).enhance(f)
        ops.append(f"bri{f:.2f}")
    return img, ops


def copy_rng(data_seed: int, image_id: str, k: int) -> random.Random:
    h = hashlib.sha256(f"{data_seed}|{image_id}|{k}".encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def _rotate_boxes(boxes, angle_deg, w, h, min_visible):
    """Rotate normalised YOLO boxes around the image centre; return enclosing axis-aligned boxes."""
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    cx, cy = w / 2, h / 2
    out = []
    for c, xc, yc, bw, bh in boxes:
        x1, y1, x2, y2 = (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        # PIL rotates counter-clockwise for positive angles (y axis pointing down)
        rp = [(cx + (x - cx) * ca + (y - cy) * sa, cy - (x - cx) * sa + (y - cy) * ca) for x, y in pts]
        xs, ys = [p[0] for p in rp], [p[1] for p in rp]
        nx1, ny1, nx2, ny2 = min(xs), min(ys), max(xs), max(ys)
        full = (nx2 - nx1) * (ny2 - ny1)
        cx1, cy1, cx2, cy2 = max(nx1, 0), max(ny1, 0), min(nx2, w), min(ny2, h)
        if cx2 - cx1 < 2 or cy2 - cy1 < 2 or full <= 0:
            continue
        if (cx2 - cx1) * (cy2 - cy1) / full < min_visible:
            continue
        out.append((c, (cx1 + cx2) / 2 / w, (cy1 + cy2) / 2 / h, (cx2 - cx1) / w, (cy2 - cy1) / h))
    return out


def augment(img: Image.Image, boxes, rng: random.Random, cfg: dict | None = None):
    """Return (augmented RGB image, boxes, description of applied ops)."""
    cfg = {**DEFAULT_AUG, **(cfg or {})}
    ops = []
    w, h = img.size
    if rng.random() < cfg["p_rotation"]:
        ang = rng.uniform(-cfg["rotation_deg"], cfg["rotation_deg"])
        img = img.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=(114, 114, 114))
        boxes = _rotate_boxes(boxes, ang, w, h, cfg["min_visible"])
        ops.append(f"rot{ang:+.1f}")
    if rng.random() < cfg["p_brightness"]:
        f = 1 + rng.uniform(-cfg["brightness"], cfg["brightness"])
        img = ImageEnhance.Brightness(img).enhance(f)
        ops.append(f"bri{f:.2f}")
    if rng.random() < cfg["p_blur"]:
        r = rng.uniform(0.3, cfg["blur_radius_max"])
        img = img.filter(ImageFilter.GaussianBlur(r))
        ops.append(f"blur{r:.2f}")
    if rng.random() < cfg["p_noise"]:
        s = rng.uniform(2.0, cfg["noise_sigma_max"])
        nrng = np.random.default_rng(rng.randrange(2 ** 32))
        a = np.asarray(img, dtype=np.float32) + nrng.normal(0, s, (h, w, 3))
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        ops.append(f"noise{s:.1f}")
    # Nhòe chuyển động (TN4): mô phỏng ảnh chụp từ xe máy đang chạy / máy rung. Mặc định TẮT (p=0) nên các
    # thí nghiệm cũ (Giai đoạn 0–3) không đổi. Độ dài vệt tính theo cạnh dài ảnh (ổn định với mọi độ phân giải).
    if rng.random() < cfg.get("p_motion_blur", 0.0):
        length = max(3, int(round(max(w, h) * rng.uniform(cfg.get("motion_blur_min", 0.008),
                                                          cfg.get("motion_blur_max", 0.035)))))
        ang = rng.uniform(0, 180) if rng.random() < 0.3 else rng.uniform(65, 115)  # chủ yếu theo chiều dọc (xe tiến)
        img = motion_blur(img, length, ang)
        ops.append(f"mblur{length}@{ang:.0f}")
    if not ops:  # guarantee the copy differs from the original
        f = 1 + rng.choice([-1, 1]) * rng.uniform(0.1, cfg["brightness"])
        img = ImageEnhance.Brightness(img).enhance(f)
        ops.append(f"bri{f:.2f}")
    return img, boxes, ops
