"""Visual-similarity grouping (proxy for 'same road segment / same shooting session').

The Hue photos carry no route metadata, so images that look alike (same road, same pothole shot
from several angles, burst shots) are clustered together and later kept on the SAME side of the
train/validation split. Refactored from the old project's group_images.py.

Features: ImageNet ResNet18 embedding (torchvision) or, as fallback, colour-layout + HSV histogram.
Clustering: average-linkage on cosine distance, then oversized clusters are split.
NOTE for the paper: these are visual groups, not verified street names.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from PIL import Image

from .common import load_image


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def features_basic(paths) -> np.ndarray:
    rows = []
    for p in paths:
        im = load_image(p).resize((96, 96), Image.BILINEAR)
        small = np.asarray(im.resize((12, 12), Image.BILINEAR), dtype=np.float32).reshape(-1) / 255.0
        small -= small.mean()
        hsv = np.asarray(im.convert("HSV"), dtype=np.float32).reshape(-1, 3)
        h, _ = np.histogramdd(hsv, bins=(8, 4, 4), range=((0, 256), (0, 256), (0, 256)))
        h = h.reshape(-1) / max(h.sum(), 1.0)
        rows.append(np.concatenate([_l2norm(small[None])[0], np.sqrt(h)]))
    return _l2norm(np.asarray(rows, dtype=np.float32))


def features_cnn(paths) -> np.ndarray:
    import torch
    import torchvision
    from torchvision import transforms

    torch.manual_seed(0)
    weights = torchvision.models.ResNet18_Weights.DEFAULT
    model = torchvision.models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()  # CPU on purpose: deterministic, and 400 images take ~1 minute
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    out, batch = [], []
    with torch.no_grad():
        for i, p in enumerate(paths):
            batch.append(tf(load_image(p)))
            if len(batch) == 32 or i == len(paths) - 1:
                out.append(model(torch.stack(batch)).numpy())
                batch = []
    return _l2norm(np.concatenate(out).astype(np.float32))


def compute_features(paths, mode: str = "auto"):
    if mode in ("auto", "cnn"):
        try:
            return features_cnn(paths), "cnn-resnet18"
        except Exception as e:  # no torch / no internet for weights
            if mode == "cnn":
                raise
            print(f"[group_images] CNN features unavailable ({type(e).__name__}: {e}); using basic features")
    return features_basic(paths), "basic-colour-layout"


def _cosine_dist(x):
    d = 1.0 - x @ x.T
    np.fill_diagonal(d, 0.0)
    return np.clip(d, 0.0, 2.0)


def average_linkage(dist: np.ndarray, n_groups: int) -> np.ndarray:
    n = dist.shape[0]
    n_groups = max(1, min(n_groups, n))
    D = dist.astype(np.float64).copy()
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    active = np.ones(n, dtype=bool)
    members = [[i] for i in range(n)]
    for _ in range(n - n_groups):
        sub = np.where(active[:, None] & active[None, :], D, np.inf)
        i, j = divmod(int(np.argmin(sub)), n)
        if i > j:
            i, j = j, i
        new = (D[i] * size[i] + D[j] * size[j]) / (size[i] + size[j])
        D[i, :] = new
        D[:, i] = new
        D[i, i] = np.inf
        size[i] += size[j]
        members[i].extend(members[j])
        active[j] = False
        D[j, :] = np.inf
        D[:, j] = np.inf
    labels = np.empty(n, dtype=int)
    k = 0
    for i in range(n):
        if active[i]:
            labels[members[i]] = k
            k += 1
    return labels


def split_oversized(X, labels, max_group: int):
    labels = labels.copy()
    for _ in range(6):
        big = [g for g, c in Counter(labels.tolist()).items() if c > max_group]
        if not big:
            break
        nxt = labels.max() + 1
        for g in big:
            idx = np.where(labels == g)[0]
            sub = average_linkage(_cosine_dist(X[idx]), int(np.ceil(len(idx) / max_group)))
            for s in range(1, sub.max() + 1):
                labels[idx[sub == s]] = nxt
                nxt += 1
    return labels


def visual_groups(paths, n_groups: int, max_group: int, mode: str = "auto"):
    """Return (labels array, feature_mode)."""
    X, used = compute_features(paths, mode)
    labels = average_linkage(_cosine_dist(X), n_groups)
    if max_group > 0:
        labels = split_oversized(X, labels, max_group)
    return labels, used
