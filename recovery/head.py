"""The deployed three-class head. Class order is loss, tie, gain."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("single_head.npz")
SHA256 = "dfbbeea11ced78ed9124656e22a07d68edf0aeeaf400c68b3d1afb4f0a523d68"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def identity(rgb, mask):
    def h(x):
        return hashlib.sha256(np.ascontiguousarray(x).tobytes()).digest()

    require(
        rgb.shape == (480, 640, 3)
        and rgb.dtype == np.uint8
        and mask.shape == (480, 640)
        and mask.dtype == np.bool_,
        "image_format",
    )
    return hashlib.sha256(h(rgb) + h(mask)).hexdigest()


def source_metric(mask, depth_m, intrinsics):
    require(depth_m.shape == mask.shape == (480, 640) and mask.dtype == np.bool_, "geometry")
    fx, fy, cx, cy = np.asarray(intrinsics).reshape(-1)
    require(fx > 0 and fy > 0 and np.isfinite([fx, fy, cx, cy]).all(), "intrinsics")
    v, u = np.where(np.isfinite(depth_m) & (depth_m > 0) & mask)
    require(len(v) >= 16, "valid_depth")
    d = depth_m[v, u].astype("f8")
    side = (cx - u) * d / fx
    theta = np.arctan2(np.median(side), np.median(d))
    return float(np.quantile(d * np.cos(theta) + side * np.sin(theta), 0.5)), int(mask.sum())


def unit(x):
    v = np.asarray(x)
    require(v.shape == (2048,) and v.dtype == np.float16 and np.isfinite(v).all(), "invalid_fg")
    v = v.astype("f8")
    n = np.linalg.norm(v)
    require(n > 0, "empty_fg")
    return v / n


def normalize(x, g, w):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != ({"V": 2048, "G": 6, "H": 3}[g],):
        raise ValueError("shape_" + g)
    mu = w[g + "_mean"]
    sd = w[g + "_scale"]
    if g == "V":
        if not np.isfinite(a).all() or abs(np.linalg.norm(a) - 1) > 1e-8:
            raise ValueError("invalid_V")
        return (a - mu) / sd if sd > 0 else np.zeros_like(a)
    if g == "G" and not np.isfinite(a).all():
        raise ValueError("invalid_G")
    if g == "H" and (
        not np.isfinite(a[[0, 2]]).all()
        or a[0] < 0
        or a[2] < 0
        or (a[0] > 0 and not np.isfinite(a[1]))
        or (a[0] == 0 and (not np.isnan(a[1]) or a[2] != 0))
    ):
        raise ValueError("invalid_H")
    ok = (sd > 0) & np.isfinite(a)
    v = np.zeros_like(a)
    v[ok] = np.clip((a[ok] - mu[ok]) / sd[ok], -3, 3)
    return v / np.sqrt(len(v))


@lru_cache(maxsize=1)
def load():
    """Load the seven arrays, including the fitted centering and scaling parameters."""
    from io import BytesIO

    data = WEIGHTS.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA256, "weight digest differs")
    with np.load(BytesIO(data), allow_pickle=False) as file:
        params = {k: file[k] for k in file.files}
    require(params["theta"].shape == (2058, 3), "head shape")
    for a in params.values():
        a.setflags(write=False)
    return params


def predict(v, g, h):
    """v is a unit vector. An absent history has h = [0, None, 0]."""
    w = load()
    z = np.concatenate([normalize(x, n, w) for x, n in ((v, "V"), (g, "G"), (h, "H"))])
    theta = w["theta"]
    score = z @ theta[:-1] + theta[-1]
    require(score.shape == (3,) and np.isfinite(score).all(), "invalid logits")
    p = np.exp(score - score.max())
    p /= p.sum()
    return p
