"""Gather observed masks and depth, memoizing the visual tower only for this decision."""

import hashlib
import json
import os
import socket
import struct
import time
from pathlib import Path

import numpy as np

from . import head
from .policy import target


def read_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        item = sock.recv(n - len(buf))
        if not item:
            raise ConnectionError("closed")
        buf.extend(item)
    return bytes(buf)


def encode(rgb, mask, key, deadline):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(max(0.01, deadline - time.monotonic()))
        s.connect(os.environ["VGH_SOCKET"])
        s.sendall(rgb.tobytes() + np.packbits(mask).tobytes())
        n = struct.unpack("!I", read_exact(s, 4))[0]
        if not 2 <= n <= 16384:
            raise ValueError("header")
        h = json.loads(read_exact(s, n))
        if not h["ok"] or h["key"] != key:
            raise ValueError("visual_key_or_encode")
        v = np.frombuffer(read_exact(s, 4096), dtype="<f2").copy()
    if time.monotonic() > deadline:
        raise TimeoutError()
    return h, v


def resolve(before, current, offer, policy, selected, r0):
    begin = time.monotonic()
    calls = []
    memo = {}
    stats = []
    errors = []
    items = {r["step"]: (r, a) for r, roles, a in before.choice_frames}

    def raw(k):
        row, a = items[k[0]]
        (order,) = [ii for ii, r in enumerate(row["detections"]) if r["index"] == k[1]]
        rgb = a["v0_rgb"]
        mask = a["v0_instances"][order].squeeze() > 0
        key = head.identity(rgb, mask)
        return rgb, mask, key, a

    def lookup(k):
        rgb, mask, key, a = raw(k)
        if key not in memo:
            try:
                h, v = encode(rgb, mask, key, begin + 30.0)
                b = v.tobytes()
                if hashlib.sha256(b).hexdigest() != h["fg_sha256"]:
                    raise ValueError("fg_digest")
                root = Path(before.out).parent / "decision_fg"
                root.mkdir(exist_ok=True)
                with (root / (key + ".f16")).open("xb") as out:
                    out.write(b)
                memo[key] = (h, v)
                calls.append(h)
            except Exception as exc:
                errors.append(type(exc).__name__)
                raise
        h, v = memo[key]
        out = dict(ref=k, key=key, encoded_key=h["key"], fg_valid=True, fg_mean=v)
        if list(k) == [current["map_source"]["step"], current["map_source"]["detection_index"]]:
            out["middle_m"], out["mask_pixels"] = head.source_metric(
                mask, a["v0_depth"], a["v0_intrinsics"]
            )
        stats.append(dict(ref=k, key=key, fg_sha256=h["fg_sha256"]))
        return out

    complete = (
        len(items) == len(before.choice_frames)
        and max(items) == current["step"]
        and all(
            len(r["detections"]) == len(a.get("v0_instances", []))
            and len(a["v0_rgb"]) == 480
            and a["v0_step"] == t
            and a["v0_depth"].shape == (480, 640)
            for t, (r, a) in items.items()
        )
    )
    p = target(policy, current, offer, selected, r0, complete, raw, lookup)
    p.update(
        step=current["step"],
        prefix_sha256=current["prefix_sha256"],
        window=sorted(items),
        seconds=time.monotonic() - begin,
        lookups=stats,
        calls=calls,
        errors=errors,
    )
    return p
