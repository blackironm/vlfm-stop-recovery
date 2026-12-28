"""One private same-host CUDA worker. No episode identifiers, prompts or disk cache."""

import gc
import hashlib
import json
import os
import socket
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from recovery.head import identity

from .encoder import Encoder


def send(s, x):
    b = json.dumps(x, allow_nan=False, separators=(",", ":")).encode()
    s.sendall(struct.pack("!I", len(b)) + b)


def serve():
    begin = time.monotonic()
    model = Encoder()
    gc.collect()
    assert torch.cuda.device_count() == 1
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()
    gpu = {r.split(",")[0].strip() for r in rows if int(r.split(",")[1]) == os.getpid()}
    if gpu != {os.environ["CUDA_VISIBLE_DEVICES"]}:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the full GPU UUID for this process")
    path = Path(os.environ["VGH_SOCKET"])
    os.umask(0o077)
    if not path.is_absolute() or any(
        p.exists() for p in (path, path.with_suffix(".ready"), path.with_suffix(".stop"))
    ):
        raise ValueError("Use a fresh absolute socket path in a private directory.")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
        sock.listen(2)
        sock.settimeout(1.0)
        print(
            json.dumps(
                dict(
                    gpu=list(gpu),
                    seconds=time.monotonic() - begin,
                    loaded_bytes=torch.cuda.memory_allocated(),
                    free=torch.cuda.mem_get_info()[0],
                )
            ),
            flush=True,
        )
        path.with_suffix(".ready").write_text("ok")
        while not path.with_suffix(".stop").exists():
            try:
                c, _ = sock.accept()
            except socket.timeout:
                continue
            with c:
                try:
                    c.settimeout(30)
                    t = time.monotonic()
                    n = 480 * 640
                    data = bytearray()
                    while len(data) < 3 * n + n // 8:
                        chunk = c.recv(3 * n + n // 8 - len(data))
                        if not chunk:
                            raise ConnectionError()
                        data.extend(chunk)
                    rgb = np.frombuffer(data, dtype=np.uint8, count=3 * n).reshape(480, 640, 3)
                    mask = (
                        np.unpackbits(np.frombuffer(data, dtype=np.uint8, offset=3 * n))
                        .reshape(480, 640)
                        .astype(bool)
                    )
                    key = identity(rgb, mask)
                    torch.cuda.reset_peak_memory_stats()
                    v = model.encode(rgb, mask)
                    if not v["valid"]:
                        raise ValueError(v.get("reason"))
                    b = v["fg_mean"].numpy().tobytes()
                    assert len(b) == 4096
                    h = dict(
                        ok=True,
                        key=key,
                        fg_sha256=hashlib.sha256(b).hexdigest(),
                        count=v["fg_count"],
                        seconds=time.monotonic() - t,
                        peak_bytes=torch.cuda.max_memory_allocated(),
                        free_bytes=torch.cuda.mem_get_info()[0],
                    )
                    send(c, h)
                    c.sendall(b)
                    print(json.dumps(h), flush=True)
                except Exception as exc:
                    print("ERROR", repr(exc), flush=True)
                    try:
                        send(c, dict(ok=False, error=type(exc).__name__))
                    except OSError:
                        pass


if __name__ == "__main__":
    serve()
