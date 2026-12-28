"""Passive, deterministic recording. Does not replace any action or detector output."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


def boxrow(d, slot, z, tf, intr):
    left, top, right, bottom = d["bbox"]
    fx, fy, cx, cy = intr
    edge = [round(left) <= 0, round(top) <= 0, round(right) >= 640, round(bottom) >= 480]
    ok = z is not None and 0.5 < z < 5 and right > left and bottom > top
    point = None
    if ok:
        ray = (z, (cx - (left + right) / 2) * z / fx, (cy - (top + bottom) / 2) * z / fy, 1.0)
        point = [sum(float(a) * float(x) for a, x in zip(row, ray)) for row in tf[:2]]
        ok = all(map(math.isfinite, point))
    return dict(
        slot=slot,
        score=d["confidence"],
        bbox=d["bbox"],
        depth=z,
        projected_xy=point if ok else None,
        valid=ok,
        border_ltrb=edge,
        touches_border=any(edge),
    )


class EarlyStopMonitor:
    @staticmethod
    def centre_depth(depth, box, lo, hi):
        # Use the central half of the clipped integer rectangle.
        h, w = depth.shape
        left, top, right, bottom = np.clip(np.rint(box).astype(int), [0, 0, 0, 0], [w, h, w, h])
        if right <= left or bottom <= top:
            return None
        x = (right - left) // 4
        y = (bottom - top) // 4
        patch = depth[top + y : bottom - y, left + x : right - x]
        valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 1)].astype(np.float32, copy=False)
        if not valid.size:
            return None
        metres = valid * float(hi - lo) + float(lo)
        good = metres[(metres > lo) & (metres < hi)]
        if not good.size:
            return None
        return float(np.percentile(good, 50))


class Tape:
    def __init__(self):
        self.path = Path(os.environ["SHADOW_EVIDENCE"]).parent / "h_pre.jsonl"
        self.pending = None
        self.prefix = []
        self.target = None
        self.disabled = None

    def capture(self, policy, img, det, coco_only):
        """Immediately after native predict and before its in-place class/score filters."""
        try:
            step = int(policy._num_steps)
            if self.pending is not None or step != len(self.prefix):
                raise ValueError("duplicate_or_skipped_step")
            if (
                not coco_only
                or getattr(getattr(policy, "_rivet", None), "enabled", False)
                or policy._dataset_type != "hm3d"
            ):
                raise ValueError("not_native_single_coco_query")
            query = policy._target_object
            if self.target is None:
                self.target = query
            if (
                query != self.target
                or not query
                or "|" in query
                or float(policy._coco_threshold) != 0.8
            ):
                raise ValueError("unexpected_query_or_threshold")
            (cam,) = policy._observations_cache["object_map_rgbd"]
            rgb, depth, tf, lo, hi, fx, fy = cam
            if rgb is not img or rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError("camera_or_image")
            dep = np.asarray(depth).squeeze()
            if dep.shape != (480, 640) or (float(lo), float(hi)) != (0.5, 5.0):
                raise ValueError("native_depth_contract")
            focus = 320.0 / math.tan(math.radians(79.0) / 2)
            if not all(math.isfinite(float(f)) and abs(float(f) - focus) <= 0.05 for f in (fx, fy)):
                raise ValueError("unexpected_intrinsics")
            if np.shape(tf) != (4, 4) or not np.isfinite(tf).all():
                raise ValueError("transform")
            if not len(det.phrases) == len(det.boxes) == len(det.logits):
                raise ValueError("unaligned_detection_arrays")
            h, w = rgb.shape[:2]
            all_boxes, boxes, items = [], [], []
            for slot, label in enumerate(det.phrases):
                bbox = (det.boxes[slot] * np.array([w, h, w, h])).tolist()
                confidence = float(det.logits[slot])
                if len(bbox) != 4 or not all(map(math.isfinite, bbox + [confidence])):
                    raise ValueError("invalid_raw_box")
                b = dict(slot=slot, bbox=bbox, confidence=confidence)
                all_boxes.append(dict(b, label=str(label)))
                if label == query:
                    boxes.append(b)
                    d = EarlyStopMonitor.centre_depth(dep, bbox, lo, hi)
                    if d is not None:
                        items.append((slot, confidence, bbox, d))
            valid = np.isfinite(dep) & (dep > 0) & (dep < 1)
            metres = np.where(valid, dep * (hi - lo) + lo, 0).astype(np.float32)
            pos = (
                np.asarray(policy._observations_cache["robot_xy"], dtype=float)
                .reshape(-1)[:2]
                .tolist()
            )
            heading = float(policy._observations_cache["robot_heading"])
            row = dict(
                step=step,
                query=query,
                boxes=boxes,
                all_count=len(all_boxes),
                detections=all_boxes,
                retained_slots=[b["slot"] for b in boxes if b["confidence"] >= 0.8],
                rgb_sha256=_ah(rgb),
                depth_sha256=_ah(metres),
                tf_sha256=_ah(tf),
                normalized_sha256=_ah(dep),
                tf_dtype=str(tf.dtype),
                depth_dtype=str(dep.dtype),
                position=pos,
                gps=[pos[0], -pos[1]],
                heading=heading,
                valid_depth_pixels=int(valid.sum()),
                tf=np.asarray(tf).tolist(),
                intrinsics=[float(fx), float(fy), w / 2, h / 2],
                depth_range=[float(lo), float(hi)],
            )

            byslot = {a[0]: a[-1] for a in items}
            row["boxes"] = [
                boxrow(b, b["slot"], byslot.get(b["slot"]), row["tf"], row["intrinsics"])
                for b in boxes
            ]
            del row["detections"]
            row["camera_xy"] = pos
            row["camera_yaw"] = heading
            row["rgb_sha"] = row.pop("rgb_sha256")
            row["depth_sha"] = row.pop("depth_sha256")
            row["frame_status"] = "ok" if valid.any() else "no_valid_depth"
            self.pending = row
        except Exception as exc:
            self.disabled = repr(exc)[:160]

    def finish(self, policy, mode, action, goal):
        step = int(policy._num_steps)
        row = self.pending
        self.pending = None
        try:
            if row is None or row["step"] != step or step != len(self.prefix):
                raise ValueError("missing capture")
            n = len(policy._object_map.clouds.get(policy._target_object, ()))
            row.update(
                map_points=n,
                map_empty=n == 0,
                no_goal=goal is None,
                goal=None
                if goal is None
                else np.asarray(goal, dtype=float).reshape(-1)[:2].tolist(),
            )
            row["mask_links"] = [
                dict(
                    detector_index=x["detector_index"],
                    mask_sha256=_ah(y),
                    pixels=int(np.count_nonzero(y)),
                )
                for x, y in zip(policy._native_observer.parts, policy._native_observer.masks)
            ]
        except Exception as exc:
            row = {
                "step": step,
                "frame_status": "unknown",
                "error": self.disabled or repr(exc)[:160],
            }
        row.update(
            mode=mode,
            native_action=int(action),
            remaining=500 - step,
            prefix_sha256=hashlib.sha256(_js(self.prefix).encode()).hexdigest(),
        )
        self.last = row
        self.prefix.append(int(action))
        with self.path.open("a") as f:
            f.write(_js(row) + "\n")


def _ah(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _js(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False)
