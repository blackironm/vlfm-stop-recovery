"""B only. Route from native evidence and a single immutable binding, never from A."""

import hashlib
import math

import numpy as np

from . import geometry, head


def probe(policy, r0):
    """Record the M comparator for offline audits only."""
    target = policy._target_object
    if not policy._object_map.has_object(target):
        raise ValueError("empty_query")
    centers = np.asarray(r0["centers"], dtype=np.float64)
    if centers.shape != (2, 2) or r0["radius_m"] != 0.75:
        raise ValueError("centers")
    cloud = policy._object_map.get_target_cloud(target).copy()
    distance = np.linalg.norm(cloud[:, :2, None] - centers.T[None, :, :], axis=1)
    count = int(np.all(distance > 0.75, axis=1).sum())
    return dict(
        centers=r0["centers"],
        source=r0["source"],
        query_points=len(cloud),
        remaining_points=count,
        excluded_points=len(cloud) - count,
        m=int(count > 0),
    )


def target(policy, current, rows, selected, r0, complete, raw, lookup):
    """Evaluate N1 first. If an eligible pair loses on confidence, keep STOP.

    Only the no-alternative case can reach the learned R0 head. The supplied
    raw and lookup callbacks read cached observations from this arm.
    """
    out = dict(method="VGH", action="native", reason="no_eligible_action", probe=None)
    try:
        if not complete:
            raise ValueError("window_incomplete")
        if not selected.get("source"):
            return out
        step = int(current["step"])
        source = tuple(selected["source"])
        rr = {geometry.key(x): x for x in rows}
        if len(rr) != len(rows) or len({k[0] for k in rr}) > 10:
            raise ValueError("window_keys")
        src = rr[source]
        if any(k[0] < 0 or k[0] > step for k in rr):
            raise ValueError("window_timing")
        if selected["eligible"]:
            best = max(rr[tuple(k)]["confidence"] for k in selected["keys"])
            out.update(
                reason="n1_detector",
                margin=best - src["confidence"],
                action="n1" if best > src["confidence"] else "native",
            )
            return out
        if not r0["eligible"]:
            return out
        if source != tuple(r0["source"]):
            raise ValueError("source")
        try:
            out["probe"] = probe(policy, r0)
        except Exception as e:
            out["probe_failure"] = str(e)
        refs = geometry.selection(rows, selected)
        if tuple(refs[0]) != source:
            raise ValueError("source_order")
        keys = []
        seen = set()
        out["keys"] = keys
        for k in refs:
            rgb, mask, key, _ = raw(k)
            if key in seen:
                continue
            seen.add(key)
            keys.append((k, key))
        vectors = []
        for k, key in keys:
            item = lookup(k)
            if item["key"] != item["encoded_key"] or item["key"] != key or item["ref"] != k:
                raise ValueError("encode_key")
            vectors.append(head.unit(item["fg_mean"]))
            if k == source:
                depth = item["middle_m"]
                pixels = item["mask_pixels"]
                if not (math.isfinite(depth) and depth > 0 and pixels > 0):
                    raise ValueError("source_geometry")
        v = vectors[0]
        # The count of remaining map points is deliberately absent from G and H.
        g = [
            src["confidence"],
            math.log1p(depth),
            math.log1p(pixels),
            math.dist(current["position"], selected["base"]),
            math.log1p(step - src["step"]),
            500 - step,
        ]
        h = [
            math.log1p(len(keys) - 1),
            float(np.mean([x @ v for x in vectors[1:]])) if len(keys) > 1 else None,
            max((math.dist(rr[k]["eye"], src["eye"]) for k, _ in keys[1:]), default=0.0),
        ]
        out.update(G=g, H=h, V_sha=hashlib.sha256(v.tobytes()).hexdigest())
        prob = head.predict(v, g, h)
        out.update(
            action="r0" if prob[2] > prob[0] else "native",
            reason="VGH" if out["probe"] is not None else "map_independent",
            prob=prob.tolist(),
            margin=float(prob[2] - prob[0]),
        )
        return out
    except Exception as e:
        out.update(action="native", reason="input_error", error=repr(e))
        return out
