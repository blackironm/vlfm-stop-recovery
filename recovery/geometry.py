"""Choose one geometric alternative to a native VLFM stop.

Only RGB-D sensor metadata and the observed map insertion history are used.
The choice is fixed before reading model scores so that several decision rules
can share the same closed-loop counterfactual. No masking of native goals on
the way to the first stop, no category-specific branches, no global task IDs.
"""

import math
from itertools import combinations


def key(item):
    return (int(item["step"]), int(item["index"]))


def collect(step, position, heading, detections):
    rows = []
    for d in detections:
        if not d.get("submitted") or not d.get("inserted_points") or not d.get("median_xy"):
            continue
        xy = list(map(float, d["median_xy"][:2]))
        if not all(math.isfinite(x) for x in xy):
            continue
        rows.append(
            dict(
                step=int(step),
                index=int(d["index"]),
                center=xy,
                inserted=int(d["inserted_points"]),
                support=int(d.get("in_range_points", 0)),
                confidence=float(d["logit"]),
                eye=list(map(float, position[:2])),
                heading=float(heading),
            )
        )
    return rows


def separate(a, b):
    # One point seen again while immobile is insufficient. Distinct orientations
    # can stabilize a projection, but do not count as independent physical IDs.
    da = a["heading"] - b["heading"]
    return math.dist(a["eye"], b["eye"]) >= 0.10 or abs(
        math.atan2(math.sin(da), math.cos(da))
    ) >= math.radians(15.0)


def choose(rows, robot, goal, source, radius=0.75, stop_radius=0.9):
    default = {"eligible": False}
    if goal is None:
        return dict(default, reason="no_native_candidate")
    if not source or source.get("method") != "inserted_xy" or source.get("exact_match_count") != 1:
        return dict(default, reason="no_unique_source")
    uid = int(source["step"]), int(source["detection_index"])
    current = [v for v in rows if key(v) == uid]
    if len(current) != 1:
        return dict(default, reason="source_unavailable")
    p = list(map(float, robot[:2]))
    q = list(map(float, goal[:2]))
    default.update(source=list(uid), base=q, source_row=current[0])
    eligible = []
    for v in rows:
        if key(v) == uid or v["support"] < 100:
            continue
        if math.dist(v["center"], q) <= radius:
            continue
        eligible.append(v)
    offers = []
    eligible.sort(key=key)
    for a, b in combinations(eligible, 2):
        if a["step"] == b["step"] or not separate(a, b):
            continue
        if math.dist(a["center"], b["center"]) > radius:
            continue
        xy = [(x + y) / 2 for x, y in zip(a["center"], b["center"])]
        dist = math.dist(xy, p)
        if math.dist(xy, q) <= radius or dist <= stop_radius or dist > 3.0:
            continue
        selected = {}
        for r in eligible:
            gap = math.dist(r["center"], xy)
            if gap > radius:
                continue
            order = (gap, -r["support"], key(r))
            t = r["step"]
            if t not in selected or order < selected[t][0]:
                selected[t] = (order, r)
        # Avoid pairing two labels from the same frame or counting a repeated
        # identical position several times. Keep the proposed pair explicit.
        selected[a["step"]] = (None, a)
        selected[b["step"]] = (None, b)
        group = [a, b]
        for i in sorted(selected, reverse=True):
            v = selected[i][1]
            if all(separate(v, w) and v["step"] != w["step"] for w in group):
                group.append(v)
        # Rank by repeat support, then by distance to the robot. Target detector
        # confidence is held out for a separate decision control.
        rank = (-len(group), dist, math.dist(a["center"], b["center"]), key(a), key(b))
        offers.append(
            (
                rank,
                dict(
                    center=xy,
                    distance=dist,
                    keys=[list(key(a)), list(key(b))],
                    corroborating=[list(key(v)) for v in group],
                    views=len(group),
                ),
            )
        )
    if not offers:
        return dict(default, reason="no_supported_alternative", single=len(eligible))
    offers.sort(key=lambda x: x[0])
    return {
        **default,
        **offers[0][1],
        "eligible": True,
        "reason": "repeated_surface",
        "offers": len(offers),
    }


def selection(rows, p):
    centres = [p["base"], p["source_row"]["center"]]
    take = [
        x
        for x in rows
        if x["support"] >= 100 and min(math.dist(x["center"], a) for a in centres) <= 0.75
    ]
    first = p["source_row"]
    kept = [first]
    for x in sorted(
        (x for x in take if key(x) != key(first)), key=lambda x: (-x["support"], key(x))
    ):
        if all(x["step"] != y["step"] and separate(x, y) for y in kept):
            kept.append(x)
    return [key(x) for x in kept]
