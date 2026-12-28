"""One episode. Read only cached native sensors and the already returned YOLO frames."""

import hashlib
import json
import math

import numpy as np

from .pointnav import Controller, center
from .tape import Tape


def choose(rows, cut):
    pts = []
    for r in rows[: cut + 1]:
        if r["frame_status"] != "ok":
            continue
        for b in r["boxes"]:
            if not b["valid"]:
                continue
            pts.append(
                dict(
                    step=r["step"],
                    slot=b["slot"],
                    score=b["score"],
                    bbox=b["bbox"],
                    depth=b["depth"],
                    projected_xy=b["projected_xy"],
                    rgb_sha=r["rgb_sha"],
                    age=cut - r["step"],
                )
            )
    pts.sort(key=lambda b: (-b["score"], -b["step"], b["slot"]))
    if not pts:
        return dict(S=None, valid=0, cut=cut)
    x = pts[0]
    return dict(S=x, valid=len(pts), cut=cut)


def stopempty(r):
    return r["mode"] == "explore" and r["no_goal"] and r["map_empty"]


class History:
    def __init__(self):
        self.tape = Tape()
        self.rows = []
        self.latched = False
        self.route = None
        self.used = 0
        self.bad = False

    def capture(self, *args):
        if not self.latched:
            self.tape.capture(*args)

    def record(self, policy, mode, tensor, goal):
        if self.latched:
            return
        self.tape.finish(policy, mode, int(tensor.item()), goal)
        row = self.tape.last
        self.bad |= "error" in row
        self.rows.append(row)
        if int(tensor.item()) == 0:
            self.latched = True

    def intercept(self, policy, mode, original, goal):
        # Original goal STOP already handled through the existing N1/R0 observer.
        obs = policy._native_observer
        if (
            self.route is not None
            or obs.choice_seen
            or not self.latched
            or self.bad
            or mode != "explore"
            or goal is not None
            or int(original.item()) != 0
        ):
            return original, mode
        r = self.rows[-1]
        k = int(policy._num_steps)
        if not stopempty(r) or r["step"] != k or len(self.rows) != k + 1:
            return original, mode
        pick = choose(self.rows, k)["S"]
        request = dict(
            step=k,
            prefix_sha256=r["prefix_sha256"],
            proposed=0,
            selection=pick,
            budget=min(48, 499 - k),
            map_points=r["map_points"],
        )
        if pick is None:
            self.write("s_request.json", request)
            return original, mode
        assert 0 <= k <= 499 and not getattr(getattr(policy, "_rivet", None), "enabled", False)
        self.goal = center(pick["projected_xy"])
        # Same Controller.decide as the frozen environment replay; no reseeding or second policy.
        ctl = Controller(policy._pointnav_policy)
        self.write("s_request.json", request)
        ctl.reset()
        self.route = ctl
        self.request = request
        obs.choice_seen = True
        policy._called_stop = False
        return self.follow(policy), "s_navigate"

    def write(self, name, d):
        with (self.tape.path.parent / name).open("x") as f:
            json.dump(d, f, sort_keys=True, allow_nan=False)

    def follow(self, policy):
        k = int(policy._num_steps)
        assert k == self.request["step"] + self.used <= 499 and self.route is not None
        assert policy._native_observer.choice_seen and policy._native_observer.r0_active is None
        assert policy._native_observer.choice_goal is None
        c = policy._observations_cache
        raw = c["nav_depth"][0].detach().cpu().numpy()
        xy = [float(x) for x in c["robot_xy"][:2]]
        yaw = float(c["robot_heading"])
        if self.used == self.request["budget"]:
            a = 0
            info = dict(source="forced_cap" if self.used == 48 else "forced_budget")
        else:
            a, info = self.route.decide(
                dict(nav_depth=raw, episodic_xy=xy, yaw=yaw), self.goal, first=self.used == 0
            )
        assert a in (0, 1, 2, 3)
        row = dict(
            step=k,
            action=a,
            xy=xy,
            yaw=yaw,
            raw_depth_sha=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
            point_distance_m=math.dist(xy, self.goal),
            nonstop_before=self.used,
            immediate=(a == 0 and self.used == 0),
            forced=info["source"].startswith("forced_"),
            **info,
        )
        with (self.tape.path.parent / "s_trace.jsonl").open("a") as f:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        self.used += int(a != 0)
        policy._called_stop = bool(a == 0)
        return policy._stop_action.new_full(policy._stop_action.shape, a)
