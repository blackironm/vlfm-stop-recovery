"""Bind observed map points to detections, snapshot the STOP window, and execute N1/R0."""

import copy
import hashlib
import json
import os
from collections import deque
from pathlib import Path

import numpy as np

from .geometry import choose, collect


def guarded(fn):
    def call(self, *args):
        if self.out is None:
            return
        try:
            fn(self, *args)
        except Exception as exc:
            print(
                "[EVIDENCE_ERROR] "
                + json.dumps(dict(site="native." + fn.__name__, error=repr(exc))),
                flush=True,
            )

    return call


def vector(x):
    return None if x is None else np.asarray(x, dtype=float).reshape(-1)[:2].tolist()


def emit(tag, data):
    print("[" + tag + "] " + json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)


def cloud(p):
    return p._object_map.clouds.get(p._target_object, ())


class NativeObserver:
    def __init__(self):
        self.out = os.environ.get("SHADOW_EVIDENCE")
        self.choice_frames = None
        self.r0_active = None
        self.choice_seen = False
        self.choice_goal = None
        self.choice_used = 0
        self.r0_query = None
        self.prefix = []
        self.first = None
        self.last_goal = None
        self.last_frame = None
        self.goal_frame = None
        self.source_frame = None
        self.first_frames = {}
        self.tail = deque(maxlen=10)
        self.insertions = deque(maxlen=40)
        self.sources = []
        self.prev_goal = None
        self.last_source = None

    @guarded
    def start(self, p):
        self.parts, self.masks = [], []
        self.goal = None
        self.initial_count = len(cloud(p))
        self._pending = None

    @guarded
    def detection(self, p, detections, idx, bbox, mask):
        self._pending = None
        m = np.asarray(mask).squeeze() > 0
        if m.ndim != 2:
            raise ValueError("detector mask shape")
        entry = dict(
            index=len(self.parts),
            detector_index=int(idx),
            bbox=np.asarray(bbox).tolist(),
            phrase=str(detections.phrases[idx]),
            logit=float(detections.logits[idx]),
            mask_pixels=int(m.sum()),
            submitted=False,
            inserted_points=0,
        )
        self.parts.append(entry)
        self.masks.append(m)
        self._pending = (idx, len(cloud(p)), entry)

    @guarded
    def inserted(self, p, idx):
        # Observe the exact rows appended by this invocation before update_explored.
        # Recomputing DBSCAN or point subsampling would consume policy randomness.
        ix, before, entry = self._pending
        if ix != idx:
            raise ValueError("detector order")
        entry["submitted"] = True
        added = cloud(p)[before:]
        entry["inserted_points"] = len(added)
        if len(added):
            xy = np.asarray(added[:, :2]).copy()
            entry.update(
                in_range_points=int(np.count_nonzero(added[:, 3] == 1)),
                median_xy=np.median(xy, axis=0).tolist(),
            )
            self.sources.append((int(p._num_steps), entry["index"], xy, xy.min(0), xy.max(0)))

    @guarded
    def selected(self, p, goal):
        self.goal = vector(goal)
        self.map_count = len(cloud(p))

    def source(self, goal, step):
        # Provenance is a diagnostic on coordinates, never an instance binding.
        # Include old insertions: native hysteresis can keep a stale XY target.
        if goal is None:
            return None
        if goal == self.prev_goal and (not self.sources or self.sources[-1][0] != step):
            return self.last_source
        pt = np.asarray(goal, dtype=float)
        closest, best = float("inf"), None
        exact = []
        for t, slot, xy, lo, hi in reversed(self.sources):
            if np.any(pt < lo - closest) or np.any(pt > hi + closest):
                continue
            delta = xy - pt
            dist = float(np.sqrt(np.einsum("ij,ij->i", delta, delta).min()))
            if dist == 0:
                exact.append([t, slot])
            if dist < closest:
                closest, best = dist, (t, slot)
        if best is None:
            return dict(method="no_recorded_insertion", step=None, detection_index=None)
        return dict(
            method="inserted_xy" if exact else "nearest_prior_insertion",
            step=best[0],
            detection_index=best[1],
            distance_m=closest,
            exact_match_count=len(exact),
            recent_matches=exact[:4],
            binding=False,
        )

    def lookup(self, step):
        if step is None:
            return None
        if step in self.first_frames:
            return self.first_frames[step]
        for item in (self.source_frame, self.goal_frame, self.last_frame):
            if item is not None and item[0]["step"] == step:
                return item
        for item in reversed(self.insertions):
            if item[0]["step"] == step:
                return item
        for item in reversed(self.tail):
            if item[0]["step"] == step:
                return item
        return None

    def snapshot(self, p, row):
        cameras = p._observations_cache["object_map_rgbd"]
        if len(cameras) != 1:
            raise ValueError("single camera required")
        rgb, depth, tf, lo, hi, fx, fy = cameras[0]
        h, w = rgb.shape[:2]
        if np.asarray(depth).squeeze().shape != (h, w):
            raise ValueError("depth size")
        union = np.asarray(p._object_masks) > 0
        # Store only a bounded set of candidate observations in memory until the
        # true terminal action is known. No image writes for discarded steps.
        return (
            row,
            rgb.copy(),
            np.asarray(depth).squeeze().copy(),
            np.asarray(tf).copy(),
            (float(lo), float(hi), float(fx), float(fy)),
            union,
            self.masks,
        )

    @guarded
    def action(self, p, mode, action):
        step = int(p._num_steps)
        act = int(action)
        prefix = hashlib.sha256(json.dumps(self.prefix, separators=(",", ":")).encode()).hexdigest()
        self.prefix.append(act)
        if len(self.prefix) != step + 1:
            raise ValueError("prefix mismatch")
        goal = self.goal
        src = self.source(goal, step)
        robot = vector(p._observations_cache["robot_xy"])
        heading = float(p._observations_cache["robot_heading"])
        distance = float(np.linalg.norm(np.subtract(goal, robot))) if goal is not None else None
        record = dict(
            step=step,
            action=act,
            mode=mode,
            target=p._target_object,
            goal=goal,
            position=robot,
            heading=heading,
            prefix_sha256=prefix,
            map_source=src,
            detector_count=len(self.parts),
            detections=self.parts,
            inserted_points=sum(d["inserted_points"] for d in self.parts),
            map_points_before=self.initial_count,
            map_points=self.map_count,
            first_candidate=goal is not None and self.first is None,
            goal_changed=goal != self.prev_goal,
            goal_distance_m=distance,
            called_stop=bool(p._called_stop),
            previous_goal_step=self.last_goal,
        )
        current = self.snapshot(p, record)
        self.tail.append(current)
        if record["inserted_points"]:
            self.insertions.append(current)
        if record["first_candidate"]:
            self.first = step
            if self.last_frame is not None:
                self.first_frames[step - 1] = self.last_frame
        if self.first is not None and step <= self.first + 1:
            self.first_frames[step] = current
        if goal is not None:
            self.last_goal = step
            self.goal_frame = current
            self.source_frame = self.lookup(src.get("step"))
            record["source_frame_cached"] = self.source_frame is not None
        self.prev_goal, self.last_source = goal, src
        self.last_frame = current
        if self.choice_frames is None:
            emit("NATIVE_STEP", record)
            if self.r0_active is not None:
                self.log_r0(record)
        if act == 0 or step == 499:
            self.flush(step, act)

    def flush(self, terminal_step, action):
        keep = {}

        def add(item, role):
            if item is None:
                return
            t = item[0]["step"]
            if t not in keep and len(keep) >= 10:
                return
            keep.setdefault(t, (item, []))[1].append(role)

        add(self.last_frame, "stop" if action == 0 else "timeout")
        if self.first is not None:
            for d, tag in (
                (-1, "before_first_candidate"),
                (0, "first_candidate"),
                (1, "after_first_candidate"),
            ):
                add(self.first_frames.get(self.first + d), tag)
        add(self.source_frame, "last_goal_map_source")
        add(self.goal_frame, "last_goal")
        for step in (terminal_step - 1, terminal_step - 2):
            add(self.lookup(step), "terminal_context")
        if self.insertions:
            add(self.insertions[-1], "last_insertion")
        for item in reversed(self.tail):
            if item[0]["detector_count"]:
                add(item, "late_detection")
        for item in reversed(self.tail):
            add(item, "tail")
        for number, step in enumerate(sorted(keep)):
            item, roles = keep[step]
            self.persist(item, roles, number, terminal_step, action)

    @guarded
    def persist(self, item, roles, number, terminal_step, action):
        row, rgb, depth, tf, lens, union, masks = item
        lo, hi, fx, fy = lens
        step = row["step"]
        h, w = rgb.shape[:2]
        native_depth = np.where(
            np.isfinite(depth) & (depth > 0) & (depth < 1), depth * (hi - lo) + lo, 0
        ).astype(np.float32)
        arrays = dict(
            v0_step=step,
            v0_rgb=rgb,
            v0_mask=union,
            v0_union=union,
            v0_tf=tf,
            v0_intrinsics=np.array([fx, fy, w // 2, h // 2]),
            v0_depth=native_depth,
            v0_depth_range=np.array([lo, hi]),
        )
        # Store per-detection insertion metadata with the actual independent masks.
        # A missing median (no insert) is represented by NaN in NPZ, null in JSON.
        parts = row["detections"]
        if len(parts) != len(masks):
            raise ValueError("N0 indices")
        if masks:
            arrays["v0_instances"] = np.stack(masks)
        arrays["v0_inserted_points"] = np.asarray(
            [p["inserted_points"] for p in parts], dtype=np.int32
        )
        arrays["v0_in_range_points"] = np.asarray(
            [p.get("in_range_points", 0) for p in parts], dtype=np.int32
        )
        arrays["v0_median_xy"] = np.asarray(
            [p.get("median_xy", [np.nan, np.nan]) for p in parts], dtype=np.float64
        ).reshape(-1, 2)
        if self.choice_frames is not None:
            self.choice_frames.append((row, list(roles), arrays))
            return
        visible = bool(union.any())
        view = dict(
            step=step,
            slot=0,
            roles=roles,
            actual_input=False,
            bound=False,
            primary=False,
            mask_available=visible,
            visible=visible,
            detector_snapshot=True,
            detections=row["detections"],
            multi_detection=len(masks) > 1,
            single_detection=len(masks) == 1,
            mask_missing_reason=None if visible else ("empty_mask" if masks else "no_detection"),
        )
        kind = "native" if step != terminal_step else ("stop" if action == 0 else "timeout")
        name = "native_%04d.npz" % step
        event = dict(
            event="entry",
            kind=kind,
            step=step,
            index=number,
            decision="observe" if kind == "native" else kind,
            reason=roles[0],
            views=[view],
            bound=[],
            bound_support=None,
            bound_subtype=None,
            recovered_slot=None,
            primary_slots=[],
            primary_slot=None,
            fusion_slots=[],
            frames=[step],
            response=dict(
                mode=row["mode"],
                action=row["action"],
                map_source=row["map_source"],
                last_goal_step=self.last_goal,
                last_goal_source=self.goal_frame[0]["map_source"] if self.goal_frame else None,
            ),
            initial_response=None,
            protected=False,
            artifact=name,
            prefix_sha256=row["prefix_sha256"],
            metadata_only=False,
            retention="saved",
            goal=row["goal"],
            target=row["target"],
            position=row["position"],
            heading=row["heading"],
            timeout_s=None,
        )
        out = Path(self.out)
        out.mkdir(parents=True, exist_ok=True)
        temp = out / (name + ".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        temp.replace(out / name)
        emit("EVIDENCE_FRAME", event)

    @staticmethod
    def decide_r0(selected, current, frames):
        src = current.get("map_source") or {}
        decision = dict(
            eligible=False,
            reason="no_unique_source",
            centers=None,
            radius_m=0.75,
            source=None,
            in_range_points=None,
            source_mask_sha256=None,
        )
        if src.get("method") != "inserted_xy" or src.get("exact_match_count") != 1:
            return decision
        # This index addresses the per-frame detection list, not the detector's raw index.
        t, j = src["step"], src["detection_index"]
        decision.update(source=[t, j], reason="source_unavailable")
        matching = [f for f in frames if f["step"] == t]
        if len(matching) != 1:
            return decision
        frame = matching[0]
        detections = [d for d in frame["detections"] if d.get("index") == j]
        if len(detections) != 1:
            return decision
        d = detections[0]
        if not d.get("submitted") or not d.get("inserted_points"):
            return decision
        if 0 <= j < len(frame["mask_sha256"]):
            decision["source_mask_sha256"] = frame["mask_sha256"][j]
        # The total number appended can include distant points. The original
        # insertion record counts only rows whose in-range flag is exactly 1.
        support = d.get("in_range_points")
        decision.update(in_range_points=support, inserted_points=d["inserted_points"])
        if (
            selected.get("reason") != "no_supported_alternative"
            or selected.get("eligible") is not False
        ):
            decision["reason"] = selected.get("reason", "not_no_supported_alternative")
            return decision
        if selected.get("source") != [t, j]:
            decision["reason"] = "source_mismatch"
            return decision
        if support is None or support < 100:
            decision["reason"] = "insufficient_in_range_points"
            return decision
        centers = np.asarray([current["goal"], d["median_xy"]], dtype=np.float64)
        if centers.shape != (2, 2) or not np.isfinite(centers).all():
            decision["reason"] = "invalid_centers"
            return decision
        decision.update(eligible=True, reason="no_supported_alternative", centers=centers.tolist())
        return decision

    def filtered_query(self, policy, position):
        # Only this specific native arm is supported. The map's own function
        # copies the in-range-preferred target cloud before applying exclusions.
        if getattr(getattr(policy, "_rivet", None), "enabled", False):
            raise RuntimeError("R0 requires native VLFM")
        state = self.r0_active
        m = policy._object_map
        target = policy._target_object
        radius = state["radius_m"]
        centers = np.asarray(state["centers"], dtype=np.float64)
        audit = dict(
            raw_points=len(cloud(policy)),
            query_points=0,
            excluded_points=0,
            remaining_points=0,
            excluded_by_center=[0, 0],
        )
        self.r0_query = audit
        if not m.has_object(target):
            return None
        # Counts are observational and use the same native query pool. Do not
        # call get_best_object twice, rerun DBSCAN or consume sampling state.
        pool = m.get_target_cloud(target)
        distances = np.linalg.norm(pool[:, :2, None] - centers.T[None, :, :], axis=1)
        remaining = int(np.all(distances > radius, axis=1).sum())
        audit.update(
            query_points=len(pool),
            excluded_points=len(pool) - remaining,
            remaining_points=remaining,
            excluded_by_center=(distances <= radius).sum(axis=0).tolist(),
        )
        goal = m.get_best_object(target, position, excluded_xy=centers, exclusion_radius=radius)
        return None if len(goal) == 0 else goal

    def log_r0(self, row):
        state = self.r0_active
        centers = np.asarray(state["centers"], dtype=np.float64)

        def distances(xy):
            if xy is None:
                return None
            return np.linalg.norm(centers - np.asarray(xy, dtype=np.float64), axis=1).tolist()

        step, action = row["step"], row["action"]
        first = step == state["step"]
        pos = row["position"]
        emit(
            "R0_ROUTE",
            dict(
                step=step,
                attempt_step=state["step"],
                first=first,
                source=state["source"],
                centers=state["centers"],
                radius_m=state["radius_m"],
                filter=self.r0_query,
                position=pos,
                heading=row["heading"],
                goal=row["goal"],
                map_source=row["map_source"],
                action=action,
                mode=row["mode"],
                prefix_sha256=row["prefix_sha256"],
                called_stop=row["called_stop"],
                position_distances_m=distances(pos),
                goal_distances_m=distances(row["goal"]),
                attempt_displacement_m=float(np.linalg.norm(np.subtract(pos, state["position"]))),
                same_step_stop=first and action == 0,
                changed_initial_action=first and action != 0,
                terminal=action == 0 or step == 499,
            ),
        )

    @staticmethod
    def save_choice(base, proposal):
        tmp = base / "choice.json.part"
        tmp.write_text(json.dumps(proposal, allow_nan=False, indent=2) + "\n", encoding="utf8")
        tmp.replace(base / "choice.json")

    def native_offer(self, policy, observations, mode, original, goal):
        if self.choice_seen or mode != "navigate" or int(original.item()) != 0:
            return original, mode, goal
        self.choice_seen = True
        try:
            # Flush a copy to arrays without adding the unused STOP to the live history.
            before = copy.copy(self)
            before.prefix = self.prefix.copy()
            before.tail = self.tail.copy()
            before.first_frames = self.first_frames.copy()
            before.insertions = self.insertions.copy()
            before.choice_frames = []
            before.action(policy, mode, 0)
            step = int(policy._num_steps)
            assert before.choice_frames and before.last_frame[0]["step"] == step
            current = before.last_frame[0]
            offer = []
            for raw, slots, _ in before.choice_frames:
                offer.extend(
                    collect(raw["step"], raw["position"], raw["heading"], raw["detections"])
                )
            selected = choose(offer, current["position"], current["goal"], current["map_source"])
            frames = []
            base = Path(self.out).parent
            (base / "choice").mkdir(exist_ok=True)
            for raw, roles, parts in before.choice_frames:
                tag = "native_%04d.npz" % raw["step"]

                def sig(a):
                    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

                with (base / "choice" / tag).open("xb") as f:
                    np.savez_compressed(f, **parts)
                frames.append(
                    dict(
                        file=tag,
                        roles=roles,
                        sha256={k: sig(a) for k, a in parts.items()},
                        mask_sha256=[sig(a) for a in parts.get("v0_instances", ())],
                        **{
                            k: raw[k]
                            for k in (
                                "step",
                                "detections",
                                "position",
                                "heading",
                                "goal",
                                "map_source",
                            )
                        },
                    )
                )
            r0 = self.decide_r0(selected, current, frames)
            from .bridge import resolve

            decision = resolve(before, current, offer, policy, selected, r0)
            arm = decision["action"]
            switched = (arm == "r0" and r0["eligible"]) or (arm == "n1" and selected["eligible"])
            decision["applied"] = bool(switched)
            (base / "online.json").write_text(
                json.dumps(decision, allow_nan=False), encoding="utf8"
            )
            emit("VGH_GATE", decision)
            proposal = dict(
                step=step,
                mode=mode,
                original_action=0,
                frames=frames,
                inputs=offer,
                proposal=selected,
                switched=switched,
                r0=r0,
                **{
                    k: current[k]
                    for k in (
                        "position",
                        "heading",
                        "goal",
                        "map_source",
                        "prefix_sha256",
                        "called_stop",
                    )
                },
            )
            # Commit the raw request before any rerouting. The old proposal is
            # preserved even when its original eligible flag is false.
            self.save_choice(base, proposal)
        except Exception as exc:
            emit("N1_ERROR", dict(step=int(policy._num_steps), cause=repr(exc)))
            return original, mode, goal

        if switched and arm == "n1":
            emit(
                "N1_PROPOSAL", {k: v for k, v in proposal.items() if k not in ("frames", "inputs")}
            )
            self.choice_goal = np.array(selected["center"], dtype=np.float64)
            policy._called_stop = False
            action = self.follow_choice(policy)
            return action, "n1_navigate", goal
        action = original
        if switched:
            self.r0_active = dict(
                step=step,
                position=current["position"],
                source=r0["source"],
                centers=r0["centers"],
                radius_m=r0["radius_m"],
            )
            # Clear only native candidate hysteresis and the abandoned STOP.
            # PointNav retains its usual old-goal comparison / reset policy.
            policy._object_map.last_target_coord = None
            policy._called_stop = False
            goal = policy._get_target_object_location(policy._observations_cache["robot_xy"])
            self.selected(policy, goal)
            if goal is None:
                mode = "explore"
                action = policy._explore(observations)
            else:
                mode = "navigate"
                action = policy._pointnav(goal[:2], stop=True)

        actual = int(action.item())
        r0.update(
            actual_action=actual,
            actual_mode=mode,
            next_goal=vector(goal),
            action_changed=actual != 0,
            same_step_stop=bool(switched and actual == 0),
        )
        self.save_choice(base, proposal)
        emit("N1_PROPOSAL", {k: v for k, v in proposal.items() if k not in ("frames", "inputs")})
        return action, mode, goal

    def follow_choice(self, policy):
        assert (
            self.choice_goal is not None and self.choice_used < 24 and int(policy._num_steps) < 500
        )
        # Leave native map maintenance/selection untouched. The control goal is separate.
        xy = vector(policy._observations_cache["robot_xy"])
        center = self.choice_goal
        action = policy._pointnav(center.copy(), stop=True)
        a = int(action.item())
        self.choice_used += int(a != 0)
        why = (
            "pointnav_stop"
            if a == 0
            else (
                "step_limit"
                if int(policy._num_steps) == 499
                else "return_to_native"
                if self.choice_used == 24
                else "following"
            )
        )
        emit(
            "N1_ROUTE",
            dict(
                step=int(policy._num_steps),
                action=a,
                native_map_goal=self.goal,
                center=vector(center),
                position=xy,
                distance=float(np.linalg.norm(np.asarray(xy) - center)),
                non_stop=self.choice_used,
                reason=why,
            ),
        )
        if a == 0 or self.choice_used >= 24:
            self.choice_goal = None
        return action
