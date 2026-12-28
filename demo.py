"""CPU-only inputs for tracing the three possible interventions at a proposed STOP.

All observations below are synthetic. The loaded VGH parameters are the actual
frozen model. The independent table in results/ is never used by the policy.
"""

from types import SimpleNamespace

import numpy as np

from recovery import geometry, history, policy
from recovery.observer import NativeObserver


class Map:
    """Tiny read-only cloud for the optional remaining-point diagnostic."""

    def __init__(self, distance):
        self.cloud = np.array([[distance, 0.0, 0.0, 1.0]])

    def has_object(self, target):
        return True

    def get_target_cloud(self, target):
        return self.cloud


def decide(distance, depth, pixels, age, alternative=None):
    """Replay a pre-STOP request with an optional pair of independent detections."""
    step = 80
    src = step - age
    source = dict(method="inserted_xy", step=src, detection_index=0, exact_match_count=1)
    current = dict(step=step, position=[0.0, 0.0], goal=[distance, 0.0], map_source=source)
    frames = []
    rows = []

    def detect(t, center, eye, score):
        det = dict(
            index=0,
            submitted=True,
            inserted_points=320,
            in_range_points=200,
            median_xy=center,
            logit=score,
        )
        frames.append(dict(step=t, detections=[det], mask_sha256=["fixture"]))
        rows.extend(geometry.collect(t, eye, 0.0, [det]))

    detect(src, [distance, 0.0], [distance - depth, 0.0], 0.88)
    if alternative is not None:
        detect(76, [1.95, 0.0], [-0.2, 0.0], alternative)
        detect(77, [2.05, 0.0], [0.0, 0.0], alternative)

    selected = geometry.choose(rows, current["position"], current["goal"], source)
    r0 = NativeObserver.decide_r0(selected, current, frames)
    host = SimpleNamespace(_object_map=Map(distance), _target_object="query")

    def raw(ref):
        return None, None, "fixture", None

    def lookup(ref):
        # Replace the expensive visual server with a deterministic 2048-D test vector.
        fg = np.random.default_rng(100).standard_normal(2048).astype(np.float16)
        return dict(
            ref=ref,
            key="fixture",
            encoded_key="fixture",
            fg_mean=fg,
            middle_m=depth,
            mask_pixels=pixels,
        )

    result = policy.target(host, current, rows, selected, r0, True, raw, lookup)
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def revisit():
    """Two observed boxes in a trajectory that ends with empty-map exploration."""

    def frame(t, score):
        return dict(
            step=t,
            rgb_sha="fixture",
            frame_status="ok",
            mode="explore",
            no_goal=True,
            map_empty=True,
            boxes=[
                dict(
                    valid=True,
                    slot=0,
                    score=score,
                    depth=2.0,
                    bbox=[20, 20, 90, 130],
                    projected_xy=[2.0, 0.0],
                )
            ],
        )

    frames = [frame(0, 0.64), frame(1, 0.51)]
    if history.stopempty(frames[-1]):
        return history.choose(frames, cut=1)["S"]


def main():
    print("Synthetic pre-STOP examples | frozen VGH parameters | CPU")
    for label, fields in [
        ("supported alternative", (0.8, 2.6, 10000, 10, 0.93)),
        ("tied confidence", (0.8, 2.6, 10000, 10, 0.88)),
        ("no alternative, example 1", (0.6, 1.5, 6200, 2)),
        ("no alternative, example 2", (0.89, 4.0, 1200, 60)),
    ]:
        out = decide(*fields)
        detail = ""
        if "prob" in out:
            loss, tie, gain = out["prob"]
            detail = f"   loss={loss:.4f} tie={tie:.4f} gain={gain:.4f}"
        print(f"{label:28s} -> {out['action']:<6s}{detail}")
    pick = revisit()
    print(
        f"empty-map exploration        -> s       history step={pick['step']} score={pick['score']}"
    )


if __name__ == "__main__":
    main()
