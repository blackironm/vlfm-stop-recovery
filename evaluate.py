"""Recompute the comparison from the released endpoint table. No simulator or network."""

import argparse
import csv
import hashlib
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "results" / "episodes.csv"
TABLE_SHA256 = "1a297fbb028e05d716ae6901f0769ae89a67eb6bd2ec4aa92f70029f78094231"
BRANCHES = ("n1", "r0", "s")
G2_SOURCE = SOURCE.with_name("g2_resweep.csv")
G2_SHA256 = "4bfc49ee998aa1db269b837179594516aee10e8dd8d1dab115304e940f5d118b"


@dataclass(frozen=True)
class Outcome:
    group: str
    scene: str
    category: str
    a: int
    b: int
    spl_a: float
    spl_b: float
    steps_a: int | None
    steps_b: int
    branch: str
    outside_011: int | None

    @property
    def gain(self):
        return self.b - self.a


def load():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != TABLE_SHA256:
        raise ValueError("The endpoint table does not match the release")
    rows = []
    with SOURCE.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            o = Outcome(
                r["group"],
                r["scene"],
                r["category"],
                int(r["a"]),
                int(r["b"]),
                float(r["spl_a"]),
                float(r["spl_b"]),
                int(r["steps_a"]) if r["steps_a"] else None,
                int(r["steps_b"]),
                r["branch"],
                int(r["outside_011"]) if r["outside_011"] else None,
            )
            if (
                o.a not in (0, 1)
                or o.b not in (0, 1)
                or not (0 <= o.spl_a <= o.a and 0 <= o.spl_b <= o.b)
            ):
                raise ValueError("Invalid endpoint")
            if o.group == "G3":
                if o.steps_a is not None or o.branch != "historical" or o.outside_011 is not None:
                    raise ValueError("G3 cannot contribute contemporary action or path evidence")
            elif (
                o.steps_a is None
                or (o.gain and o.branch not in BRANCHES)
                or (not o.a and o.outside_011 not in (0, 1))
            ):
                raise ValueError("Missing paired evidence")
            rows.append(o)
    if Counter(r.group for r in rows) != {g: 500 for g in ("G0", "G1", "G2", "G3")}:
        raise ValueError("Unexpected group sizes")
    return rows


def metrics(rows):
    n = len(rows)
    a = sum(r.a for r in rows)
    b = sum(r.b for r in rows)
    win = sum(r.gain == 1 for r in rows)
    loss = sum(r.gain == -1 for r in rows)
    return (
        n,
        a,
        b,
        win,
        loss,
        100 * (b - a) / n,
        math.fsum(r.spl_a for r in rows) / n,
        math.fsum(r.spl_b for r in rows) / n,
    )


def g2_comparisons(rows):
    """Compare frozen B to controls. Reuse a measured resweep only when requested.

    Each returned pair has the control on side a and frozen B on side b.
    Other actions are shared. Blank potential outcomes stay unknown.
    """
    if hashlib.sha256(G2_SOURCE.read_bytes()).hexdigest() != G2_SHA256:
        raise ValueError("The G2 table does not match the release")
    g2 = [r for r in rows if r.group == "G2"]
    with G2_SOURCE.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    eligible = {int(x["g2_row"]): x for x in records}
    if (
        len(records) != 276
        or len(eligible) != len(records)
        or not set(eligible) <= set(range(1, len(g2) + 1))
    ):
        raise ValueError("Invalid G2 join")
    controls = {k: [] for k in ("off", "m", "v", "h0")}
    for i, row in enumerate(g2, 1):
        x = eligible.get(i)
        native = (row.a, row.spl_a, row.steps_a)
        resweep = None
        if x is not None:
            measured = any(int(x[k]) for k in ("vgh", "m", "v", "h0"))
            if measured != bool(x["success"]) or row.branch in ("n1", "s"):
                raise ValueError("Unexpected resweep evidence")
            resweep = (int(x["success"]), float(x["spl"]), int(x["steps"])) if measured else None
            expected = resweep if int(x["vgh"]) else native
            if expected != (row.b, row.spl_b, row.steps_b):
                raise ValueError("Frozen outcome does not match the observed route")
        elif row.branch == "r0":
            raise ValueError("Missing eligible action")
        for k, pairs in controls.items():
            endpoint = (row.b, row.spl_b, row.steps_b)
            if x is not None:
                endpoint = resweep if k != "off" and int(x[k]) else native
            if endpoint is None:
                raise ValueError("A requested route has no observation")
            a, spl, steps = endpoint
            pairs.append(replace(row, a=a, spl_a=spl, steps_a=steps))
    return controls


def interval_function(rows):
    """Keep all starts from a shared scene together in every paired draw."""
    import numpy as np

    scenes = sorted({r.scene for r in rows})
    if len(scenes) != 20:
        raise ValueError("Unexpected scene count")
    draws = np.random.default_rng(100).integers(0, 20, (100_000, 20), dtype=np.int64)

    def interval(part):
        sizes = np.array([sum(r.scene == s for r in part) for s in scenes])
        gains = np.array([sum(r.gain for r in part if r.scene == s) for s in scenes])
        n = sizes[draws].sum(axis=1)
        valid = n > 0
        values = 100 * gains[draws].sum(axis=1)[valid] / n[valid]
        lo, hi = np.quantile(values, [0.025, 0.975])
        return f" [{lo:+.2f}, {hi:+.2f}]"

    return interval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap", action="store_true", help="Also compute scene intervals with NumPy"
    )
    option = parser.parse_args()
    rows = load()
    interval = interval_function(rows) if option.bootstrap else None
    paired = [r for r in rows if r.group != "G3"]
    print("A = VLFM local reproduction    B = frozen recovery    G3 = historical A")
    print(
        "panel           n   A    B      SR A -> SR B     win loss   dSR(pp)      SPL A -> SPL B"
        + ("     95% scene interval (pp)" if interval else "")
    )

    def line(label, part, ci=True):
        n, a, b, win, loss, delta, sa, sb = metrics(part)
        extra = interval(part) if interval and ci else ""
        print(
            f"{label:12s} {n:4d} {a:4d} {b:4d}   {100 * a / n:5.2f}% -> {100 * b / n:5.2f}%"
            f"  {win:3d} {loss:3d}   {delta:+6.2f}      {sa:.5f} -> {sb:.5f} {extra}".rstrip()
        )

    for group in ("G0", "G1", "G2", "G3"):
        line(group, [r for r in rows if r.group == group])
    line("G0-G1", [r for r in rows if r.group in ("G0", "G1")])
    line("paired", paired)
    line("all", rows)
    print("\nFull coverage by category, including historical G3")
    for cat in sorted({r.category for r in rows}):
        line(cat, [r for r in rows if r.category == cat], ci=False)
    line("excl. sofa", [r for r in rows if r.category != "sofa"])
    line("excl. plant", [r for r in rows if r.category != "plant"])
    print("\nContemporary G0-G2 only, without sofa")
    line("excl. sofa", [r for r in paired if r.category != "sofa"])
    print("\nFirst changed action, G0-G2 only. Path accounting, not independent ablations.")
    for name in BRANCHES:
        part = [r for r in paired if r.branch == name]
        n, a, b, wins, losses, *_ = metrics(part)
        print(f"{name:3s}   changed={n:3d}   win={wins:2d}   loss={losses:2d}   net={b - a:+3d}")
    rescued = [r for r in paired if r.gain == 1]
    outside = sum(r.outside_011 for r in rescued)
    avg = sum(r.steps_b - r.steps_a for r in paired) / len(paired)
    print(f"Paired rescues outside 0.11 m on every A pre-action position: {outside}/{len(rescued)}")
    print(f"Mean additional actions per paired start: {avg:+.2f}")
    print("\nG2 route reuse, N1 and S fixed. Columns now compare control -> frozen B.")
    for k, part in g2_comparisons(rows).items():
        line("R0 " + k.upper(), part)


if __name__ == "__main__":
    main()
