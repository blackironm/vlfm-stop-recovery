"""Export two separate source trees without Git, networking, models or a simulator."""

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "baseline"
OVERLAY = ROOT / "integration" / "overlay"
REPLACED = (
    "vlfm/policy/base_objectnav_policy.py",
    "vlfm/mapping/object_point_cloud_map.py",
)
RECOVERY = (
    "recovery/__init__.py",
    "recovery/bridge.py",
    "recovery/geometry.py",
    "recovery/head.py",
    "recovery/history.py",
    "recovery/observer.py",
    "recovery/pointnav.py",
    "recovery/policy.py",
    "recovery/tape.py",
    "recovery/single_head.npz",
    "integration/__init__.py",
    "integration/encoder.py",
    "integration/worker.py",
)


def sources():
    """Read the explicit upstream list. Local assets beside it are never copied."""
    manifest = (BASE / "SHA256SUMS").read_text(encoding="ascii")
    files = {}
    for line in manifest.splitlines():
        digest, name = line.split("  ", 1)
        src = BASE / name
        if not src.resolve().is_relative_to(BASE) or src.is_symlink() or name in files:
            raise ValueError(f"Unexpected source path: {name}")
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Upstream file changed: {name}")
        files[name] = src
    if len(files) != 47 or not set(REPLACED).issubset(files):
        raise ValueError("Incomplete upstream file list")
    files["README.md"] = BASE / "README.md"
    modified = files.copy()
    modified.update({name: OVERLAY / name for name in REPLACED})
    modified.update({name: ROOT / name for name in RECOVERY})
    return {"A": files, "B": modified}


def prepare(out):
    trees = sources()
    for src in {src for tree in trees.values() for src in tree.values()}:
        if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(ROOT):
            raise ValueError(f"Invalid source: {src.name}")
    out.mkdir(parents=True, exist_ok=False)
    for variant, files in trees.items():
        for name, src in files.items():
            dest = out / variant / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            if name.endswith(".sh"):
                dest.chmod(0o755)
    return {name: len(files) for name, files in trees.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out", type=Path, nargs="?", default=ROOT / "runs" / "hosts", help="New output directory"
    )
    out = parser.parse_args().out.resolve()
    if out.exists():
        parser.error(f"{out} already exists. Choose a new output directory.")
    sizes = prepare(out)
    for name, count in sizes.items():
        print(f"{out / name}  ({count} files)")
    print("Source only. Habitat, services, scenes and large weights remain external.")


if __name__ == "__main__":
    main()
