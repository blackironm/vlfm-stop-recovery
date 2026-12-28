"""Verify the two source trees and the NumPy-only goal lookup without Habitat."""

import importlib.util
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from integration.prepare import BASE, OVERLAY, REPLACED, ROOT, prepare


def object_map(folder):
    # Only point selection is exercised. No masks, 3-D clustering or rendering.
    file = folder / "vlfm/mapping/object_point_cloud_map.py"
    spec = importlib.util.spec_from_file_location("object_map_for_test", file)
    module = importlib.util.module_from_spec(spec)
    unused = {name: Mock() for name in ("cv2", "open3d", "vlfm.utils.geometry_utils")}
    with patch.dict(sys.modules, unused):
        spec.loader.exec_module(module)
    instance = module.ObjectPointCloudMap(erosion_size=5)
    instance.reset()
    instance.clouds["couch"] = np.array(
        [[0.5, 0, 0.3, 1], [1.25, 0, 0.3, 1], [2.0, 0, 0.3, 1]], dtype=float
    )
    return instance


class NavigationSource(unittest.TestCase):
    def test_two_separate_hosts(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "hosts"
            prepare(work)
            a, b = work / "A", work / "B"
            self.assertFalse((a / "recovery").exists())
            self.assertEqual(
                (b / "recovery/single_head.npz").read_bytes(),
                (ROOT / "recovery/single_head.npz").read_bytes(),
            )
            changed = {
                p.relative_to(a).as_posix()
                for p in a.rglob("*")
                if p.is_file() and p.read_bytes() != (b / p.relative_to(a)).read_bytes()
            }
            self.assertEqual(changed, set(REPLACED))
            with self.assertRaises(FileExistsError):
                prepare(work)

    @unittest.skipUnless(shutil.which("git"), "Git is optional for ZIP readers")
    def test_overlay_matches_patch(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name in REPLACED:
                (work / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(BASE / name, work / name)
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", str(ROOT / "integration/vlfm.patch")],
                cwd=work,
                check=True,
            )
            for name in REPLACED:
                self.assertEqual((work / name).read_bytes(), (OVERLAY / name).read_bytes())

    def test_resweep_changes_query_not_stored_points(self):
        native, modified = object_map(BASE), object_map(OVERLAY)
        xy = np.zeros(2)
        np.testing.assert_equal(native.get_best_object("couch", xy), [0.5, 0])
        np.testing.assert_equal(modified.get_best_object("couch", xy), [0.5, 0])
        # The candidate exactly on the radius is excluded, too.
        alt = modified.get_best_object("couch", xy, excluded_xy=[[0.5, 0]], exclusion_radius=0.75)
        np.testing.assert_equal(alt, [2, 0])
        empty = modified.get_best_object(
            "couch", xy, excluded_xy=[[0.5, 0], [2, 0]], exclusion_radius=0.75
        )
        self.assertEqual(empty.size, 0)
        np.testing.assert_equal(native.clouds["couch"], modified.clouds["couch"])
        np.testing.assert_equal(modified.get_best_object("couch", xy), [0.5, 0])


if __name__ == "__main__":
    unittest.main()
