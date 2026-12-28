"""Synthetic policy tests and a checksum-backed check of the two evaluation panels."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import demo
import evaluate
import train_head
from recovery import geometry, head, history, policy
from recovery.observer import NativeObserver
from recovery.tape import EarlyStopMonitor


class TargetStop(unittest.TestCase):
    def test_alternative_precedes_resweep(self):
        with patch.object(head, "predict", side_effect=AssertionError("unexpected head call")) as f:
            self.assertEqual(demo.decide(0.8, 2.6, 10000, 10, 0.93)["action"], "n1")
            self.assertEqual(demo.decide(0.8, 2.6, 10000, 10, 0.88)["action"], "native")
            f.assert_not_called()

    def test_repeated_pose(self):
        x = dict(eye=[0, 0], heading=0)
        self.assertFalse(geometry.separate(x, x))
        self.assertTrue(geometry.separate(x, dict(eye=[0.1, 0], heading=0)))
        self.assertTrue(geometry.separate(x, dict(eye=[0, 0], heading=np.pi / 6)))
        self.assertFalse(geometry.separate(x, dict(eye=[0, 0], heading=2 * np.pi - 0.01)))

    def test_support_boundary_and_unique_source(self):
        source = dict(method="inserted_xy", step=5, detection_index=0, exact_match_count=1)
        row = dict(
            index=0, submitted=True, inserted_points=400, in_range_points=99, median_xy=[0.5, 0]
        )
        frame = dict(step=5, detections=[row], mask_sha256=["fixture"])
        current = dict(map_source=source, goal=[0.5, 0])
        chosen = dict(eligible=False, reason="no_supported_alternative", source=[5, 0])

        def eligible():
            return NativeObserver.decide_r0(chosen, current, [frame])["eligible"]

        self.assertFalse(eligible())
        row["in_range_points"] = 100
        self.assertTrue(eligible())
        source["exact_match_count"] = 2
        self.assertFalse(eligible())

    def test_frozen_head_both_directions(self):
        for args, result in [((0.6, 1.5, 6200, 2), "native"), ((0.89, 4.0, 1200, 60), "r0")]:
            out = demo.decide(*args)
            self.assertAlmostEqual(sum(out["prob"]), 1)
            self.assertEqual(out["action"], result)
            self.assertEqual(out["prob"][2] > out["prob"][0], result == "r0")

    def test_tie_keeps_stop(self):
        with patch.object(head, "predict", return_value=np.array([0.2, 0.6, 0.2])):
            self.assertEqual(demo.decide(0.89, 4, 1200, 60)["action"], "native")

    def test_map_probe_is_diagnostic(self):
        before = demo.decide(0.89, 4, 1200, 60)
        with patch.object(policy, "probe", side_effect=ValueError("missing")):
            after = demo.decide(0.89, 4, 1200, 60)
        self.assertIsNone(after["probe"])
        self.assertEqual(before["prob"], after["prob"])
        self.assertEqual(before["action"], after["action"])

    def test_incomplete_window_keeps_stop(self):
        out = policy.target(None, {}, [], {}, {}, False, None, None)
        self.assertEqual((out["action"], out["reason"]), ("native", "input_error"))


class ExplorationStop(unittest.TestCase):
    def test_no_future_box_or_invalid_depth(self):
        def frame(step, score, valid=True):
            box = dict(
                slot=0, score=score, bbox=[0, 0, 2, 2], depth=1, projected_xy=[1, 0], valid=valid
            )
            return dict(step=step, frame_status="ok", boxes=[box], rgb_sha="demo")

        rows = [frame(0, 0.6), frame(1, 0.6), frame(2, 0.8, False), frame(3, 0.9)]
        self.assertEqual(history.choose(rows, 2)["S"]["step"], 1)
        self.assertEqual(demo.revisit()["step"], 0)

    def test_center_uses_only_valid_depth(self):
        z = np.zeros((8, 8), dtype=np.float32)
        box = [0, 0, 8, 8]
        self.assertIsNone(EarlyStopMonitor.centre_depth(z, box, 0.5, 5))
        z[3, 4] = 0.5
        self.assertEqual(EarlyStopMonitor.centre_depth(z, box, 0.5, 5), 2.75)

    def test_reserve_one_step_for_stop(self):
        pick = demo.revisit()
        box = dict(pick, valid=True)
        for k, budget in [(8, 48), (490, 9), (499, 0)]:
            row = dict(
                mode="explore",
                no_goal=True,
                map_empty=True,
                step=k,
                frame_status="ok",
                boxes=[box],
                rgb_sha="demo",
                prefix_sha256="test",
                map_points=0,
            )
            obs = SimpleNamespace(choice_seen=False)
            host = SimpleNamespace(_native_observer=obs, _num_steps=k, _pointnav_policy=None)
            with patch.object(history, "Tape"), patch.object(history, "Controller"):
                h = history.History()
                h.latched = True
                h.rows = [dict(frame_status="skip") for _ in range(k)] + [row]
                with patch.object(h, "write"), patch.object(h, "follow", return_value=np.array(0)):
                    h.intercept(host, "explore", np.array(0), None)
                self.assertEqual(h.request["budget"], budget)
                self.assertTrue(obs.choice_seen)


class FittingAndEvidence(unittest.TestCase):
    def test_scene_weights_and_outcome_order(self):
        labels, weights = train_head.targets(["a", "a", "b"], [1, 0, 0], [0, 0, 1])
        np.testing.assert_array_equal(labels, [0, 1, 2])
        np.testing.assert_allclose(weights, [0.75, 0.75, 1.5])

    def test_training_and_inference_scaling(self):
        v = np.eye(3, 2048)
        g = np.arange(18).reshape(3, 6)
        h = np.array([[0, np.nan, 0], [0.5, 0.2, 0.1], [0.5, 0.8, 0.3]])
        x, params = train_head.prepare(v, g, h)
        for i in range(3):
            z = np.concatenate(
                [head.normalize(a[i], key, params) for a, key in [(v, "V"), (g, "G"), (h, "H")]]
            )
            np.testing.assert_allclose(z, x[i], atol=1e-14)

    def test_paired_and_historical_are_distinct(self):
        all_rows = evaluate.load()
        paired = [r for r in all_rows if r.group != "G3"]
        self.assertEqual(evaluate.metrics(paired)[:5], (1500, 790, 838, 73, 25))
        self.assertEqual(evaluate.metrics(all_rows)[:5], (2000, 1045, 1112, 99, 32))
        self.assertEqual(sum(r.outside_011 for r in paired if r.gain == 1), 54)

    def test_g2_matches_shared_routes(self):
        comparisons = evaluate.g2_comparisons(evaluate.load())
        self.assertEqual(evaluate.metrics(comparisons["off"])[:5], (500, 284, 290, 12, 6))
        self.assertEqual(evaluate.metrics(comparisons["m"])[:5], (500, 291, 290, 6, 7))
        self.assertEqual(evaluate.metrics(comparisons["v"])[:5], (500, 288, 290, 3, 1))
        self.assertEqual(evaluate.metrics(comparisons["h0"])[:5], (500, 280, 290, 18, 8))
        self.assertEqual(sum(r.steps_b - r.steps_a for r in comparisons["m"]), 2306)


if __name__ == "__main__":
    unittest.main()
