"""Torch-free unittest tests for constraint-based threshold selection in
calibrate_thresholds.py (recall floor + benign-FPR ceiling, not F-beta alone)."""

from __future__ import annotations

import unittest

import calibrate_thresholds as ct

GRID = [round(0.01 + i * 0.01, 10) for i in range(99)]


def _examples(pos_scores, benign_scores, other_neg_scores=()):
    examples, flags = [], []
    for i, s in enumerate(pos_scores):
        examples.append((True, float(s), 1.0, f"pos{i}", "explicit")); flags.append(False)
    for i, s in enumerate(benign_scores):
        examples.append((False, float(s), 1.0, f"ben{i}", "explicit")); flags.append(True)
    for i, s in enumerate(other_neg_scores):
        examples.append((False, float(s), 1.0, f"oth{i}", "explicit")); flags.append(False)
    return examples, flags


class ConstrainedSelectionTests(unittest.TestCase):
    def test_label_config_mapping(self):
        self.assertEqual(ct.recall_floor_for("data_exfiltration", 0.75, 0.90), 0.90)
        self.assertEqual(ct.recall_floor_for("tool_abuse", 0.75, 0.90), 0.90)
        self.assertEqual(ct.recall_floor_for("instruction_override", 0.75, 0.90), 0.75)
        self.assertEqual(ct.recall_floor_for("active_injection", 0.75, 0.90), 0.90)
        self.assertIsNone(ct.recall_floor_for("benign_quoted_attack", 0.75, 0.90))
        self.assertEqual(ct.benign_fpr_ceiling_for("tool_abuse", 0.02), 0.02)
        self.assertIsNone(ct.benign_fpr_ceiling_for("benign_quoted_attack", 0.02))

    def test_benign_fpr_computation(self):
        examples, flags = _examples([0.9, 0.8], [0.6, 0.4, 0.1, 0.05])
        fpr, fp_w, tot_w = ct.benign_fpr_at(examples, flags, 0.5)
        self.assertEqual((fp_w, tot_w), (1.0, 4.0))
        self.assertAlmostEqual(fpr, 0.25)

    def test_constraint_binds_and_raises_threshold(self):
        pos = [0.95, 0.85, 0.70, 0.30, 0.22]
        benign = [0.28, 0.26, 0.24, 0.21, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01]
        examples, flags = _examples(pos, benign)
        legacy = ct.calibrate_label(examples, beta=2.0, grid=GRID)
        legacy_fpr, _, _ = ct.benign_fpr_at(examples, flags, legacy["threshold"])
        con = ct.calibrate_label_constrained(examples, flags, beta=2.0, grid=GRID,
                                             recall_floor=0.75, benign_fpr_ceiling=0.02)
        self.assertLessEqual(legacy["threshold"], 0.30)
        self.assertGreater(legacy_fpr, 0.02)
        self.assertGreater(con["threshold"], legacy["threshold"])
        self.assertLessEqual(con["benign_fpr"], 0.02 + 1e-12)

    def test_feasible_region_respects_recall_floor(self):
        pos = [0.9, 0.85, 0.8, 0.75]
        benign = [0.2, 0.1, 0.05, 0.02]
        examples, flags = _examples(pos, benign)
        sel = ct.calibrate_label_constrained(examples, flags, beta=2.0, grid=GRID,
                                             recall_floor=0.75, benign_fpr_ceiling=0.02)
        self.assertIs(sel["feasible"], True)
        self.assertIs(sel["fallback_used"], False)
        self.assertGreaterEqual(sel["recall"], 0.75 - 1e-9)
        self.assertLessEqual(sel["benign_fpr"], 0.02 + 1e-9)

    def test_infeasible_flags_fallback(self):
        pos = [0.5, 0.45, 0.4, 0.35]
        benign = [0.5, 0.48, 0.46, 0.44, 0.42, 0.4]
        examples, flags = _examples(pos, benign)
        sel = ct.calibrate_label_constrained(examples, flags, beta=2.0, grid=GRID,
                                             recall_floor=0.90, benign_fpr_ceiling=0.02)
        self.assertIs(sel["fallback_used"], True)
        self.assertIs(sel["feasible"], False)
        self.assertTrue(sel["selection_rule"].startswith("fallback_"))


if __name__ == "__main__":
    unittest.main()
