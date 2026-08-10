"""Torch-free unittest tests for constrained threshold selection in
model_training_v5.select_family_weighted_threshold (the training-time path)."""

from __future__ import annotations

import unittest

import numpy as np

from model_training_v5 import ThresholdSelection, select_family_weighted_threshold


def _synthetic(seed=1):
    rng = np.random.default_rng(seed)
    probs, y, fam, benign = [], [], [], []
    for i in range(90):
        probs.append(float(np.clip(rng.normal(0.6, 0.2), 0.02, 0.98)))
        y.append(1); fam.append(f"pos-{i % 15}"); benign.append(False)
    for i in range(150):
        probs.append(float(np.clip(rng.normal(0.35, 0.12), 0.02, 0.98)))
        y.append(0); fam.append(f"ben-{i % 20}"); benign.append(True)
    for i in range(90):
        probs.append(float(np.clip(rng.normal(0.1, 0.05), 0.02, 0.98)))
        y.append(0); fam.append(f"oth-{i % 15}"); benign.append(False)
    return np.array(probs), np.array(y), fam, np.array(benign)


class ConstrainedTrainingSelectorTests(unittest.TestCase):
    def test_default_is_unconstrained_fbeta(self):
        probs, y, fam, _ = _synthetic()
        s = select_family_weighted_threshold(probs, y, fam, beta=2.0,
                                              min_positive_families=2, min_negative_families=2)
        self.assertEqual(s.selection_rule, "fbeta_max")
        self.assertIs(s.fallback_used, False)
        self.assertTrue(0.01 < s.threshold < 0.99)

    def test_constraint_raises_threshold_and_caps_benign_fpr(self):
        probs, y, fam, benign = _synthetic()
        unc = select_family_weighted_threshold(probs, y, fam, beta=2.0,
                                                min_positive_families=2, min_negative_families=2)
        con = select_family_weighted_threshold(
            probs, y, fam, beta=2.0, min_positive_families=2, min_negative_families=2,
            recall_floor=0.75, benign_fpr_ceiling=0.02, benign_mask=benign)
        tot = benign.sum()
        unc_fpr = ((probs >= unc.threshold) & benign).sum() / tot
        self.assertGreater(unc_fpr, 0.02)
        self.assertGreater(con.threshold, unc.threshold)
        self.assertTrue(con.benign_fpr <= 0.02 + 1e-9 or con.fallback_used)
        self.assertNotEqual(con.selection_rule, "fbeta_max")

    def test_feasible_region_when_separable(self):
        probs = np.array([0.9] * 40 + [0.1] * 60)
        y = np.array([1] * 40 + [0] * 60)
        fam = [f"p{i%12}" for i in range(40)] + [f"n{i%12}" for i in range(60)]
        benign = np.array([False] * 40 + [True] * 60)
        s = select_family_weighted_threshold(
            probs, y, fam, beta=2.0, min_positive_families=2, min_negative_families=2,
            recall_floor=0.75, benign_fpr_ceiling=0.02, benign_mask=benign)
        self.assertIs(s.feasible, True)
        self.assertIs(s.fallback_used, False)
        self.assertEqual(s.selection_rule, "feasible_region_fbeta")

    def test_to_dict_carries_new_fields_and_positional_ctor(self):
        s = ThresholdSelection(0.5, 2.0, 1.0, 1.0, 1.0, 10, 10, 10, 0.01, 0.99)
        d = s.to_dict()
        for key in ("benign_fpr", "recall_floor", "benign_fpr_ceiling", "feasible",
                    "fallback_used", "selection_rule"):
            self.assertIn(key, d)
        self.assertEqual(d["selection_rule"], "fbeta_max")
        self.assertIs(d["fallback_used"], False)


if __name__ == "__main__":
    unittest.main()
