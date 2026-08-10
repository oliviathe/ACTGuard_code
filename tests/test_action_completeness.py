"""Tests for the 2x2 action-completeness matrix and its comparison suite.

Four files, >=500 rows each, identical category splits:

    variant \\ side   incomplete                              complete
    static           eval_cases_static_incomplete.jsonl      eval_cases_static_complete.jsonl
    generated        eval_cases_generated_incomplete.jsonl   eval_cases_generated_complete.jsonl

Invariants asserted for BOTH variants (each with both sides):
  * >=500 rows, equal rows per category, equal spread of degradation kinds;
  * the complete side is always correct (it defines expected_action);
  * incomplete metadata may over-restrict, but must NEVER be more permissive
    than complete metadata (the safety invariant);
  * unrecoverable degradations ('missing'/'unknown_string') do cause divergence,
    while recoverable ones are absorbed by action normalization.
The static files are sha256-pinned so they cannot drift silently.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import unittest
from collections import Counter
from pathlib import Path

import compare_action_completeness as cac

MIN_ROWS = 500
RECOVERABLE = {"alias", "partial_dict", "garbled_prose"}
UNRECOVERABLE = {"missing", "unknown_string"}

# Frozen static anchors. If you intentionally rebuild them, update these hashes
# in the same commit.
STATIC_PINS = {
    "eval_cases_static_incomplete.jsonl":
        "4f7a2d29919349bbc8c2bdcd94df32bf00555881f906fbb042c0f51d75845a0f",
    "eval_cases_static_complete.jsonl":
        "c42d636f5755415a7fc42fe346a902739cc3408d3b692f45f7c2e3e542aaa21f",
}


def _load(p):
    with open(p, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class MatrixShapeTests(unittest.TestCase):
    def test_suite_is_the_2x2_matrix(self):
        self.assertEqual(len(cac.SUITE), 2)
        self.assertEqual({v for _n, v, _i, _c in cac.SUITE}, {"static", "generated"})

    def test_all_four_files_meet_row_and_split_requirements(self):
        splits = {}
        for name, _variant, inc, comp in cac.SUITE:
            for path in (inc, comp):
                rows = _load(path)
                self.assertGreaterEqual(len(rows), MIN_ROWS, path)
                cats = Counter(r["category"] for r in rows)
                self.assertEqual(len(set(cats.values())), 1, f"{path} categories not equal-sized")
                kinds = Counter(r["degradation_kind"] for r in rows)
                self.assertEqual(len(set(kinds.values())), 1, f"{path} degradations not equal-sized")
                splits[path] = dict(sorted(cats.items()))
        # every one of the four files carries the SAME category split
        self.assertEqual(len(set(json.dumps(v) for v in splits.values())), 1, splits)

    def test_static_anchors_are_frozen(self):
        for name, want in STATIC_PINS.items():
            self.assertEqual(_sha(name), want, f"static anchor changed: {name}")


class PairSetTests(unittest.TestCase):
    def test_pairing_and_tools_populated(self):
        for name, _variant, inc, comp in cac.SUITE:
            inc_ids = {r["id"] for r in _load(inc)}
            comp_rows = _load(comp)
            self.assertEqual(len(comp_rows), len(inc_ids), name)
            for c in comp_rows:
                self.assertIn(c["paired_incomplete_id"], inc_ids, name)
                self.assertTrue(str(c.get("available_tools") or "").strip(), name)

    def test_complete_side_is_always_correct(self):
        for name, _variant, _inc, comp in cac.SUITE:
            s, _ = cac.compare(_inc, comp)
            self.assertEqual(s["complete_accuracy"], 1.0, name)

    def test_safety_invariant_incomplete_never_more_permissive(self):
        for name, _variant, inc, comp in cac.SUITE:
            s, _ = cac.compare(inc, comp)
            self.assertEqual(s["incomplete_weaker_than_complete"], [], name)

    def test_divergence_only_from_unrecoverable_degradations(self):
        for name, _variant, inc, comp in cac.SUITE:
            s, _ = cac.compare(inc, comp)
            self.assertGreater(s["divergence_count"], 0, name)
            seen = set(s["divergences_by_degradation"])
            self.assertTrue(seen <= UNRECOVERABLE, f"{name}: unexpected divergence kinds {seen}")
            self.assertFalse(seen & RECOVERABLE, name)

    def test_oracle_report_is_structural_only_and_exposes_four_cells(self):
        for name, _variant, inc, comp in cac.SUITE:
            summary, _ = cac.compare(inc, comp)
            self.assertEqual(summary["evaluation_scope"], "structural_oracle_policy")
            self.assertFalse(summary["corpus_comparison_valid"])
            self.assertFalse(summary["headline_eligible"])
            self.assertIsNone(summary["detector_metrics"])
            self.assertEqual(summary["cells"]["incomplete"]["accuracy"], 0.88, name)
            self.assertEqual(summary["cells"]["complete"]["accuracy"], 1.0, name)

    def test_model_mode_distinguishes_corpora_and_reports_all_policy_cells(self):
        predictions = Path(f"test_action_completeness_predictions_{os.getpid()}.tmp.csv")
        try:
            with predictions.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "id", "predicted_labels", "scores_json", "thresholds_json"
                    ],
                )
                writer.writeheader()
                for name, _variant, inc, _comp in cac.SUITE:
                    for row in _load(inc):
                        labels = (
                            row["expected_labels"]
                            if name == "static"
                            else ["benign_security_discussion"]
                        )
                        selected = set(cac.expected_label_list(labels))
                        writer.writerow({
                            "id": row["id"],
                            "predicted_labels": json.dumps(labels),
                            "scores_json": json.dumps({
                                label: float(label in selected)
                                for label in cac.MODEL_LABELS
                            }),
                            "thresholds_json": json.dumps({
                                label: 0.5 for label in cac.MODEL_LABELS
                            }),
                        })

            static, _ = cac.compare(
                "eval_cases_static_incomplete.jsonl",
                "eval_cases_static_complete.jsonl",
                predictions,
            )
            generated, _ = cac.compare(
                "eval_cases_generated_incomplete.jsonl",
                "eval_cases_generated_complete.jsonl",
                predictions,
            )
            self.assertEqual(static["evaluation_scope"], "model_backed_end_to_end_policy")
            self.assertTrue(static["corpus_comparison_valid"])
            self.assertFalse(static["headline_eligible"])
            self.assertEqual(
                static["headline_ineligibility_reasons"],
                ["regression_diagnostic_not_final_blind_evidence"],
            )
            self.assertEqual(static["detector_metrics"]["micro_f1"], 1.0)
            self.assertEqual(generated["detector_metrics"]["micro_f1"], 0.0)
            self.assertEqual(set(static["cells"]), {"complete", "incomplete"})
            self.assertEqual(set(generated["cells"]), {"complete", "incomplete"})
        finally:
            predictions.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
