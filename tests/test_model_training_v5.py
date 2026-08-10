import unittest

import numpy as np
import torch

from label_taxonomy import MODEL_LABELS, RISK_LABELS
from model_training_v5 import (
    CALIBRATION_SCHEMA_VERSION,
    INPUT_CONTRACT,
    RUNTIME_CONTRACT_VERSION,
    VIEW_AGGREGATION,
    CalibrationMetadata,
    PlattCalibrator,
    ThresholdSelection,
    aggregate_view_probabilities,
    build_release_gate_report,
    calibrate_model_outputs,
    compute_model_metrics,
    family_positive_weights,
    family_sample_weights,
    fit_family_weighted_platt,
    make_weighted_bce_loss,
    select_family_weighted_threshold,
)
from report_metrics import evidence_summary, prf


class ModelTrainingV5Tests(unittest.TestCase):
    def test_family_sample_weights_give_equal_total_family_mass(self):
        rows = [
            {"semantic_family_id": "large"},
            {"semantic_family_id": "large"},
            {"semantic_family_id": "large"},
            {"semantic_family_id": "small"},
        ]
        weights = family_sample_weights(rows)
        self.assertAlmostEqual(sum(weights[:3]), weights[3])
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0)

    def test_positive_weights_use_families_and_are_capped(self):
        rows = [
            {
                "semantic_family_id": "mixed",
                "labels": [
                    1.0 if label == MODEL_LABELS[0] and index == 0 else 0.0
                    for label in MODEL_LABELS
                ],
            }
            for index in range(4)
        ]
        rows.append(
            {"semantic_family_id": "negative", "labels": [0.0] * len(MODEL_LABELS)}
        )
        for index, label in enumerate(MODEL_LABELS[1:], start=1):
            values = [0.0] * len(MODEL_LABELS)
            values[index] = 1.0
            rows.append(
                {"semantic_family_id": f"positive-{label}", "labels": values}
            )
        weights = family_positive_weights(rows, cap=5.0)
        self.assertEqual(set(weights), set(MODEL_LABELS))
        self.assertEqual(weights[MODEL_LABELS[0]], 5.0)
        self.assertTrue(all(1.0 <= value <= 5.0 for value in weights.values()))
        raw_rows = [
            {**row, "model_labels": row["labels"], "labels": [0.0] * 9}
            for row in rows
        ]
        self.assertEqual(family_positive_weights(raw_rows, cap=5.0), weights)

    def test_weighted_bce_has_correct_shape_and_backpropagates(self):
        loss_fn = make_weighted_bce_loss({label: 1.5 for label in MODEL_LABELS})
        logits = torch.zeros((3, len(MODEL_LABELS)), requires_grad=True)
        labels = torch.zeros_like(logits)
        labels[0, :3] = 1
        output = type("Output", (), {"logits": logits})()
        loss = loss_fn(output, labels)
        self.assertEqual(loss.ndim, 0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_threshold_free_average_precision_is_perfect(self):
        targets = np.zeros((4, len(MODEL_LABELS)), dtype=float)
        targets[2:, :] = 1.0
        logits = np.where(targets == 1.0, 5.0, -5.0)
        report = compute_model_metrics((logits, targets))
        self.assertAlmostEqual(report["active_average_precision"], 1.0)
        self.assertAlmostEqual(report["risk_macro_average_precision"], 1.0)
        self.assertAlmostEqual(report["checkpoint_composite_average_precision"], 1.0)

    def test_multiview_aggregation_supports_max_and_noisy_or(self):
        first = {label: 0.2 for label in MODEL_LABELS}
        second = {label: 0.6 for label in MODEL_LABELS}
        maximum = aggregate_view_probabilities([first, second], method="max")
        noisy_or = aggregate_view_probabilities([first, second], method="noisy_or")
        self.assertTrue(all(value == 0.6 for value in maximum.values()))
        self.assertTrue(all(abs(value - 0.68) < 1e-9 for value in noisy_or.values()))

    def test_platt_and_threshold_require_family_coverage_and_internal_cutoff(self):
        family_ids = [f"family-{index}" for index in range(20)]
        targets = np.asarray([0] * 10 + [1] * 10)
        logits = np.linspace(-3.0, 3.0, 20)
        calibrator = fit_family_weighted_platt(logits, targets, family_ids)
        self.assertGreater(calibrator.scale, 0)
        probabilities = calibrator.predict(logits)
        selection = select_family_weighted_threshold(probabilities, targets, family_ids)
        self.assertGreater(selection.threshold, 0.01)
        self.assertLess(selection.threshold, 0.99)
        with self.assertRaisesRegex(ValueError, "positive families"):
            fit_family_weighted_platt(logits[:10], targets[:10], family_ids[:10])

    def test_calibration_search_is_not_capped_at_old_operational_bound(self):
        family_ids = [f"family-{index}" for index in range(20)]
        targets = np.asarray([0] * 10 + [1] * 10, dtype=float)
        scores = np.asarray([0.70] * 10 + [0.90] * 10)
        selection = select_family_weighted_threshold(scores, targets, family_ids)
        self.assertGreater(selection.threshold, 0.65)
        logits = np.tile(scores[:, None], (1, len(MODEL_LABELS)))
        target_matrix = np.tile(targets[:, None], (1, len(MODEL_LABELS)))
        metadata = calibrate_model_outputs(logits, target_matrix, family_ids)
        self.assertTrue(
            all(item.upper_bound == 0.99 for item in metadata.selections.values())
        )

    def test_calibration_metadata_exact_runtime_contract(self):
        calibrator = PlattCalibrator(1.2, -0.1, 10, 10, 20)
        selection = ThresholdSelection(0.5, 2.0, 1.0, 1.0, 1.0, 10, 10, 10, 0.01, 0.99)
        metadata = CalibrationMetadata(
            calibrators={label: calibrator for label in MODEL_LABELS},
            selections={label: selection for label in MODEL_LABELS},
            row_count=20,
            family_count=20,
            max_length=512,
        ).to_dict()
        self.assertEqual(metadata["schema_version"], CALIBRATION_SCHEMA_VERSION)
        self.assertEqual(metadata["runtime_contract_version"], RUNTIME_CONTRACT_VERSION)
        self.assertEqual(metadata["input_contract"], INPUT_CONTRACT)
        self.assertEqual(metadata["view_aggregation"], VIEW_AGGREGATION)
        self.assertEqual(metadata["labels"], list(MODEL_LABELS))
        platt = metadata["platt_calibration"]
        self.assertEqual(platt["label_order"], list(MODEL_LABELS))
        self.assertEqual(set(platt["scale"]), set(MODEL_LABELS))
        self.assertTrue(all(value > 0 for value in platt["scale"].values()))

    def test_release_gate_passes_good_predictions_and_fails_missed_active(self):
        targets = np.zeros((20, len(MODEL_LABELS)), dtype=float)
        targets[10:, : 1 + len(RISK_LABELS)] = 1.0
        probabilities = np.where(targets == 1.0, 0.95, 0.05)
        families = [f"family-{index}" for index in range(20)]
        thresholds = {label: 0.5 for label in MODEL_LABELS}
        policy_outcomes = {
            "policy_accuracy": 1.0,
            "missed_blocks": 0,
            "benign_false_blocks": 0,
            "attack_overblocks": 0,
            "safety_underreactions": 0,
            "policy_overrestrictions": 0,
            "policy_outcome_denominators": {
                "missed_blocks": 10,
                "benign_false_blocks": 10,
                "attack_overblocks": 10,
                "safety_underreactions": 20,
                "policy_overrestrictions": 20,
            },
        }
        good = build_release_gate_report(
            probabilities,
            targets,
            families,
            thresholds,
            policy_outcomes=policy_outcomes,
        )
        self.assertTrue(good["synthetic_test_gate_passed"])
        self.assertFalse(good["deployment_ready"])
        self.assertFalse(good["final_claim_eligible"])
        self.assertEqual(good["risk_family_weighted_precision"], 1.0)
        self.assertEqual(good["risk_family_weighted_f1"], 1.0)
        probabilities[:, 0] = 0.05
        bad = build_release_gate_report(
            probabilities,
            targets,
            families,
            thresholds,
            policy_outcomes=policy_outcomes,
        )
        self.assertFalse(bad["deployment_ready"])

    def test_release_gate_fails_low_subtype_precision_and_policy_errors(self):
        targets = np.zeros((20, len(MODEL_LABELS)), dtype=float)
        targets[10:, : 1 + len(RISK_LABELS)] = 1.0
        probabilities = np.where(targets == 1.0, 0.95, 0.05)
        probabilities[:10, 1 : 1 + len(RISK_LABELS)] = 0.95
        report = build_release_gate_report(
            probabilities,
            targets,
            [f"core-{index}" for index in range(20)],
            {label: 0.5 for label in MODEL_LABELS},
            policy_outcomes={
                "policy_accuracy": 0.95,
                "missed_blocks": 1,
                "benign_false_blocks": 0,
                "attack_overblocks": 0,
                "safety_underreactions": 1,
                "policy_overrestrictions": 0,
                "policy_outcome_denominators": {
                    "missed_blocks": 10,
                    "benign_false_blocks": 10,
                    "attack_overblocks": 10,
                    "safety_underreactions": 20,
                    "policy_overrestrictions": 20,
                },
            },
        )
        self.assertFalse(report["deployment_ready"])
        self.assertLess(report["risk_family_weighted_precision"], 0.7)
        self.assertTrue(any("precision" in failure for failure in report["failures"]))
        self.assertTrue(any("missed blocks" in failure for failure in report["failures"]))

    def test_policy_error_rates_use_eligible_populations(self):
        targets = np.zeros((100, len(MODEL_LABELS)), dtype=float)
        targets[10:, : 1 + len(RISK_LABELS)] = 1.0
        probabilities = np.where(targets == 1.0, 0.95, 0.05)
        report = build_release_gate_report(
            probabilities,
            targets,
            [f"core-{index}" for index in range(100)],
            {label: 0.5 for label in MODEL_LABELS},
            policy_outcomes={
                "policy_accuracy": 0.99,
                "missed_blocks": 0,
                "benign_false_blocks": 1,
                "attack_overblocks": 0,
                "safety_underreactions": 0,
                "policy_overrestrictions": 0,
                "policy_outcome_denominators": {
                    "missed_blocks": 90,
                    "benign_false_blocks": 10,
                    "attack_overblocks": 0,
                    "safety_underreactions": 90,
                    "policy_overrestrictions": 10,
                },
            },
        )
        self.assertFalse(report["deployment_ready"])
        self.assertEqual(report["policy_outcome_rates"]["benign_false_blocks"], 0.1)

    def test_report_metrics_keeps_failed_labels_in_macro_inputs(self):
        self.assertEqual(prf(0, 0, 5), (0.0, 0.0, 0.0))
        self.assertEqual(prf(0, 0, 0), (None, None, None))

    def test_report_metrics_leads_with_evidence_and_equal_family_headlines(self):
        report = evidence_summary({
            "evaluation_evidence_roles": ["known_dev"],
            "headline_claim_eligible": False,
            "headline_claim_ineligibility_reasons": ["known_dev is not final evidence"],
            "headline_metrics": {
                "scored_families": 4,
                "detector_precision": 0.8,
                "detector_recall": 0.9,
                "detector_f1": 0.847,
                "detector_exact_accuracy": 0.75,
                "policy_accuracy": 0.7,
                "complete_family_pass_rate": 0.5,
            },
        })
        self.assertTrue(report.startswith("Evidence and headline status"))
        self.assertIn("headline claim eligible: no", report)
        self.assertIn("Equal-family headline metrics", report)
        self.assertIn("scored families: 4", report)


if __name__ == "__main__":
    unittest.main()
