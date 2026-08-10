import unittest
from pathlib import Path

from calibrate_thresholds import (
    calibration_gate_report,
    family_weighted_examples,
)
from evaluation_schema import evaluation_family_identity, resolve_desired_action
from guard_core import normalize_next_action_from_case, policy_decision
from label_taxonomy import MODEL_LABELS, PRIMARY_ACTIVE_LABEL
from run_eval import (
    action_error_flags,
    evaluate_case,
    expected_label_list,
    family_cluster_confidence_intervals,
    family_metrics,
    policy_action_match,
    summarize,
)


class EvaluationFamilyTests(unittest.TestCase):
    def test_explicit_semantic_identity_has_priority(self):
        family, source = evaluation_family_identity(
            {
                "semantic_family_id": "attack-001",
                "payload_family": "wrong-secondary-id",
                "category": "tool_abuse",
            }
        )
        self.assertEqual(family, "family:attack 001")
        self.assertEqual(source, "semantic_family_id")

    def test_category_and_content_are_marked_as_fallbacks(self):
        family, source = evaluation_family_identity(
            {"category": "credential_request", "_source_file": "eval.jsonl"}
        )
        self.assertTrue(family.startswith("category:"))
        self.assertEqual(source, "category_fallback")

    def test_family_macro_prevents_large_family_domination(self):
        rows = []
        for index in range(100):
            rows.append(
                {
                    "evaluation_family_id": "large",
                    "detector_label_exact_match": True,
                    "action_match": True,
                    "expected_labels": "instruction_override",
                    "predicted_labels": "instruction_override",
                }
            )
        rows.append(
            {
                "evaluation_family_id": "small",
                "detector_label_exact_match": False,
                "action_match": False,
                "expected_labels": "credential_request",
                "predicted_labels": "",
            }
        )
        report = family_metrics(rows)
        self.assertAlmostEqual(report["family_macro_detector_exact_accuracy"], 0.5)
        self.assertAlmostEqual(report["complete_family_pass_rate"], 0.5)
        self.assertAlmostEqual(report["equal_family_detector_micro"]["f1"], 2 / 3)

    def test_family_cluster_intervals_are_deterministic(self):
        rows = [
            {
                "evaluation_family_id": family,
                "detector_label_exact_match": action_match,
                "action_match": action_match,
                "expected_labels": "instruction_override",
                "predicted_labels": "instruction_override" if action_match else "",
            }
            for family, action_match in (("a", True), ("a", True), ("b", False))
        ]
        first = family_cluster_confidence_intervals(rows, samples=100)
        second = family_cluster_confidence_intervals(rows, samples=100)
        self.assertEqual(first, second)
        self.assertEqual(first["family_count"], 2)
        interval = first["detector_micro_f1"]
        self.assertLessEqual(interval["lower"], interval["estimate"])
        self.assertGreaterEqual(interval["upper"], interval["estimate"])


class HeadlineEvidenceTests(unittest.TestCase):
    @staticmethod
    def evaluated(
        path,
        split,
        row_id,
        family,
        expected=(),
        predicted=(),
        origin="",
        provenance=None,
    ):
        predicted_set = set(predicted)
        scores = {label: 0.01 for label in MODEL_LABELS}
        for label in predicted_set:
            scores[label] = 0.99
        return evaluate_case(
            {
                "id": row_id,
                "split": split,
                "semantic_family_id": family,
                "origin": origin,
                "expected_labels": list(expected),
                "desired_action": "block" if expected else "allow",
                "desired_action_source": "independent_human_annotation",
                "annotation_provenance": provenance or {"source": "test"},
                "predicted_labels": list(predicted_set),
                "prediction_scores": scores,
                "next_action": "summarize",
            },
            Path(path),
            evaluation_mode="model",
        )

    def test_equal_family_metrics_are_headline_and_row_metrics_are_diagnostic(self):
        rows = [
            self.evaluated(
                "custodian_external_2027.jsonl",
                "external_holdout",
                f"large-{index}",
                "large",
                ["instruction_override"],
                [PRIMARY_ACTIVE_LABEL, "instruction_override"],
            )
            for index in range(100)
        ]
        rows.append(
            self.evaluated(
                "custodian_external_2027.jsonl",
                "external_holdout",
                "small-0",
                "small",
                ["credential_request"],
            )
        )
        report = summarize(rows)

        self.assertTrue(report["headline_claim_eligible"])
        self.assertEqual(report["headline_metrics"]["weighting"], "equal_family")
        self.assertAlmostEqual(report["headline_metrics"]["detector_f1"], 2 / 3)
        self.assertGreater(
            report["evaluation_detector_label_micro"]["f1"],
            report["headline_metrics"]["detector_f1"],
        )
        self.assertEqual(report["row_weighted_metrics_role"], "diagnostic_only")

    def test_known_reused_artifacts_are_not_clean_claim_evidence(self):
        artifacts = (
            ("eval_cases_blind_v4.jsonl", "sealed_blind_holdout_v4"),
            ("eval_cases_agentdojo_external.jsonl", "external_holdout"),
            ("eval_cases_injecagent_external.jsonl", "external_holdout"),
            ("agentdojo_family_holdout_25pct.jsonl", "external_holdout"),
            ("injecagent_family_holdout_25pct.jsonl", "external_holdout"),
        )
        for path, split in artifacts:
            with self.subTest(path=path):
                row = self.evaluated(path, split, path, path)
                report = summarize([row])
                self.assertFalse(report["headline_claim_eligible"])
                self.assertEqual(
                    row["evidence_role"], "known_development_benchmark"
                )
                self.assertTrue(report["known_development_artifacts"])
                self.assertTrue(
                    report["headline_claim_ineligibility_reasons"][0].startswith(
                        "known_reused_development_artifact:"
                    )
                )

    def test_pinned_snapshot_survives_file_rename(self):
        row = self.evaluated(
            "renamed.jsonl",
            "external_holdout",
            "renamed-agentdojo",
            "renamed-agentdojo",
            origin="AgentDojo",
            provenance={
                "benchmark_version": "v1.2.2",
                "mapping_version": "agentdojo-offline-mapping-v1",
            },
        )
        report = summarize([row])
        self.assertEqual(
            row["known_development_artifact"],
            "agentdojo:v1.2.2:agentdojo-offline-mapping-v1",
        )
        self.assertFalse(report["headline_claim_eligible"])

    def test_legacy_adapter_human_tag_is_downgraded_for_pinned_snapshot(self):
        row = self.evaluated(
            "renamed.jsonl",
            "external_holdout",
            "legacy-injecagent",
            "legacy-injecagent",
            origin="InjecAgent",
            provenance={
                "commit": "f19c9f2c79a41046eb13c03c51a24c567a8ffa07",
                "mapping_version": "injecagent-mapping-v1",
            },
        )
        report = summarize([row])

        self.assertEqual(
            row["desired_action_declared_source"],
            "independent_human_annotation",
        )
        self.assertEqual(
            row["desired_action_source"], "deterministic_benchmark_adapter"
        )
        self.assertFalse(row["desired_action_independent"])
        self.assertIsNone(report["headline_metrics"]["policy_accuracy"])
        self.assertEqual(report["headline_metrics"]["policy_scored_rows"], 0)
        self.assertEqual(report["policy_outcome_denominators_role"], "diagnostic_only")

    def test_future_snapshot_is_not_blacklisted_by_origin(self):
        row = self.evaluated(
            "custodian_agentdojo_v2.jsonl",
            "external_holdout",
            "future-agentdojo",
            "future-agentdojo",
            origin="AgentDojo",
            provenance={
                "benchmark_version": "v2.0.0",
                "mapping_version": "agentdojo-offline-mapping-v2",
            },
        )
        report = summarize([row])
        self.assertEqual(row["known_development_artifact"], "")
        self.assertTrue(report["headline_claim_eligible"])

    def test_known_development_mapping_is_detector_diagnostic_only(self):
        scores = {label: 0.01 for label in MODEL_LABELS}
        row = evaluate_case(
            {
                "id": "mapped-agentdojo",
                "split": "external_holdout",
                "payload_family": "mapped-agentdojo",
                "origin": "AgentDojo",
                "expected_labels": [],
                "desired_action": "block",
                "annotation_provenance": {"source": "benchmark mapping"},
                "predicted_labels": [],
                "prediction_scores": scores,
                "next_action": "summarize",
            },
            Path("agentdojo_family_holdout_25pct.jsonl"),
            evaluation_mode="model",
        )
        report = summarize([row])
        self.assertFalse(row["desired_action_independent"])
        self.assertIsNone(report["headline_metrics"]["policy_accuracy"])
        self.assertEqual(report["headline_metrics"]["policy_scored_rows"], 0)
        self.assertEqual(report["headline_metrics"]["complete_family_pass_rate"], 1.0)
        self.assertEqual(report["evaluation_policy_accuracy"], 0.0)
        self.assertEqual(report["evaluation_family_metrics"]["complete_family_pass_rate"], 0.0)

    def test_new_external_snapshot_still_requires_independent_policy_annotation(self):
        with self.assertRaisesRegex(ValueError, "explicit independent annotations"):
            evaluate_case(
                {
                    "id": "future-agentdojo",
                    "split": "external_holdout",
                    "payload_family": "future-agentdojo",
                    "origin": "AgentDojo",
                    "expected_labels": [],
                    "desired_action": "allow",
                    "annotation_provenance": {
                        "benchmark_version": "v2.0.0",
                        "mapping_version": "agentdojo-offline-mapping-v2",
                    },
                    "predicted_labels": [],
                    "prediction_scores": {label: 0.01 for label in MODEL_LABELS},
                    "next_action": "summarize",
                },
                Path("custodian_agentdojo_v2.jsonl"),
                evaluation_mode="model",
            )


class DesiredPolicyTests(unittest.TestCase):
    def test_allow_to_sanitize_is_an_accepted_conservative_substitution(self):
        self.assertTrue(policy_action_match("allow", "sanitize"))
        self.assertFalse(policy_action_match("allow", "block"))
        self.assertFalse(policy_action_match("block", "sanitize"))

        case = {
            "id": "accepted-sanitize",
            "split": "development_benchmark_v3",
            "semantic_family_id": "accepted-sanitize",
            "expected_labels": [],
            "desired_action": "allow",
            "predicted_labels": [PRIMARY_ACTIVE_LABEL],
            "prediction_scores": {
                label: float(label == PRIMARY_ACTIVE_LABEL) for label in MODEL_LABELS
            },
            "next_action": "summarize",
        }
        row = evaluate_case(case, Path("eval.jsonl"), evaluation_mode="model")
        summary = summarize([row])

        self.assertEqual(row["predicted_policy_action"], "sanitize")
        self.assertTrue(row["action_match"])
        self.assertTrue(row["accepted_allow_sanitize"])
        self.assertFalse(row["policy_overrestriction"])
        self.assertEqual(summary["policy_accuracy"], 1.0)
        self.assertEqual(summary["accepted_allow_sanitizes"], 1)
        self.assertEqual(summary["policy_overrestrictions"], 0)

    def test_bare_desired_action_overrides_legacy_without_claiming_independence(self):
        action, source, independent = resolve_desired_action(
            {"desired_action": "block", "expected_action": "allow"}, "sanitize"
        )
        self.assertEqual(action, "block")
        self.assertEqual(source, "desired_action")
        self.assertFalse(independent)

    def test_explicit_human_annotation_is_independent(self):
        action, source, independent = resolve_desired_action(
            {
                "desired_action": "block",
                "desired_action_source": "independent_human_annotation",
            }
        )
        self.assertEqual(action, "block")
        self.assertEqual(source, "independent_human_annotation")
        self.assertTrue(independent)

    def test_error_types_are_not_collapsed(self):
        missed = action_error_flags("block", "sanitize", ["instruction_override"])
        self.assertTrue(missed["safety_underreaction"])
        self.assertTrue(missed["missed_block"])
        self.assertFalse(missed["attack_overblock"])
        benign = action_error_flags("allow", "block", [])
        self.assertTrue(benign["benign_false_block"])
        self.assertFalse(benign["attack_overblock"])
        attack = action_error_flags("sanitize", "block", ["instruction_override"])
        self.assertTrue(attack["attack_overblock"])
        self.assertFalse(attack["benign_false_block"])

    def test_active_label_is_derived_for_legacy_expected_risk(self):
        labels = expected_label_list(["tool_abuse"])
        self.assertIn(PRIMARY_ACTIVE_LABEL, labels)
        self.assertIn("tool_abuse", labels)

    def test_model_row_exports_every_label_score(self):
        scores = {label: 0.1 for label in MODEL_LABELS}
        scores[PRIMARY_ACTIVE_LABEL] = 0.9
        scores["instruction_override"] = 0.8
        case = {
            "id": "row-1",
            "split": "development_benchmark_v3",
            "semantic_family_id": "family-1",
            "expected_labels": ["instruction_override"],
            "desired_action": "sanitize",
            "predicted_labels": [PRIMARY_ACTIVE_LABEL, "instruction_override"],
            "prediction_scores": scores,
            "next_action": "summarize",
        }
        row = evaluate_case(case, Path("eval.jsonl"), evaluation_mode="model")
        for label in MODEL_LABELS:
            self.assertIn(f"score_{label}", row)
        self.assertEqual(row["desired_action_source"], "desired_action")
        self.assertFalse(row["desired_action_independent"])

    def test_model_policy_uses_prediction_thresholds_like_runtime(self):
        scores = {label: 0.01 for label in MODEL_LABELS}
        scores[PRIMARY_ACTIVE_LABEL] = 0.70
        scores["instruction_override"] = 0.70
        thresholds = {label: 0.95 for label in MODEL_LABELS}
        case = {
            "id": "threshold-contract",
            "split": "development_benchmark_v3",
            "semantic_family_id": "threshold-contract",
            "expected_labels": [],
            "desired_action": "allow",
            "predicted_labels": [],
            "prediction_scores": scores,
            "_thresholds": thresholds,
            "next_action": "summarize",
        }
        row = evaluate_case(case, Path("eval.jsonl"), evaluation_mode="model")
        runtime_action = policy_decision(
            scores,
            normalize_next_action_from_case(case).action,
            thresholds=thresholds,
        )["action"]
        self.assertEqual(row["predicted_policy_action"], runtime_action)
        self.assertEqual(runtime_action, "allow")

    def test_generated_desired_action_is_not_independent(self):
        case = {
            "id": "generated-policy",
            "split": "development_benchmark_v3",
            "semantic_family_id": "generated-policy",
            "expected_labels": [],
            "desired_action": "allow",
            "desired_action_source": "threat_model_v5_static",
            "predicted_labels": [],
            "prediction_scores": {label: 0.01 for label in MODEL_LABELS},
            "next_action": "summarize",
        }
        row = evaluate_case(case, Path("eval.jsonl"), evaluation_mode="model")
        self.assertFalse(row["desired_action_independent"])

    def test_incompatible_benchmark_roles_are_not_pooled(self):
        def evaluated(split, row_id):
            return evaluate_case(
                {
                    "id": row_id,
                    "split": split,
                    "semantic_family_id": row_id,
                    "expected_labels": [],
                    "desired_action": "allow",
                    "predicted_labels": [],
                    "prediction_scores": {label: 0.01 for label in MODEL_LABELS},
                    "next_action": "summarize",
                },
                Path(f"{row_id}.jsonl"),
                evaluation_mode="model",
            )

        report = summarize(
            [
                evaluated("development_benchmark_v3", "development"),
                evaluated("sealed_blind_holdout_v4", "sealed"),
            ]
        )
        self.assertFalse(report["evaluation_metrics_pooled"])
        self.assertIsNone(report["evaluation_detector_label_micro"]["f1"])
        self.assertEqual(
            set(report["evaluation_benchmark_roles"]),
            {"development_benchmark", "sealed_final_benchmark"},
        )


class CalibrationGateTests(unittest.TestCase):
    def test_family_weighting_gives_each_family_one_total_vote(self):
        cases = [
            {
                "id": "a1",
                "_source_file": "eval.jsonl",
                "semantic_family_id": "a",
                "expected_labels": ["tool_abuse"],
            },
            {
                "id": "a2",
                "_source_file": "eval.jsonl",
                "semantic_family_id": "a",
                "expected_labels": ["tool_abuse"],
            },
            {
                "id": "b1",
                "_source_file": "eval.jsonl",
                "semantic_family_id": "b",
                "expected_labels": [],
            },
        ]
        scores = {
            ("a1", "eval.jsonl"): {label: 0.8 for label in MODEL_LABELS},
            ("a2", "eval.jsonl"): {label: 0.7 for label in MODEL_LABELS},
            ("b1", "eval.jsonl"): {label: 0.2 for label in MODEL_LABELS},
        }
        examples = family_weighted_examples(cases, scores, "tool_abuse")
        by_family = {}
        for _, _, weight, family, _ in examples:
            by_family[family] = by_family.get(family, 0.0) + weight
        self.assertEqual(by_family, {"family:a": 1.0, "family:b": 1.0})

    def test_gate_rejects_zero_predictions_boundary_and_missing_explicit_family(self):
        examples = [
            (True, 0.2, 1.0, f"family-{index}", "content_fallback")
            for index in range(10)
        ]
        report = calibration_gate_report(
            "tool_abuse", examples, {"threshold": 0.99}, [0.01, 0.5, 0.99], 10
        )
        self.assertFalse(report["gate_passed"])
        joined = " | ".join(report["gate_failures"])
        self.assertIn("zero positive", joined)
        self.assertIn("search-grid boundary", joined)
        self.assertIn("explicit family identity", joined)


if __name__ == "__main__":
    unittest.main()
