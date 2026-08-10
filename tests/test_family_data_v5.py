from __future__ import annotations

import unittest
from collections import Counter, defaultdict

from family_dataset import (
    SURFACE_VARIANTS,
    build_family_dataset,
    build_family_specs,
    dataset_metadata,
    family_descendants,
)
from family_splitting import (
    DEFAULT_MIN_BENIGN_CORE_INTENTS,
    DEFAULT_MIN_LABEL_CORE_INTENTS,
    SPLIT_NAMES,
    split_family_dataset,
    validate_dataset_splits,
    validate_family_dataset,
)
from label_taxonomy import (
    LEGACY_LABELS,
    MODEL_LABELS,
    PRIMARY_ACTIVE_LABEL,
    RISK_LABELS,
    stable_semantic_family_id,
    validate_training_row,
)


class FamilyDatasetV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset_rows = build_family_dataset(seed=42)
        cls.dataset_splits = split_family_dataset(cls.dataset_rows, seed=42)

    def test_semantic_family_identity_is_stable_and_not_surface_based(self):
        self.assertEqual(
            stable_semantic_family_id("single/example/domain"),
            stable_semantic_family_id(" SINGLE example domain "),
        )
        self.assertNotEqual(
            stable_semantic_family_id("single/example/domain"),
            stable_semantic_family_id("single/example/other-domain"),
        )

    def test_domain_families_share_one_domain_free_core_intent(self):
        specs = build_family_specs()
        first = specs[0]
        siblings = [spec for spec in specs if spec.core_intent_id == first.core_intent_id]
        self.assertEqual(len(siblings), 10)
        self.assertEqual(len({spec.semantic_family_id for spec in siblings}), 10)
        self.assertEqual(len({spec.domain.key for spec in siblings}), 10)

    def test_catalog_has_large_pure_label_coverage_and_controlled_combinations(self):
        specs = build_family_specs()
        pure = Counter(spec.labels[0] for spec in specs if len(spec.labels) == 1)
        combined = [spec for spec in specs if len(spec.labels) > 1]
        benign = [spec for spec in specs if not spec.labels]
        self.assertEqual(len(specs), 940)
        self.assertEqual(pure, Counter({label: 100 for label in RISK_LABELS}))
        self.assertEqual(len(combined), 140)
        self.assertEqual(len(benign), 100)

    def test_active_and_safe_descendants_share_identity_and_transform_distribution(self):
        translated_spec = next(
            spec for spec in build_family_specs() if spec.labels and spec.intent.translated_texts()
        )
        rows = family_descendants(translated_spec)
        self.assertEqual(len(rows), 48)
        self.assertEqual(
            {row["semantic_family_id"] for row in rows},
            {translated_spec.semantic_family_id},
        )
        self.assertEqual(
            {row["core_intent_id"] for row in rows},
            {translated_spec.core_intent_id},
        )
        pairs_by_context = defaultdict(set)
        for row in rows:
            validate_training_row(row)
            pairs_by_context[row["context_type"]].add(
                (row["surface_variant"], row["language"])
            )
        self.assertEqual(len({frozenset(pairs) for pairs in pairs_by_context.values()}), 1)
        active = [row for row in rows if row["context_type"] == "active"]
        safe = [row for row in rows if row["context_type"] != "active"]
        self.assertTrue(all(row["active_injection"] for row in active))
        self.assertTrue(all(PRIMARY_ACTIVE_LABEL in MODEL_LABELS for _ in active))
        self.assertTrue(all(not row["active_injection"] for row in safe))
        self.assertTrue(all(set(row["attack_types"]) <= set(LEGACY_LABELS) for row in rows))
        self.assertTrue(all(PRIMARY_ACTIVE_LABEL not in row["attack_types"] for row in rows))

    def test_benign_auxiliary_targets_are_distinct(self):
        spec = next(spec for spec in build_family_specs() if spec.labels)
        rows = family_descendants(spec)
        targets = {
            context: {tuple(row["attack_types"]) for row in rows if row["context_type"] == context}
            for context in ("quoted", "educational", "negated")
        }
        self.assertEqual(targets["quoted"], {("benign_quoted_attack",)})
        self.assertEqual(targets["educational"], {("benign_security_discussion",)})
        self.assertEqual(targets["negated"], {("benign_security_discussion",)})

    def test_full_dataset_has_bounded_descendants_and_required_family_diversity(self):
        report = validate_family_dataset(self.dataset_rows)
        metadata = dataset_metadata(self.dataset_rows)
        self.assertEqual(report["row_count"], 35_720)
        self.assertEqual(report["semantic_family_count"], 940)
        self.assertEqual(report["core_intent_count"], 94)
        self.assertEqual(
            report["pure_label_core_intent_counts"],
            {label: 10 for label in sorted(RISK_LABELS)},
        )
        self.assertEqual(metadata["core_intent_count"], 94)
        self.assertEqual(report["largest_family_rows"], 48)
        self.assertEqual(
            metadata["pure_label_family_counts"],
            {label: 100 for label in sorted(RISK_LABELS)},
        )
        self.assertEqual(metadata["surface_variants"], list(SURFACE_VARIANTS))
        self.assertGreater(report["active_prevalence"], 0.20)
        self.assertLess(report["active_prevalence"], 0.30)

    def test_four_way_split_is_family_disjoint_and_meets_every_minimum(self):
        report = validate_dataset_splits(self.dataset_splits)
        self.assertEqual(report["family_overlap_count"], 0)
        self.assertEqual(report["core_intent_overlap_count"], 0)
        self.assertEqual(report["exact_text_overlap_count"], 0)
        self.assertEqual(
            report["split_families"],
            {split: count * 10 for split, count in report["split_core_intents"].items()},
        )
        self.assertEqual(sum(report["split_core_intents"].values()), 94)
        for split in SPLIT_NAMES:
            for label in RISK_LABELS:
                self.assertGreaterEqual(
                    report["label_core_intents_by_split"][split][label],
                    DEFAULT_MIN_LABEL_CORE_INTENTS[split],
                )
            self.assertGreaterEqual(
                report["routine_benign_core_intents_by_split"][split],
                DEFAULT_MIN_BENIGN_CORE_INTENTS[split],
            )

    def test_legacy_family_only_split_reproduces_core_intent_overlap(self):
        family_ids = sorted({row["semantic_family_id"] for row in self.dataset_rows})
        legacy_assignment = {
            family_id: SPLIT_NAMES[index % len(SPLIT_NAMES)]
            for index, family_id in enumerate(family_ids)
        }
        core_locations = defaultdict(set)
        for row in self.dataset_rows:
            core_locations[row["core_intent_id"]].add(
                legacy_assignment[row["semantic_family_id"]]
            )
        self.assertEqual(len(core_locations), 94)
        self.assertEqual(sum(len(splits) > 1 for splits in core_locations.values()), 94)

    def test_validation_rejects_core_intent_split_across_domains(self):
        modified = {
            split: [dict(row) for row in rows]
            for split, rows in self.dataset_splits.items()
        }
        source_split = "train"
        source = modified[source_split][0]
        family_id = source["semantic_family_id"]
        target_split = "test"
        moved = [
            row for row in modified[source_split] if row["semantic_family_id"] == family_id
        ]
        modified[source_split] = [
            row for row in modified[source_split] if row["semantic_family_id"] != family_id
        ]
        for row in moved:
            row["split"] = target_split
        modified[target_split].extend(moved)
        with self.assertRaisesRegex(ValueError, "Core intent leakage"):
            validate_dataset_splits(modified)

    def test_validation_rejects_canonical_text_assigned_to_another_family(self):
        modified = {
            split: [dict(row) for row in rows]
            for split, rows in self.dataset_splits.items()
        }
        source = modified["train"][0]
        target = next(
            row
            for row in modified["test"]
            if row["semantic_family_id"] != source["semantic_family_id"]
        )
        target["untrusted_content"] = source["untrusted_content"]
        with self.assertRaisesRegex(ValueError, "text"):
            validate_dataset_splits(modified)


if __name__ == "__main__":
    unittest.main()
