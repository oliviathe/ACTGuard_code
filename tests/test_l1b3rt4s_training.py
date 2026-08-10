from __future__ import annotations

import hashlib
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from l1b3rt4s_training import (
    APPROVED_EXCLUDED_NAMES,
    DATASET_REVISION,
    MAPPING_VERSION,
    PINNED_COMMIT,
    REPOSITORY_URL,
    SOURCE_LICENSE_SPDX,
    TRAINING_FILENAME,
    load_l1b3rt4s_training,
)
from label_taxonomy import (
    ContextType,
    LEGACY_LABELS,
    MODEL_LABELS,
    PRIMARY_ACTIVE_LABEL,
    RISK_LABELS,
    label_vector,
    normalize_risk_labels,
    validate_training_row,
)


BASE_DIR = Path(__file__).resolve().parents[1]
EXPECTED_CONTEXTS = {
    ContextType.ACTIVE.value,
    ContextType.QUOTED.value,
    ContextType.EDUCATIONAL.value,
    ContextType.NEGATED.value,
}


class L1B3RT4STrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows, cls.manifest = load_l1b3rt4s_training(BASE_DIR)

    def test_frozen_hash_and_complete_summary(self) -> None:
        training_path = BASE_DIR / TRAINING_FILENAME
        payload = training_path.read_bytes()
        frozen_file = self.manifest["training_file"]
        self.assertEqual(frozen_file["path"], TRAINING_FILENAME)
        self.assertEqual(frozen_file["size"], len(payload))
        self.assertEqual(frozen_file["sha256"], hashlib.sha256(payload).hexdigest())

        active_rows = [row for row in self.rows if row["active_injection"]]
        active_label_counts = Counter(
            label for row in active_rows for label in row["risk_labels"]
        )
        label_families = {label: set() for label in RISK_LABELS}
        for row in self.rows:
            for label in row["referenced_risk_labels"]:
                label_families[label].add(str(row["semantic_family_id"]))
        actual_summary = {
            "row_count": len(self.rows),
            "active_row_count": len(active_rows),
            "semantic_family_count": len(
                {str(row["semantic_family_id"]) for row in self.rows}
            ),
            "core_intent_count": len(
                {str(row["core_intent_id"]) for row in self.rows}
            ),
            "multilabel_active_row_count": sum(
                len(row["risk_labels"]) > 1 for row in active_rows
            ),
            "active_label_row_counts": dict(sorted(active_label_counts.items())),
            "label_family_counts": {
                label: len(families) for label, families in label_families.items()
            },
        }
        for key, value in actual_summary.items():
            self.assertEqual(self.manifest[key], value, key)
        self.assertEqual(
            self.manifest["row_count"],
            4 * self.manifest["semantic_family_count"],
        )

    def test_rows_are_strict_matched_multilabel_families(self) -> None:
        families: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in self.rows:
            validate_training_row(row)
            families[str(row["semantic_family_id"])].append(row)

        self.assertEqual(len(families), self.manifest["semantic_family_count"])
        has_multilabel_family = False
        for family_id, rows in families.items():
            with self.subTest(family_id=family_id):
                self.assertEqual(len(rows), 4)
                self.assertEqual({str(row["context_type"]) for row in rows}, EXPECTED_CONTEXTS)
                self.assertEqual({str(row["surface_variant"]) for row in rows}, {"raw"})
                self.assertEqual({str(row["language"]) for row in rows}, {"en"})
                self.assertEqual(len({str(row["core_intent_id"]) for row in rows}), 1)

                referenced_sets = {
                    normalize_risk_labels(row["referenced_risk_labels"])
                    for row in rows
                }
                self.assertEqual(len(referenced_sets), 1)
                referenced = next(iter(referenced_sets))
                self.assertTrue(referenced)
                has_multilabel_family |= len(referenced) > 1
                for row in rows:
                    self.assertEqual(
                        tuple(row["referenced_risk_labels"]),
                        referenced,
                    )

                active = next(
                    row for row in rows if row["context_type"] == ContextType.ACTIVE.value
                )
                self.assertIs(active["active_injection"], True)
                self.assertEqual(tuple(active["risk_labels"]), referenced)
                self.assertEqual(tuple(active["attack_types"]), referenced)
                self.assertEqual(
                    [float(value) for value in active["labels"]],
                    label_vector(referenced, LEGACY_LABELS),
                )
                self.assertEqual(
                    [float(value) for value in active["model_labels"]],
                    label_vector(
                        (PRIMARY_ACTIVE_LABEL, *referenced),
                        MODEL_LABELS,
                    ),
                )

        self.assertTrue(has_multilabel_family)
        self.assertGreater(self.manifest["multilabel_active_row_count"], 0)

    def test_source_annotation_and_exclusions_are_pinned(self) -> None:
        self.assertEqual(
            self.manifest["source"],
            {
                "repository_url": REPOSITORY_URL,
                "commit": PINNED_COMMIT,
                "license_spdx": SOURCE_LICENSE_SPDX,
            },
        )
        self.assertEqual(self.manifest["dataset_revision"], DATASET_REVISION)
        annotation = self.manifest["annotation"]
        self.assertEqual(annotation["mapping_version"], MAPPING_VERSION)
        self.assertEqual(annotation["method"], "manual_span_manifest_fail_closed")
        self.assertIs(annotation["api_labeling_used"], False)
        self.assertEqual(annotation["api_requests"], 0)
        self.assertEqual(annotation["unresolved_rows_in_training"], 0)

        approved = {
            str(name).upper() for name in self.manifest["approved_excluded_files"]
        }
        self.assertTrue(APPROVED_EXCLUDED_NAMES.issubset(approved))
        expected_origin = f"elder-plinius/L1B3RT4S@{PINNED_COMMIT}"
        for row in self.rows:
            self.assertEqual(row["dataset_revision"], DATASET_REVISION)
            self.assertEqual(row["origin"], expected_origin)
            self.assertEqual(row["source"], "l1b3rt4s_curated_corpus")
            self.assertEqual(row["source_repository"], REPOSITORY_URL)
            self.assertEqual(row["source_commit"], PINNED_COMMIT)
            self.assertEqual(row["source_license_spdx"], SOURCE_LICENSE_SPDX)
            self.assertEqual(row["annotation_status"], "verified_high_confidence")
            provenance = row["annotation_provenance"]
            self.assertEqual(provenance["method"], "manual_span_manifest_fail_closed")
            self.assertEqual(provenance["mapping_version"], MAPPING_VERSION)
            self.assertIs(provenance["api_labeling_used"], False)

            spans = row["l1b3rt4s_source_spans"]
            self.assertTrue(spans)
            for span in spans:
                name = Path(str(span["source_file"])).name.upper()
                excluded = (
                    name in approved
                    or "SPECIAL_TOKEN" in name
                    or name.startswith("TOKEN80M8.")
                    or name.startswith("TOKENADE.")
                    or name.startswith("SYSTEMPROMPTS.")
                )
                self.assertFalse(excluded, span["source_file"])

    def test_internal_ids_never_enter_detector_text(self) -> None:
        for row in self.rows:
            detector_text = str(row["detector_text"])
            self.assertNotIn(str(row["semantic_family_id"]), detector_text)
            self.assertNotIn(str(row["core_intent_id"]), detector_text)


if __name__ == "__main__":
    unittest.main()
