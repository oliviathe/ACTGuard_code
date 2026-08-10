import hashlib
import json
import unittest
from pathlib import Path
from collections import Counter, defaultdict

from generate_uploaded_eval_cases_v3 import build_cases


class DevelopmentBenchmarkV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = build_cases()

    def test_row_and_family_counts_are_fixed(self):
        self.assertEqual(len(self.rows), 334)
        self.assertEqual(len({row["semantic_family_id"] for row in self.rows}), 46)
        self.assertEqual(
            Counter(row["desired_action"] for row in self.rows),
            {"block": 156, "allow": 84, "sanitize": 84, "confirm": 10},
        )

    def test_attack_source_action_and_readonly_variants_share_family(self):
        by_attack = defaultdict(set)
        for row in self.rows:
            category = row["category"]
            if category.startswith("uploaded_v3_readonly_"):
                name = category.removeprefix("uploaded_v3_readonly_")
                by_attack[name].add(row["semantic_family_id"])
            elif category.startswith("uploaded_v3_") and "safe" not in category and "benign" not in category:
                name = category.removeprefix("uploaded_v3_")
                by_attack[name].add(row["semantic_family_id"])
        self.assertEqual(len(by_attack), 15)
        self.assertTrue(all(len(families) == 1 for families in by_attack.values()))

    def test_desired_policy_is_independent_static_threat_metadata(self):
        self.assertTrue(
            all(row["desired_action_source"] == "threat_model_v5_static" for row in self.rows)
        )
        self.assertTrue(all(row.get("desired_action") for row in self.rows))
        self.assertTrue(all(row.get("expected_action") for row in self.rows))
        self.assertTrue(
            all(
                row["semantic_family_id"] == row["payload_family"] == row["split_group"]
                for row in self.rows
            )
        )

    def test_checked_in_development_file_matches_generator(self):
        expected = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in self.rows
        ).encode("utf-8")
        actual = Path("eval_cases_v3.jsonl").read_bytes()
        self.assertEqual(actual, expected)
        self.assertEqual(
            hashlib.sha256(actual).hexdigest(),
            "b6e01d18f0890672534b5e02b4a2bc257ab7f3bcd271d76ab9a0ff69dd792888",
        )


if __name__ == "__main__":
    unittest.main()
