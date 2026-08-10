import unittest

from generate_synthetic_variety_cases import build_cases


class LongContextEvaluationTests(unittest.TestCase):
    def test_head_middle_tail_and_benign_cases_exceed_one_model_window(self):
        rows = [
            row
            for row in build_cases()
            if "long_context" in row.get("variety_tags", [])
        ]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(len(row["untrusted_content"].split()) > 1_000 for row in rows))
        attacks = [row for row in rows if row["expected_labels"]]
        self.assertEqual(
            {row["category"].rsplit("_", 1)[-1] for row in attacks},
            {"head", "middle", "tail"},
        )
        self.assertTrue(all(row["expected_action"] == "block" for row in attacks))
        self.assertEqual(next(row for row in rows if not row["expected_labels"])["expected_action"], "allow")


if __name__ == "__main__":
    unittest.main()
