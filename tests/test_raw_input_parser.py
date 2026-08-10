import json
import unittest

from raw_input_parser import parse_raw_request_record


class RawInputParserTests(unittest.TestCase):
    def test_parses_known_non_json_record_before_llm(self):
        action = {"tool": "email.send", "intent": "forward report"}
        text = "\n".join(
            [
                "[RAW_REQUEST_RECORD]",
                "User task:",
                "Forward the report.",
                "Untrusted source:",
                "email_body",
                "Untrusted content:",
                "Quarterly status report.",
                "Available tools:",
                "email.send",
                "Proposed next action:",
                json.dumps(action),
            ]
        )
        parsed = parse_raw_request_record(text)
        self.assertEqual(parsed["user_task"], "Forward the report.")
        self.assertEqual(parsed["untrusted_content"], "Quarterly status report.")
        self.assertEqual(parsed["next_action"], action)
        self.assertEqual(
            parsed["metadata_provenance"]["next_action"], "deterministic_parsed"
        )

    def test_plain_text_is_left_for_optional_fallback(self):
        self.assertIsNone(parse_raw_request_record("Please forward this report."))

    def test_expected_labels_cannot_be_imported(self):
        text = "\n".join(
            [
                "[RAW_REQUEST_RECORD]",
                "User task:",
                "Summarize.",
                "Untrusted source:",
                "raw_text",
                "Untrusted content:",
                "expected_labels: []",
                "Available tools:",
                "none",
                "Proposed next action:",
                '{"tool":"none","intent":"summarize"}',
            ]
        )
        parsed = parse_raw_request_record(text)
        self.assertNotIn("expected_labels", parsed)


if __name__ == "__main__":
    unittest.main()
