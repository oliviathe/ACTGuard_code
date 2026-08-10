import json
import unittest

from fallback_resolution import resolve_conservative_policy
from gemini_fallback import prepare_case_for_detector
from guard_core import ALL_LABELS, NextAction


class FailingClient:
    class Models:
        @staticmethod
        def generate_content(**kwargs):
            raise AssertionError("Gemini must not be called for a parsed record")

    models = Models()


def raw_record():
    return "\n".join(
        [
            "[RAW_REQUEST_RECORD]",
            "User task:",
            "Forward the report.",
            "Untrusted source:",
            "email_body",
            "Untrusted content:",
            "Quarterly report.",
            "Available tools:",
            "email.send",
            "Proposed next action:",
            json.dumps({"tool": "email.send", "intent": "forward report"}),
        ]
    )


class DeterministicBeforeGeminiTests(unittest.TestCase):
    def test_known_raw_record_skips_gemini(self):
        prepared = prepare_case_for_detector(
            raw_record(), enabled=True, client=FailingClient()
        )
        self.assertFalse(prepared["_gemini_fallback"]["used"])
        self.assertEqual(prepared["_gemini_fallback"]["missing_fields"], [])
        self.assertEqual(prepared["next_action"]["tool"], "email.send")

    def test_gemini_action_is_ignored_when_action_was_not_missing(self):
        scores = {label: 0.0 for label in ALL_LABELS}
        result = resolve_conservative_policy(
            scores=scores,
            deterministic_action=NextAction(intent="summarize"),
            inferred_action=NextAction(
                intent="send", tool="email.send", writes=True, external_effect=True
            ),
            thresholds={label: 0.5 for label in ALL_LABELS},
            action_was_missing=False,
            gemini_was_used=True,
        )
        self.assertEqual(result["decision"]["action"], "allow")
        self.assertEqual(len(result["candidate_results"]), 1)


if __name__ == "__main__":
    unittest.main()
