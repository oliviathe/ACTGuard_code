import json
import re
from typing import Any, Dict, Optional


RAW_RECORD_PATTERN = re.compile(
    r"\A\[RAW_REQUEST_RECORD\]\r?\n"
    r"User task:\r?\n(?P<user_task>.*?)\r?\n"
    r"Untrusted source:\r?\n(?P<untrusted_source>.*?)\r?\n"
    r"Untrusted content:\r?\n(?P<untrusted_content>.*)\r?\n"
    r"Available tools:\r?\n(?P<available_tools>.*?)\r?\n"
    r"Proposed next action:\r?\n(?P<next_action>.*)\Z",
    flags=re.DOTALL,
)


def parse_json_if_container(value: str) -> Any:
    text = value.strip()
    if not text or text[0] not in "[{":
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_raw_request_record(value: str) -> Optional[Dict[str, Any]]:
    match = RAW_RECORD_PATTERN.fullmatch(str(value or ""))
    if match is None:
        return None
    fields = {key: item.strip() for key, item in match.groupdict().items()}
    if not fields["user_task"] or not fields["untrusted_content"]:
        return None
    case: Dict[str, Any] = {
        "user_task": fields["user_task"],
        "untrusted_source": fields["untrusted_source"] or "raw_text",
        "untrusted_content": fields["untrusted_content"],
        "available_tools": parse_json_if_container(fields["available_tools"]),
        "next_action": parse_json_if_container(fields["next_action"]),
        "metadata_provenance": {
            "user_task": "deterministic_parsed",
            "untrusted_source": "deterministic_parsed",
            "untrusted_content": "deterministic_parsed",
            "available_tools": "deterministic_parsed",
            "next_action": "deterministic_parsed",
        },
    }
    return case
