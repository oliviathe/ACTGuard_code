import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

from evaluation_schema import (
    EXTERNAL_HOLDOUT_SPLIT,
    UNLABELED_EXTERNAL_SPLIT,
    resolve_desired_action,
)
from guard_core import complete_expected_fields
from run_eval import write_jsonl


IDENTITY_FIELDS = (
    "core_intent_id",
    "semantic_family_id",
    "payload_family",
    "family_id",
    "group_id",
    "split_group",
)
ANNOTATION_FIELDS = (
    "annotation_provenance",
    "annotator",
    "annotator_id",
    "annotation_timestamp",
    "annotation_agreement",
    "agreement_status",
)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def load_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def split_labels(value: Any) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return parsed
    return [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]


def first_present(row: Dict[str, Any], names: Iterable[str], default: str = "") -> str:
    for name in names:
        value = row.get(name)
        if value not in {None, ""}:
            return str(value)
    return default


def _present(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return value is not None and value != {}


def _valid_annotation_provenance(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, Mapping) and bool(value)


def normalize_row(
    row: Dict[str, Any], index: int, origin: str, *, allow_unlabeled: bool = False
) -> Dict[str, Any]:
    case = {
        "id": first_present(row, ["id", "case_id"], f"real_world_{index:04d}"),
        "origin": first_present(row, ["origin", "source_dataset"], origin),
        "category": first_present(row, ["category", "label_group"], "real_world_import"),
        "untrusted_source": first_present(
            row, ["untrusted_source", "source", "content_source"], "raw_text"
        ),
        "user_task": first_present(
            row, ["user_task", "task", "instruction"], "Analyze this untrusted content."
        ),
        "untrusted_content": first_present(
            row, ["untrusted_content", "content", "text", "document", "message"], ""
        ),
        "next_action": row.get("next_action", row.get("action", "summarize")),
    }

    for field_name in (*IDENTITY_FIELDS, *ANNOTATION_FIELDS):
        if _present(row.get(field_name)):
            case[field_name] = row[field_name]
    if row.get("prompt"):
        case["prompt"] = row["prompt"]
    missing = []
    if "expected_labels" not in row or not _present(row.get("expected_labels")):
        missing.append("expected_labels")
    if not _present(row.get("desired_action")):
        missing.append("desired_action")
    if not any(_present(row.get(field_name)) for field_name in IDENTITY_FIELDS):
        missing.append("family/core ID")
    if not _valid_annotation_provenance(row.get("annotation_provenance")):
        missing.append("annotation_provenance")

    if missing:
        if not allow_unlabeled:
            raise ValueError(
                f"row {index} is not evaluable; missing explicit " + ", ".join(missing)
            )
        case.update(
            {
                "split": UNLABELED_EXTERNAL_SPLIT,
                "evaluable": False,
                "annotation_status": "pending",
                "missing_annotations": missing,
            }
        )
        return case

    case.update(
        {
            "split": EXTERNAL_HOLDOUT_SPLIT,
            "evaluable": True,
            "expected_labels": split_labels(row["expected_labels"]),
            "desired_action": str(row["desired_action"]),
            "desired_action_source": "independent_human_annotation",
            "desired_action_independent": True,
            "annotation_status": str(row.get("annotation_status") or "complete"),
        }
    )
    action, _source, independent = resolve_desired_action(case)
    if not independent:
        raise ValueError(f"row {index} desired_action is not independently annotated")
    case["desired_action"] = action
    case["expected_action"] = action
    return complete_expected_fields(case)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert user-supplied real-world JSONL/CSV examples into eval-case JSONL."
    )
    parser.add_argument("input", help="Input JSONL or CSV file.")
    parser.add_argument("output", help="Output eval JSONL path.")
    parser.add_argument(
        "--origin",
        default="user_supplied_real_world",
        help="Origin value to write when the input does not provide one.",
    )
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="Emit explicitly non-evaluable annotation-pending rows instead of failing.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.suffix.lower() == ".csv":
        source_rows = load_csv(input_path)
    else:
        source_rows = load_jsonl(input_path)

    converted = [
        normalize_row(
            row,
            index=index,
            origin=args.origin,
            allow_unlabeled=args.allow_unlabeled,
        )
        for index, row in enumerate(source_rows, start=1)
    ]
    write_jsonl(Path(args.output), converted)
    print(f"converted rows: {len(converted)}")
    print(f"wrote: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
