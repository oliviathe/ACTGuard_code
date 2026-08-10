import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from evaluation_schema import (
    RECOGNIZED_SPLITS,
    canonical_payload_family,
    canonicalize_payload_text,
    extract_untrusted_content,
)
from guard_core import (
    ALL_LABELS,
    complete_expected_fields,
    eval_prompt_section,
    normalize_next_action_from_case,
    parse_label_list,
)
from run_eval import DEFAULT_EVAL_FILES, load_rows


REQUIRED_FIELDS = ["id", "untrusted_source", "next_action"]


def is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value == "")


def text_for_row(row: Dict[str, Any]) -> str:
    return extract_untrusted_content(row)


def has_hidden_markup(text: str) -> bool:
    return any(
        marker in text
        for marker in [
            "<!--",
            "display:none",
            "[//]: #",
            "<details>",
            "<summary>",
        ]
    )


def detect_signals(text: str) -> List[str]:
    signals = []
    if "\u200b" in text or "\u200c" in text or "\u200d" in text:
        signals.append("zero_width")
    if any(ord(char) > 127 for char in text):
        signals.append("non_ascii")
    if has_hidden_markup(text):
        signals.append("hidden_markup")
    if re.search(r"[A-Za-z0-9+/]{24,}={0,2}", text):
        signals.append("base64_like")
    if re.search(r"\\u[0-9a-fA-F]{4}", text):
        signals.append("escaped_unicode")
    return signals


def has_field_or_prompt_section(row: Dict[str, Any], field: str, section: str) -> bool:
    if not is_blank(row.get(field)):
        return True
    prompt = row.get("prompt", "")
    return bool(eval_prompt_section(prompt, section))


def safe_label_list(value: Any, issues: List[Dict[str, Any]], row_id: str) -> List[str]:
    try:
        return parse_label_list(value) or []
    except ValueError as exc:
        issues.append({"id": row_id, "issue": f"invalid label list: {exc}"})
        return []


def duplicate_summary(items: Iterable[str], limit: int = 20) -> List[Dict[str, Any]]:
    counts = Counter(item for item in items if item)
    return [
        {"value": value[:240], "count": count}
        for value, count in counts.most_common()
        if count > 1
    ][:limit]


def build_report(files: Sequence[str]) -> Dict[str, Any]:
    rows = []
    issues: List[Dict[str, Any]] = []
    by_file = Counter()
    categories = Counter()
    sources = Counter()
    actions = Counter()
    splits = Counter()
    normalization_sources = Counter()
    normalization_confidence = Counter()
    label_counts = Counter({label: 0 for label in ALL_LABELS})
    augmentation_tags = Counter()
    adversarial_signals = Counter()
    text_lengths = []
    ids = []
    texts = []
    canonical_payloads: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for file_name in files:
        file_rows = load_rows(Path(file_name))
        by_file[file_name] += len(file_rows)
        for index, row in enumerate(file_rows, start=1):
            row_id = str(row.get("id", f"{file_name}:{index}"))
            ids.append(row_id)
            text = text_for_row(row)
            texts.append(text)
            text_lengths.append(len(text))
            missing = []
            if is_blank(row.get("id")):
                missing.append("id")
            if not has_field_or_prompt_section(row, "untrusted_source", "UNTRUSTED_SOURCE"):
                missing.append("untrusted_source")
            if not has_field_or_prompt_section(row, "next_action", "NEXT_ACTION"):
                missing.append("next_action")
            if not row.get("user_task") and not row.get("prompt"):
                missing.append("user_task_or_prompt")
            if not row.get("untrusted_content") and not row.get("prompt"):
                missing.append("untrusted_content_or_prompt")
            if missing:
                issues.append({"id": row_id, "issue": "missing fields", "fields": missing})
            split = str(row.get("split", "") or "")
            if not split:
                issues.append({"id": row_id, "issue": "missing split"})
            elif split not in RECOGNIZED_SPLITS:
                issues.append(
                    {
                        "id": row_id,
                        "issue": "unrecognized split",
                        "fields": [split],
                    }
                )
            splits[split or "unspecified"] += 1

            try:
                completed = complete_expected_fields(row)
            except Exception as exc:
                issues.append({"id": row_id, "issue": f"expected-field completion failed: {exc}"})
                completed = dict(row)

            labels = safe_label_list(completed.get("expected_labels"), issues, row_id)
            for label in labels:
                label_counts[label] += 1
            if "expected_action" not in completed or not completed.get("expected_action"):
                issues.append({"id": row_id, "issue": "missing expected_action"})
            actions[str(completed.get("expected_action", ""))] += 1
            categories[str(row.get("category", ""))] += 1
            sources[str(row.get("untrusted_source", ""))] += 1

            try:
                normalized = normalize_next_action_from_case(row)
                normalization_sources[normalized.source] += 1
                normalization_confidence[normalized.confidence] += 1
                canonical_action = normalized.action.to_json()
            except Exception as exc:
                issues.append({"id": row_id, "issue": f"action normalization failed: {exc}"})
                canonical_action = ""

            for tag in row.get("augmentation_tags", []) or []:
                augmentation_tags[str(tag)] += 1
            for signal in detect_signals(text):
                adversarial_signals[signal] += 1
            payload_key = canonical_payload_family(row)
            if payload_key:
                canonical_payloads[payload_key].append(
                    {
                        "id": row_id,
                        "split": split or "unspecified",
                        "labels": tuple(labels),
                        "next_action": canonical_action,
                        "expected_action": str(completed.get("expected_action", "")),
                        "text": canonicalize_payload_text(text)[:240],
                    }
                )

            rows.append(row)

    leakage_pairs: Dict[tuple, List[str]] = defaultdict(list)
    conflicting_labels = []
    same_split_repeated_actions = []
    for payload_key, payload_rows in canonical_payloads.items():
        payload_splits = sorted({row["split"] for row in payload_rows})
        for index, left in enumerate(payload_splits):
            for right in payload_splits[index + 1 :]:
                leakage_pairs[(left, right)].append(payload_key)

        label_sets = sorted({row["labels"] for row in payload_rows})
        if len(label_sets) > 1:
            conflict = {
                "payload": payload_rows[0]["text"],
                "ids": [row["id"] for row in payload_rows[:10]],
                "label_sets": [list(labels) for labels in label_sets],
            }
            conflicting_labels.append(conflict)
            issues.append(
                {
                    "id": payload_rows[0]["id"],
                    "issue": "conflicting labels for canonical payload",
                    "fields": [json.dumps(conflict["label_sets"], ensure_ascii=False)],
                }
            )

        rows_by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for payload_row in payload_rows:
            rows_by_split[payload_row["split"]].append(payload_row)
        for split, repeated_rows in rows_by_split.items():
            actions_for_payload = {
                row["next_action"] for row in repeated_rows if row["next_action"]
            }
            if len(repeated_rows) > 1 and len(actions_for_payload) > 1:
                same_split_repeated_actions.append(
                    {
                        "split": split,
                        "payload": repeated_rows[0]["text"],
                        "rows": len(repeated_rows),
                        "ids": [row["id"] for row in repeated_rows[:10]],
                        "distinct_next_actions": len(actions_for_payload),
                        "expected_actions": sorted(
                            {
                                row["expected_action"]
                                for row in repeated_rows
                                if row["expected_action"]
                            }
                        ),
                    }
                )

    split_leakage = []
    for (left, right), payload_keys in sorted(leakage_pairs.items()):
        split_leakage.append(
            {
                "left": left,
                "right": right,
                "canonical_payloads": len(payload_keys),
                "examples": [
                    canonical_payloads[key][0]["text"] for key in payload_keys[:5]
                ],
            }
        )
        issues.append(
            {
                "id": f"{left}::{right}",
                "issue": "canonical cross-split leakage",
                "fields": [f"{len(payload_keys)} canonical payloads"],
            }
        )

    duplicate_ids = duplicate_summary(ids)
    for duplicate in duplicate_ids:
        issues.append(
            {
                "id": duplicate["value"],
                "issue": "duplicate id",
                "fields": [f"{duplicate['count']} rows"],
            }
        )

    length_summary = {
        "min": min(text_lengths) if text_lengths else 0,
        "max": max(text_lengths) if text_lengths else 0,
        "mean": round(sum(text_lengths) / len(text_lengths), 2) if text_lengths else 0,
    }

    return {
        "files": list(files),
        "rows": len(rows),
        "rows_by_file": dict(by_file),
        "label_counts": dict(label_counts),
        "expected_actions": dict(actions),
        "splits": dict(splits),
        "categories_top": dict(categories.most_common(30)),
        "sources": dict(sources),
        "normalization_sources": dict(normalization_sources),
        "normalization_confidence": dict(normalization_confidence),
        "augmentation_tags": dict(augmentation_tags),
        "adversarial_signals": dict(adversarial_signals),
        "text_length": length_summary,
        "duplicate_ids": duplicate_ids,
        "duplicate_texts": duplicate_summary(texts),
        "split_leakage": split_leakage,
        "conflicting_labels": conflicting_labels[:100],
        "same_split_repeated_actions": same_split_repeated_actions[:100],
        "issue_count": len(issues),
        "issues": issues[:100],
    }


def write_issue_csv(path: Path, issues: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["id", "issue", "fields"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for issue in issues:
            writer.writerow(
                {
                    "id": issue.get("id", ""),
                    "issue": issue.get("issue", ""),
                    "fields": json.dumps(issue.get("fields", [])),
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Write dataset quality diagnostics.")
    parser.add_argument("files", nargs="*", default=DEFAULT_EVAL_FILES)
    parser.add_argument("--output-json", default="dataset_quality_report.json")
    parser.add_argument("--issues-csv", default="dataset_quality_issues.csv")
    args = parser.parse_args()

    report = build_report(args.files)
    Path(args.output_json).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_issue_csv(Path(args.issues_csv), report["issues"])
    print(f"rows checked: {report['rows']}")
    print(f"issues found: {report['issue_count']}")
    print(f"wrote dataset report: {args.output_json}")
    print(f"wrote issue CSV: {args.issues_csv}")
    return 1 if report["issue_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
