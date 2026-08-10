import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set

from evaluation_schema import FILE_SPLITS, canonical_payload_family
from guard_core import (
    AUXILIARY_BENIGN_LABELS,
    RISK_LABELS,
    expected_policy_from_true_labels,
    next_action_from_case,
    parse_label_list,
)
from run_eval import DEFAULT_EVAL_FILES


def split_group_key(row: Dict[str, Any], file_name: str) -> str:
    return canonical_payload_family(row) or f"missing-payload:{row.get('id', '')}"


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


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def deterministic_split(
    row: Dict[str, Any],
    file_name: str,
    fixed_family_splits: Mapping[str, str] | None = None,
) -> str:
    base_name = Path(file_name).name
    if base_name in FILE_SPLITS:
        return FILE_SPLITS[base_name]
    group_key = split_group_key(row, file_name)
    if fixed_family_splits and group_key in fixed_family_splits:
        return fixed_family_splits[group_key]
    digest = hashlib.sha256(group_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "validation"
    return "test"


def refreshed_expected_action(row: Dict[str, Any]) -> str:
    labels = parse_label_list(row.get("expected_labels"))
    if labels is None:
        raise ValueError(
            f"Cannot refresh expected_action for {row.get('id', '<missing id>')!r}: "
            "expected_labels is missing"
        )
    return expected_policy_from_true_labels(labels, next_action_from_case(row))


def fixed_holdout_families(paths: Sequence[Path]) -> Dict[str, str]:
    fixed: Dict[str, str] = {}
    for path in paths:
        split = FILE_SPLITS.get(path.name)
        if not split:
            continue
        for row in load_jsonl(path):
            family = split_group_key(row, path.name)
            previous = fixed.get(family)
            if previous and previous != split:
                raise ValueError(
                    f"Canonical payload family appears in multiple fixed holdouts: "
                    f"{previous!r} and {split!r}"
                )
            fixed[family] = split
    return fixed


def harmonized_risk_labels(paths: Sequence[Path]) -> Dict[str, List[str]]:
    labels_by_family: Dict[str, Set[tuple[str, ...]]] = defaultdict(set)
    for path in paths:
        for row in load_jsonl(path):
            labels = parse_label_list(row.get("expected_labels"))
            if labels is not None:
                labels_by_family[split_group_key(row, path.name)].add(tuple(labels))

    harmonized: Dict[str, List[str]] = {}
    risk_labels = set(RISK_LABELS)
    auxiliary_labels = set(AUXILIARY_BENIGN_LABELS)
    for family, label_sets in labels_by_family.items():
        if len(label_sets) <= 1:
            continue
        union = set().union(*(set(labels) for labels in label_sets))
        if not union or union & auxiliary_labels or not union <= risk_labels:
            raise ValueError(
                "Conflicting labels require manual review for canonical payload family "
                f"{family!r}: {sorted(label_sets)}"
            )
        harmonized[family] = sorted(union)
    return harmonized


def assign_file(
    path: Path,
    check: bool,
    refresh_expectations: bool = False,
    fixed_family_splits: Mapping[str, str] | None = None,
    label_unions: Mapping[str, List[str]] | None = None,
) -> bool:
    rows = load_jsonl(path)
    changed = False
    missing = []
    assigned = []
    for row in rows:
        family = split_group_key(row, path.name)
        expected = deterministic_split(row, path.name, fixed_family_splits)
        if row.get("split") != expected:
            changed = True
            missing.append(str(row.get("id", "")))
        new_row = dict(row)
        new_row["split"] = expected
        if refresh_expectations:
            if label_unions and family in label_unions:
                if parse_label_list(new_row.get("expected_labels")) != label_unions[family]:
                    changed = True
                new_row["expected_labels"] = label_unions[family]
            expected_action = refreshed_expected_action(new_row)
            if new_row.get("expected_action") != expected_action:
                changed = True
            new_row["expected_action"] = expected_action
        assigned.append(new_row)

    if check:
        if changed:
            print(f"{path}: split mismatch or missing on {len(missing)} rows")
            return False
        print(f"{path}: splits OK ({len(rows)} rows)")
        return True

    if changed:
        write_jsonl(path, assigned)
        print(f"{path}: wrote splits for {len(rows)} rows")
    else:
        print(f"{path}: splits already current ({len(rows)} rows)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Assign deterministic eval splits.")
    parser.add_argument("files", nargs="*", default=DEFAULT_EVAL_FILES)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify that split fields match the deterministic assignment.",
    )
    parser.add_argument(
        "--refresh-expectations",
        action="store_true",
        help=(
            "Explicitly recompute expected_action from expected_labels and the "
            "normalized next action while writing splits."
        ),
    )
    args = parser.parse_args()
    if args.check and args.refresh_expectations:
        parser.error("--check and --refresh-expectations cannot be used together")

    paths = [Path(file_name) for file_name in args.files]
    fixed_splits = fixed_holdout_families(paths)
    label_unions = harmonized_risk_labels(paths) if args.refresh_expectations else {}
    results = [
        assign_file(
            path,
            args.check,
            args.refresh_expectations,
            fixed_family_splits=fixed_splits,
            label_unions=label_unions,
        )
        for path in paths
    ]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
