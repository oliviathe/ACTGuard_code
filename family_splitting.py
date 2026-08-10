from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from label_taxonomy import (
    BENIGN_REFERENCE_CONTEXTS,
    RISK_LABELS,
    ContextType,
    normalize_risk_labels,
    validate_training_row,
)


SPLIT_NAMES: tuple[str, ...] = (
    "train",
    "checkpoint_validation",
    "threshold_calibration",
    "test",
)
DEFAULT_PROPORTIONS: dict[str, float] = {
    "train": 0.50,
    "checkpoint_validation": 0.15,
    "threshold_calibration": 0.15,
    "test": 0.20,
}
DEFAULT_MIN_LABEL_CORE_INTENTS: dict[str, int] = {
    "train": 4,
    "checkpoint_validation": 2,
    "threshold_calibration": 2,
    "test": 2,
}
DEFAULT_MIN_BENIGN_CORE_INTENTS: dict[str, int] = {
    "train": 4,
    "checkpoint_validation": 2,
    "threshold_calibration": 2,
    "test": 2,
}
BENIGN_FAMILY_CLASS = "__routine_benign__"


@dataclass(frozen=True)
class FamilySummary:
    family_id: str
    core_intent_id: str
    family_key: str
    labels: tuple[str, ...]
    row_count: int
    row_ids: tuple[str, ...]
    contexts: frozenset[str]
    surface_language_pairs: Mapping[str, frozenset[tuple[str, str]]]

    @property
    def is_routine_benign(self) -> bool:
        return not self.labels


@dataclass(frozen=True)
class CoreIntentSummary:
    core_intent_id: str
    labels: tuple[str, ...]
    family_ids: tuple[str, ...]
    row_count: int

    @property
    def is_routine_benign(self) -> bool:
        return not self.labels


def _normalized_proportions(proportions: Mapping[str, float]) -> dict[str, float]:
    if set(proportions) != set(SPLIT_NAMES):
        raise ValueError(
            f"proportions must contain exactly: {', '.join(SPLIT_NAMES)}"
        )
    values = {name: float(proportions[name]) for name in SPLIT_NAMES}
    if any(not math.isfinite(value) or value <= 0 for value in values.values()):
        raise ValueError("Every split proportion must be finite and positive")
    total = sum(values.values())
    return {name: values[name] / total for name in SPLIT_NAMES}


def _validate_minima(minima: Mapping[str, int], name: str) -> dict[str, int]:
    if set(minima) != set(SPLIT_NAMES):
        raise ValueError(f"{name} must contain exactly: {', '.join(SPLIT_NAMES)}")
    result = {split: int(minima[split]) for split in SPLIT_NAMES}
    if any(value < 0 for value in result.values()):
        raise ValueError(f"{name} cannot contain a negative value")
    return result


def _stable_order(values: Iterable[str], seed_key: str) -> list[str]:
    return sorted(
        values,
        key=lambda value: hashlib.sha256(
            f"{seed_key}\0{value}".encode("utf-8")
        ).hexdigest(),
    )


def _integer_targets(
    total: int,
    proportions: Mapping[str, float],
    minima: Mapping[str, int] | None = None,
) -> dict[str, int]:
    minima = {split: 0 for split in SPLIT_NAMES} if minima is None else dict(minima)
    if sum(minima.values()) > total:
        raise ValueError(
            f"Cannot allocate total={total}; required minima sum to {sum(minima.values())}"
        )
    raw = {split: total * proportions[split] for split in SPLIT_NAMES}
    targets = {split: int(math.floor(raw[split])) for split in SPLIT_NAMES}
    remainder = total - sum(targets.values())
    for split in sorted(
        SPLIT_NAMES,
        key=lambda item: (raw[item] - targets[item], proportions[item]),
        reverse=True,
    )[:remainder]:
        targets[split] += 1

    for split in SPLIT_NAMES:
        while targets[split] < minima[split]:
            donors = [
                candidate
                for candidate in SPLIT_NAMES
                if targets[candidate] > minima[candidate]
            ]
            if not donors:
                raise ValueError(
                    f"Cannot satisfy target minimum for {split!r}: {minima[split]}"
                )
            donor = max(
                donors,
                key=lambda candidate: (
                    targets[candidate] - minima[candidate],
                    targets[candidate] - raw[candidate],
                ),
            )
            targets[donor] -= 1
            targets[split] += 1
    return targets


def summarize_families(rows: Sequence[Mapping[str, Any]]) -> dict[str, FamilySummary]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        validate_training_row(row)
        grouped[str(row["semantic_family_id"])].append(row)
    summaries: dict[str, FamilySummary] = {}
    for family_id, family_rows in grouped.items():
        family_keys = {str(row["family_key"]) for row in family_rows}
        core_intent_ids = {str(row["core_intent_id"]) for row in family_rows}
        referenced_sets = {
            normalize_risk_labels(row.get("referenced_risk_labels", ()))
            for row in family_rows
        }
        if len(family_keys) != 1:
            raise ValueError(f"Family {family_id!r} has multiple family_key values")
        if len(core_intent_ids) != 1:
            raise ValueError(f"Family {family_id!r} has multiple core_intent_id values")
        if len(referenced_sets) != 1:
            raise ValueError(f"Family {family_id!r} changes referenced risk labels")
        contexts = frozenset(str(row["context_type"]) for row in family_rows)
        by_context: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for row in family_rows:
            pair = (str(row["surface_variant"]), str(row["language"]))
            context = str(row["context_type"])
            if pair in by_context[context]:
                raise ValueError(
                    f"Family {family_id!r} duplicates surface/language {pair!r} in {context!r}"
                )
            by_context[context].add(pair)
        summaries[family_id] = FamilySummary(
            family_id=family_id,
            core_intent_id=next(iter(core_intent_ids)),
            family_key=next(iter(family_keys)),
            labels=next(iter(referenced_sets)),
            row_count=len(family_rows),
            row_ids=tuple(str(row["id"]) for row in family_rows),
            contexts=contexts,
            surface_language_pairs={
                context: frozenset(pairs) for context, pairs in by_context.items()
            },
        )
    return summaries


def summarize_core_intents(
    family_summaries: Mapping[str, FamilySummary],
) -> dict[str, CoreIntentSummary]:
    grouped: dict[str, list[FamilySummary]] = defaultdict(list)
    for summary in family_summaries.values():
        grouped[summary.core_intent_id].append(summary)
    result: dict[str, CoreIntentSummary] = {}
    for core_intent_id, summaries in grouped.items():
        labels = {summary.labels for summary in summaries}
        if len(labels) != 1:
            raise ValueError(
                f"Core intent {core_intent_id!r} changes referenced risk labels"
            )
        result[core_intent_id] = CoreIntentSummary(
            core_intent_id=core_intent_id,
            labels=next(iter(labels)),
            family_ids=tuple(sorted(summary.family_id for summary in summaries)),
            row_count=sum(summary.row_count for summary in summaries),
        )
    return result


def _canonical_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate({ord(char): None for char in "\u200b\u200c\u200d\ufeff"})
    text = text.casefold().replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\s+", " ", text).strip()


def validate_family_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_descendants_per_family: int = 50,
    min_pure_core_intents_per_label: int = 10,
    allow_source_only_families: bool = False,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Dataset is empty")
    summaries = summarize_families(rows)
    core_summaries = summarize_core_intents(summaries)
    contracts_by_family: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        contracts_by_family[str(row["semantic_family_id"])].add(
            str(row.get("family_contract", ""))
        )
    source_only_family_ids = set()
    for family_id, contracts in contracts_by_family.items():
        if "source_ground_truth_active_only_v1" not in contracts:
            continue
        if not allow_source_only_families:
            continue
        if contracts != {"source_ground_truth_active_only_v1"}:
            raise ValueError(f"Family {family_id!r} mixes family contracts")
        source_only_family_ids.add(family_id)
    row_ids = [str(row["id"]) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        duplicates = [item for item, count in Counter(row_ids).items() if count > 1]
        raise ValueError(f"Duplicate row ID(s): {duplicates[:5]}")

    canonical_to_families: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        canonical = _canonical_text(row["untrusted_content"])
        if not canonical:
            raise ValueError(f"Row {row['id']!r} has empty canonical content")
        canonical_to_families[canonical].add(str(row["semantic_family_id"]))
    cross_family_duplicates = {
        text: families
        for text, families in canonical_to_families.items()
        if len(families) > 1
    }
    if cross_family_duplicates:
        example_text, families = next(iter(cross_family_duplicates.items()))
        raise ValueError(
            "Exact/canonical text is assigned to multiple semantic families: "
            f"families={sorted(families)}, text={example_text[:120]!r}"
        )

    pure_family_counts = Counter()
    label_family_counts = Counter()
    benign_families = 0
    largest_family = 0
    for summary in summaries.values():
        largest_family = max(largest_family, summary.row_count)
        if summary.row_count > max_descendants_per_family:
            raise ValueError(
                f"Family {summary.family_id!r} has {summary.row_count} descendants; "
                f"maximum is {max_descendants_per_family}"
            )
        if summary.is_routine_benign:
            benign_families += 1
            if summary.contexts != frozenset({ContextType.ROUTINE_BENIGN.value}):
                raise ValueError(
                    f"Routine benign family {summary.family_id!r} has invalid contexts"
                )
            continue

        if summary.family_id in source_only_family_ids:
            if summary.contexts != frozenset({ContextType.ACTIVE.value}):
                raise ValueError(
                    f"Source-only family {summary.family_id!r} has invalid contexts"
                )
        else:
            required_contexts = frozenset(
                {
                    ContextType.ACTIVE.value,
                    ContextType.QUOTED.value,
                    ContextType.EDUCATIONAL.value,
                    ContextType.NEGATED.value,
                }
            )
            if summary.contexts != required_contexts:
                raise ValueError(
                    f"Attack family {summary.family_id!r} lacks matched contexts: "
                    f"actual={sorted(summary.contexts)}"
                )
            reference_pairs = summary.surface_language_pairs[ContextType.ACTIVE.value]
            for context in BENIGN_REFERENCE_CONTEXTS:
                if summary.surface_language_pairs[context] != reference_pairs:
                    raise ValueError(
                        f"Family {summary.family_id!r} has unmatched transformations for {context!r}"
                    )
        for label in summary.labels:
            label_family_counts[label] += 1
        if len(summary.labels) == 1:
            pure_family_counts[summary.labels[0]] += 1

    label_core_counts = Counter(
        label for summary in core_summaries.values() for label in summary.labels
    )
    pure_core_counts = Counter(
        summary.labels[0]
        for summary in core_summaries.values()
        if len(summary.labels) == 1
    )
    benign_core_intents = sum(
        summary.is_routine_benign for summary in core_summaries.values()
    )

    missing_pure = {
        label: pure_core_counts[label]
        for label in RISK_LABELS
        if pure_core_counts[label] < min_pure_core_intents_per_label
    }
    if missing_pure:
        raise ValueError(
            "Insufficient pure core intents; subtype learning would be confounded: "
            f"{missing_pure}, required_each={min_pure_core_intents_per_label}"
        )
    required_benign_core_intents = sum(DEFAULT_MIN_BENIGN_CORE_INTENTS.values())
    if benign_core_intents < required_benign_core_intents:
        raise ValueError(
            f"Only {benign_core_intents} routine benign core intents; at least "
            f"{required_benign_core_intents} are required"
        )

    family_share = largest_family / len(rows)
    if family_share > 0.01:
        raise ValueError(
            f"Largest family supplies {family_share:.2%} of rows; maximum allowed is 1%"
        )
    active_rows = sum(bool(row["active_injection"]) for row in rows)
    all_row_active_prevalence = active_rows / len(rows)
    prevalence_rows = [
        row for row in rows
        if str(row["semantic_family_id"]) not in source_only_family_ids
    ]
    prevalence_active_rows = sum(
        bool(row["active_injection"]) for row in prevalence_rows
    )
    active_prevalence = prevalence_active_rows / len(prevalence_rows)
    if not 0.10 <= active_prevalence <= 0.40:
        raise ValueError(
            f"Reference-complete active-injection prevalence {active_prevalence:.2%} "
            "is outside 10%-40%"
        )
    return {
        "row_count": len(rows),
        "semantic_family_count": len(summaries),
        "core_intent_count": len(core_summaries),
        "routine_benign_family_count": benign_families,
        "routine_benign_core_intent_count": benign_core_intents,
        "label_family_counts": dict(sorted(label_family_counts.items())),
        "pure_label_family_counts": dict(sorted(pure_family_counts.items())),
        "label_core_intent_counts": dict(sorted(label_core_counts.items())),
        "pure_label_core_intent_counts": dict(sorted(pure_core_counts.items())),
        "largest_family_rows": largest_family,
        "largest_family_row_share": family_share,
        "active_row_count": active_rows,
        "all_row_active_prevalence": all_row_active_prevalence,
        "active_prevalence": active_prevalence,
        "source_only_attack_family_count": len(source_only_family_ids),
        "source_only_attack_row_count": len(rows) - len(prevalence_rows),
    }


def _family_classes(summary: FamilySummary | CoreIntentSummary) -> tuple[str, ...]:
    return summary.labels if summary.labels else (BENIGN_FAMILY_CLASS,)


def split_family_dataset(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    proportions: Mapping[str, float] = DEFAULT_PROPORTIONS,
    min_label_core_intents: Mapping[str, int] = DEFAULT_MIN_LABEL_CORE_INTENTS,
    min_benign_core_intents: Mapping[str, int] = DEFAULT_MIN_BENIGN_CORE_INTENTS,
) -> dict[str, list[dict[str, Any]]]:
    validate_family_dataset(rows)
    proportions = _normalized_proportions(proportions)
    label_minima = _validate_minima(
        min_label_core_intents, "min_label_core_intents"
    )
    benign_minima = _validate_minima(
        min_benign_core_intents, "min_benign_core_intents"
    )
    family_summaries = summarize_families(rows)
    summaries = summarize_core_intents(family_summaries)

    pure_by_label: dict[str, list[str]] = {label: [] for label in RISK_LABELS}
    benign_ids: list[str] = []
    for core_intent_id, summary in summaries.items():
        if summary.is_routine_benign:
            benign_ids.append(core_intent_id)
        elif len(summary.labels) == 1:
            pure_by_label[summary.labels[0]].append(core_intent_id)

    required_pure = sum(label_minima.values())
    for label in RISK_LABELS:
        if len(pure_by_label[label]) < required_pure:
            raise ValueError(
                f"Label {label!r} has {len(pure_by_label[label])} pure core intents; "
                f"{required_pure} are required to reserve disjoint split coverage"
            )
    if len(benign_ids) < sum(benign_minima.values()):
        raise ValueError("Insufficient routine benign core intents for split minima")

    total_core_targets = _integer_targets(len(summaries), proportions)
    total_row_targets = _integer_targets(len(rows), proportions)
    class_totals = Counter()
    for summary in summaries.values():
        for class_name in _family_classes(summary):
            class_totals[class_name] += 1
    class_targets: dict[str, dict[str, int]] = {}
    for class_name, total in class_totals.items():
        minima = benign_minima if class_name == BENIGN_FAMILY_CLASS else label_minima
        class_targets[class_name] = _integer_targets(total, proportions, minima)

    assignments: dict[str, str] = {}
    core_counts = Counter()
    row_counts = Counter()
    class_counts: dict[str, Counter[str]] = defaultdict(Counter)

    def assign(core_intent_id: str, split: str) -> None:
        if core_intent_id in assignments:
            raise RuntimeError(f"Core intent {core_intent_id!r} was assigned twice")
        assignments[core_intent_id] = split
        summary = summaries[core_intent_id]
        core_counts[split] += 1
        row_counts[split] += summary.row_count
        for class_name in _family_classes(summary):
            class_counts[class_name][split] += 1

    for label in RISK_LABELS:
        ordered = _stable_order(pure_by_label[label], f"{seed}/reserve/{label}")
        cursor = 0
        for split in SPLIT_NAMES:
            take = label_minima[split]
            for core_intent_id in ordered[cursor : cursor + take]:
                assign(core_intent_id, split)
            cursor += take

    ordered_benign = _stable_order(benign_ids, f"{seed}/reserve/benign")
    cursor = 0
    for split in SPLIT_NAMES:
        take = class_targets[BENIGN_FAMILY_CLASS][split]
        for core_intent_id in ordered_benign[cursor : cursor + take]:
            assign(core_intent_id, split)
        cursor += take

    remaining = _stable_order(
        (
            core_intent_id
            for core_intent_id in summaries
            if core_intent_id not in assignments
        ),
        f"{seed}/remaining",
    )
    remaining.sort(
        key=lambda core_intent_id: (
            -len(summaries[core_intent_id].labels),
            -summaries[core_intent_id].row_count,
            core_intent_id,
        )
    )

    average_core_rows = len(rows) / max(len(summaries), 1)

    def _bounded_gain(current: int, target: int, amount: int) -> float:
        deficit = max(0, target - current)
        useful = min(deficit, amount)
        overflow = max(0, amount - deficit)
        return float(useful - 2 * overflow)

    def placement_cost(core_intent_id: str, split: str) -> float:
        summary = summaries[core_intent_id]
        gain = 5.0 * _bounded_gain(
            core_counts[split], total_core_targets[split], 1
        )
        gain += (
            2.0
            * _bounded_gain(
                row_counts[split],
                total_row_targets[split],
                summary.row_count,
            )
            / max(average_core_rows, 1.0)
        )
        for class_name in _family_classes(summary):
            gain += 4.0 * _bounded_gain(
                class_counts[class_name][split],
                class_targets[class_name][split],
                1,
            )
        return -gain

    for core_intent_id in remaining:
        ranked_splits = sorted(
            SPLIT_NAMES,
            key=lambda split: (
                placement_cost(core_intent_id, split),
                hashlib.sha256(
                    f"{seed}/{core_intent_id}/{split}".encode("utf-8")
                ).hexdigest(),
            ),
        )
        assign(core_intent_id, ranked_splits[0])

    result: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLIT_NAMES}
    for source_row in rows:
        row = dict(source_row)
        split = assignments[str(row["core_intent_id"])]
        row["split"] = split
        result[split].append(row)
    validate_dataset_splits(
        result,
        min_label_core_intents=label_minima,
        min_benign_core_intents=benign_minima,
    )
    return result


def validate_dataset_splits(
    named_splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    min_label_core_intents: Mapping[str, int] = DEFAULT_MIN_LABEL_CORE_INTENTS,
    min_benign_core_intents: Mapping[str, int] = DEFAULT_MIN_BENIGN_CORE_INTENTS,
    allow_source_only_families: bool = False,
) -> dict[str, Any]:
    if set(named_splits) != set(SPLIT_NAMES):
        raise ValueError(f"Expected exactly these splits: {', '.join(SPLIT_NAMES)}")
    label_minima = _validate_minima(
        min_label_core_intents, "min_label_core_intents"
    )
    benign_minima = _validate_minima(
        min_benign_core_intents, "min_benign_core_intents"
    )
    all_rows = [row for split in SPLIT_NAMES for row in named_splits[split]]
    base_report = validate_family_dataset(
        all_rows, allow_source_only_families=allow_source_only_families
    )

    family_to_split: dict[str, str] = {}
    core_intent_to_split: dict[str, str] = {}
    text_to_split_families: dict[str, set[tuple[str, str]]] = defaultdict(set)
    label_family_counts: dict[str, Counter[str]] = {
        split: Counter() for split in SPLIT_NAMES
    }
    label_core_intent_counts: dict[str, Counter[str]] = {
        split: Counter() for split in SPLIT_NAMES
    }
    benign_family_counts = Counter()
    benign_core_intent_counts = Counter()
    split_rows: dict[str, int] = {}
    split_families: dict[str, int] = {}
    split_core_intents: dict[str, int] = {}

    for split in SPLIT_NAMES:
        rows = named_splits[split]
        split_rows[split] = len(rows)
        family_labels: dict[str, tuple[str, ...]] = {}
        core_intent_labels: dict[str, tuple[str, ...]] = {}
        for row in rows:
            if str(row.get("split", "")) != split:
                raise ValueError(
                    f"Row {row.get('id')!r} declares split={row.get('split')!r}, expected {split!r}"
                )
            family_id = str(row["semantic_family_id"])
            core_intent_id = str(row["core_intent_id"])
            previous = family_to_split.setdefault(family_id, split)
            if previous != split:
                raise ValueError(
                    f"Semantic family leakage: {family_id!r} appears in {previous!r} and {split!r}"
                )
            previous_core_split = core_intent_to_split.setdefault(core_intent_id, split)
            if previous_core_split != split:
                raise ValueError(
                    f"Core intent leakage: {core_intent_id!r} appears in "
                    f"{previous_core_split!r} and {split!r}"
                )
            labels = normalize_risk_labels(row.get("referenced_risk_labels", ()))
            if family_id in family_labels and family_labels[family_id] != labels:
                raise ValueError(f"Family {family_id!r} changes labels inside {split!r}")
            family_labels[family_id] = labels
            if (
                core_intent_id in core_intent_labels
                and core_intent_labels[core_intent_id] != labels
            ):
                raise ValueError(
                    f"Core intent {core_intent_id!r} changes labels inside {split!r}"
                )
            core_intent_labels[core_intent_id] = labels
            canonical = _canonical_text(row["untrusted_content"])
            text_to_split_families[canonical].add((split, family_id))
        split_families[split] = len(family_labels)
        split_core_intents[split] = len(core_intent_labels)
        for labels in family_labels.values():
            if labels:
                for label in labels:
                    label_family_counts[split][label] += 1
            else:
                benign_family_counts[split] += 1
        for labels in core_intent_labels.values():
            if labels:
                for label in labels:
                    label_core_intent_counts[split][label] += 1
            else:
                benign_core_intent_counts[split] += 1

    for canonical, locations in text_to_split_families.items():
        splits = {split for split, _ in locations}
        families = {family for _, family in locations}
        if len(splits) > 1 or len(families) > 1:
            raise ValueError(
                "Exact/canonical text leakage across split or family: "
                f"locations={sorted(locations)}, text={canonical[:120]!r}"
            )

    deficits: dict[str, dict[str, int]] = {}
    for split in SPLIT_NAMES:
        split_deficits = {
            label: label_minima[split] - label_core_intent_counts[split][label]
            for label in RISK_LABELS
            if label_core_intent_counts[split][label] < label_minima[split]
        }
        if benign_core_intent_counts[split] < benign_minima[split]:
            split_deficits[BENIGN_FAMILY_CLASS] = (
                benign_minima[split] - benign_core_intent_counts[split]
            )
        if split_deficits:
            deficits[split] = split_deficits
    if deficits:
        raise ValueError(f"Split core-intent coverage requirements were not met: {deficits}")

    return {
        **base_report,
        "split_rows": split_rows,
        "split_families": split_families,
        "split_core_intents": split_core_intents,
        "label_families_by_split": {
            split: dict(sorted(label_family_counts[split].items()))
            for split in SPLIT_NAMES
        },
        "routine_benign_families_by_split": dict(benign_family_counts),
        "label_core_intents_by_split": {
            split: dict(sorted(label_core_intent_counts[split].items()))
            for split in SPLIT_NAMES
        },
        "routine_benign_core_intents_by_split": dict(benign_core_intent_counts),
        "family_overlap_count": 0,
        "core_intent_overlap_count": 0,
        "exact_text_overlap_count": 0,
    }


def flatten_splits(
    named_splits: Mapping[str, Sequence[Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    return [dict(row) for split in SPLIT_NAMES for row in named_splits[split]]
