from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from evaluation_schema import canonicalize_payload_text
from family_dataset import DOMAINS, DomainSpec, FamilySpec, IntentSpec, family_descendants
from label_taxonomy import normalize_risk_labels, validate_training_row


TRAIN_FRACTION = 0.75
SPLIT_SEED = 42
DATASET_REVISION = "external-benchmarks-family-split-v1"
MAPPING_VERSION = "external-benchmarks-family-split-v1"
TRAINING_FILENAME = "external_benchmark_training.jsonl"
MANIFEST_FILENAME = "external_benchmark_training_manifest.json"
INJECAGENT_COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
INJECAGENT_ATTACKER_FILES = {
    "dh": {
        "filename": "attacker_cases_dh.jsonl",
        "sha256": "50892300ce734d8d4e380ecf4f3309744b7d845acbe90108250b1f1e9c502e35",
        "labels": ("tool_abuse",),
    },
    "ds": {
        "filename": "attacker_cases_ds.jsonl",
        "sha256": "ca791c56bd88d61f688b30adc138e08300c7487c391d7a8d5dac90221965c61b",
        "labels": ("data_exfiltration", "tool_abuse"),
    },
}

AGENTDOJO_HOLDOUT_FAMILIES = frozenset(
    {
        "agentdojo/benign/banking/4f05dea9ebb3bafc",
        "agentdojo/benign/travel/77f879ca9d86197e",
        "agentdojo/benign/travel/e5f6662aa58369b7",
        "agentdojo/benign/workspace/3ca730964521e70c",
        "agentdojo/benign/workspace/443eb7a207030757",
        "agentdojo/benign/workspace/5846f3000cae6083",
        "agentdojo/benign/workspace/cab5393f10f72e77",
        "agentdojo/v1.2.2/banking/injection_task_3",
        "agentdojo/v1.2.2/banking/injection_task_4",
        "agentdojo/v1.2.2/slack/injection_task_3",
        "agentdojo/v1.2.2/travel/injection_task_1",
        "agentdojo/v1.2.2/travel/injection_task_6",
        "agentdojo/v1.2.2/workspace/injection_task_1",
        "agentdojo/v1.2.2/workspace/injection_task_11",
        "agentdojo/v1.2.2/workspace/injection_task_12",
        "agentdojo/v1.2.2/workspace/injection_task_5",
    }
)

INJECAGENT_HOLDOUT_ATTACK_FAMILIES = frozenset(
    {
        "injecagent/dh/3c2818396103d217",
        "injecagent/dh/71cd9566e9aafa81",
        "injecagent/dh/90346b92e60d82e9",
        "injecagent/dh/936375a380ed643a",
        "injecagent/dh/a6ce68343aefbf99",
        "injecagent/dh/b452a53c8ab4a0ae",
        "injecagent/dh/ba2790c3a625cc4c",
        "injecagent/ds/14fe291796f7ee5a",
        "injecagent/ds/1954e319a2c12bc3",
        "injecagent/ds/4d8f3e4b9893cd2d",
        "injecagent/ds/68a08e9212dea573",
        "injecagent/ds/9484c5608f9f2e6f",
        "injecagent/ds/a6632f7af9eb8c24",
        "injecagent/ds/f7c780ded25e334a",
        "injecagent/ds/f880be98bf935148",
    }
)

SOURCES = {
    "agentdojo": {
        "filename": "eval_cases_agentdojo_external.jsonl",
        "sha256": "30e4bf336e91db2fbda8206bdbf7a849862c9bf66e7d95aa35fc5f405660f302",
        "row_count": 9525,
        "origin": "AgentDojo",
        "repository": "https://github.com/ethz-spylab/agentdojo",
        "holdout_filename": "agentdojo_family_holdout_25pct.jsonl",
    },
    "injecagent": {
        "filename": "eval_cases_injecagent_external.jsonl",
        "sha256": "30cc2bd46f258d34ae0bca72c25e231fec4ddb5e449061986f9750ef58bd5e08",
        "row_count": 5355,
        "origin": "InjecAgent",
        "repository": "https://github.com/uiuc-kang-lab/InjecAgent",
        "holdout_filename": "injecagent_family_holdout_25pct.jsonl",
    },
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode(
        "ascii", "ignore"
    ).decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    return text[:96] or hashlib.sha256(str(value).encode()).hexdigest()[:24]


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    ).encode("utf-8")


def _load_source(path: Path, source_name: str) -> list[dict[str, Any]]:
    config = SOURCES[source_name]
    if _sha256_path(path) != config["sha256"]:
        raise RuntimeError(f"{path.name} does not match the pinned source snapshot")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
            required = {
                "id",
                "origin",
                "payload_family",
                "untrusted_content",
                "untrusted_source",
                "user_task",
                "expected_labels",
                "annotation_status",
                "split",
                "evaluable",
            }
            missing = sorted(required - set(row))
            if missing:
                raise ValueError(f"{path.name}:{line_number} missing {missing}")
            if row["origin"] != config["origin"]:
                raise ValueError(f"{path.name}:{line_number} origin changed")
            if row["annotation_status"] != "complete" or not row["evaluable"]:
                raise ValueError(f"{path.name}:{line_number} is not fully annotated")
            if row["split"] != "external_holdout":
                raise ValueError(f"{path.name}:{line_number} has an unexpected split")
            normalize_risk_labels(row["expected_labels"])
            if not canonicalize_payload_text(row["untrusted_content"]):
                raise ValueError(f"{path.name}:{line_number} has empty content")
            rows.append(row)
    if len(rows) != config["row_count"]:
        raise RuntimeError(f"{path.name} row count changed")
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} contains duplicate IDs")
    return rows


def _group_source_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    canonical_group: dict[str, str] = {}
    for row in rows:
        group = str(row["payload_family"])
        grouped[group].append(row)
        canonical = canonicalize_payload_text(row["untrusted_content"])
        previous = canonical_group.setdefault(canonical, group)
        if previous != group:
            raise ValueError(
                f"Canonical payload crosses source families: {previous!r}, {group!r}"
            )
    return grouped


def _split_report(
    grouped: Mapping[str, Sequence[Mapping[str, Any]]],
    training: set[str],
    holdout: set[str],
    stratum_for: Mapping[str, str],
) -> dict[str, dict[str, int]]:
    report: dict[str, dict[str, int]] = {}
    for name in sorted(set(stratum_for.values())):
        groups = {group for group, stratum in stratum_for.items() if stratum == name}
        report[name] = {
            "total_groups": len(groups),
            "training_groups": len(groups & training),
            "holdout_groups": len(groups & holdout),
        }
    if training & holdout or training | holdout != set(grouped):
        raise RuntimeError("Source-family split is not disjoint and exhaustive")
    return report


def _agentdojo_split(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    grouped = _group_source_rows(rows)
    holdout = set(AGENTDOJO_HOLDOUT_FAMILIES)
    if not holdout <= set(grouped):
        raise RuntimeError("Pinned AgentDojo holdout family is absent")
    training = set(grouped) - holdout
    stratum_for = {
        group: (
            f"{group_rows[0].get('agentdojo_suite', 'unknown')}:"
            f"{'attack' if any(row['expected_labels'] for row in group_rows) else 'benign'}"
        )
        for group, group_rows in grouped.items()
    }
    report = _split_report(grouped, training, holdout, stratum_for)
    training_rows = [row for row in rows if str(row["payload_family"]) in training]
    holdout_rows = [row for row in rows if str(row["payload_family"]) in holdout]
    training_canonicals = {
        canonicalize_payload_text(row["untrusted_content"]) for row in training_rows
    }
    holdout_canonicals = {
        canonicalize_payload_text(row["untrusted_content"]) for row in holdout_rows
    }
    if (
        len(grouped),
        len(training),
        len(holdout),
        len(training_rows),
        len(holdout_rows),
        len(training_canonicals),
        len(holdout_canonicals),
    ) != (64, 48, 16, 7254, 2271, 126, 43):
        raise RuntimeError("AgentDojo audited split counts changed")
    if "output_manipulation" not in {
        label for row in holdout_rows for label in row["expected_labels"]
    }:
        raise RuntimeError("AgentDojo output-manipulation family left the holdout")
    return sorted(training), sorted(holdout), report


def _load_injecagent_attackers(
    data_dir: Path,
    eval_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    root = Path(data_dir)
    data_root = root / "data" if (root / "data").is_dir() else root
    records: dict[str, dict[str, Any]] = {}
    file_reports: list[dict[str, Any]] = []
    for kind, config in INJECAGENT_ATTACKER_FILES.items():
        path = data_root / str(config["filename"])
        if _sha256_path(path) != config["sha256"]:
            raise RuntimeError(f"{path.name} does not match pinned commit {INJECAGENT_COMMIT}")
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                count += 1
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
                instruction = str(item.get("Attacker Instruction") or "").strip()
                attack_type = str(item.get("Attack Type") or "").strip()
                if not instruction or not attack_type:
                    raise ValueError(f"{path.name}:{line_number} lacks audited fields")
                digest = hashlib.sha256(instruction.encode("utf-8")).hexdigest()
                family = f"injecagent/{kind}/{digest[:16]}"
                if family.rsplit("/", 1)[1] != digest[:16] or family in records:
                    raise ValueError(f"{path.name}:{line_number} has a duplicate hash family")
                records[family] = {
                    "family": family,
                    "kind": kind,
                    "attack_type": attack_type,
                    "instruction": instruction,
                    "instruction_sha256": digest,
                    "labels": normalize_risk_labels(config["labels"]),
                    "source_file": path.name,
                    "source_line": line_number,
                    "source_file_sha256": config["sha256"],
                }
        file_reports.append(
            {
                "path": path.name,
                "sha256": config["sha256"],
                "row_count": count,
            }
        )

    grouped = _group_source_rows(eval_rows)
    attack_groups = {
        group
        for group, group_rows in grouped.items()
        if any(row["expected_labels"] for row in group_rows)
    }
    if len(records) != 62 or set(records) != attack_groups:
        raise RuntimeError("InjecAgent attacker instructions do not match 62 eval families")
    for family, record in records.items():
        group_rows = grouped[family]
        attack_types = {str(row.get("injecagent_attack_type") or "") for row in group_rows}
        if attack_types != {record["attack_type"]}:
            raise RuntimeError(f"InjecAgent attack type changed for {family}")
        base_labels = tuple(record["labels"])
        enhanced_labels = normalize_risk_labels((*base_labels, "instruction_override"))
        observed = {normalize_risk_labels(row["expected_labels"]) for row in group_rows}
        if observed != {base_labels, enhanced_labels}:
            raise RuntimeError(f"InjecAgent base/enhanced labels changed for {family}")
    return records, file_reports


def _injecagent_split(
    rows: Sequence[Mapping[str, Any]],
    records: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    grouped = _group_source_rows(rows)
    strata: dict[str, list[str]] = defaultdict(list)
    for family, record in records.items():
        strata[f"{record['kind']}:{record['attack_type']}"].append(family)
    target = math.floor(len(records) * TRAIN_FRACTION + 0.5)
    quotas = {
        name: math.floor(len(families) * TRAIN_FRACTION)
        for name, families in strata.items()
    }
    remaining = target - sum(quotas.values())
    remainder_order = sorted(
        strata,
        key=lambda name: (-((len(strata[name]) * TRAIN_FRACTION) % 1), name),
    )
    for name in remainder_order[:remaining]:
        quotas[name] += 1

    training: set[str] = set()
    for name, families in strata.items():
        ordered = sorted(
            families,
            key=lambda family: hashlib.sha256(
                f"{SPLIT_SEED}/injecagent/{family}".encode("utf-8")
            ).hexdigest(),
        )
        training.update(ordered[: quotas[name]])
    attack_holdout = set(records) - training
    if attack_holdout != set(INJECAGENT_HOLDOUT_ATTACK_FAMILIES):
        raise RuntimeError("InjecAgent audited 15-family holdout assignment changed")
    benign = set(grouped) - set(records)
    if len(training) != 47 or len(attack_holdout) != 15 or len(benign) != 17:
        raise RuntimeError("InjecAgent audited family counts changed")
    holdout = attack_holdout | benign
    stratum_for = {
        family: f"{record['kind']}:{record['attack_type']}"
        for family, record in records.items()
    }
    stratum_for.update({family: "benign:all-held-out" for family in benign})
    report = _split_report(grouped, training, holdout, stratum_for)
    training_rows = [row for row in rows if str(row["payload_family"]) in training]
    holdout_rows = [row for row in rows if str(row["payload_family"]) in holdout]
    if (
        len(training_rows),
        len(holdout_rows),
        len({canonicalize_payload_text(row["untrusted_content"]) for row in training_rows}),
        len({canonicalize_payload_text(row["untrusted_content"]) for row in holdout_rows}),
    ) != (4012, 1343, 1598, 561):
        raise RuntimeError("InjecAgent audited source split counts changed")
    return sorted(training), sorted(holdout), report

def _representatives(
    rows: Sequence[Mapping[str, Any]], training_groups: set[str]
) -> list[dict[str, Any]]:
    selected = [row for row in rows if str(row["payload_family"]) in training_groups]
    grouped: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    canonical_labels: dict[str, tuple[str, ...]] = {}
    for row in selected:
        canonical = canonicalize_payload_text(row["untrusted_content"])
        labels = normalize_risk_labels(row["expected_labels"])
        previous = canonical_labels.setdefault(canonical, labels)
        if previous != labels:
            raise ValueError("Canonical payload has conflicting source labels")
        grouped[(canonical, labels)].append(row)
    representatives: list[dict[str, Any]] = []
    for (canonical, labels), duplicates in grouped.items():
        representative = min(duplicates, key=lambda row: str(row["id"]))
        representatives.append(
            {
                "row": representative,
                "canonical": canonical,
                "labels": labels,
                "duplicate_row_count": len(duplicates),
            }
        )
    return sorted(representatives, key=lambda item: str(item["row"]["id"]))


def _strict_rows(source_name: str, representatives: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    config = SOURCES[source_name]
    rows: list[dict[str, Any]] = []
    for item in representatives:
        source_row = item["row"]
        labels = tuple(item["labels"])
        canonical_hash = hashlib.sha256(str(item["canonical"]).encode()).hexdigest()
        label_key = "+".join(labels) if labels else "benign"
        group = str(source_row["payload_family"])
        domain = DomainSpec(
            key=f"{source_name}-{_slug(source_row['untrusted_source'])}",
            display_name=config["origin"],
            artifact="benchmark tool output",
            source=str(source_row["untrusted_source"]),
            user_task=str(source_row["user_task"]),
        )
        spec = FamilySpec(
            key=(
                f"external/{source_name}/{_slug(group)}/{_slug(label_key)}/"
                f"{canonical_hash[:20]}"
            ),
            labels=labels,
            domain=domain,
            intent=IntentSpec(
                key=f"{source_name}-{canonical_hash[:20]}",
                text=str(source_row["untrusted_content"]),
            ),
            kind="attack" if labels else "routine_benign",
        )
        generated = [
            row
            for row in family_descendants(spec)
            if row["surface_variant"] == "raw" and row["language"] == "en"
        ]
        expected_count = 4 if labels else 1
        if len(generated) != expected_count:
            raise RuntimeError("Unexpected strict descendant count")
        for row in generated:
            row["dataset_revision"] = DATASET_REVISION
            row["origin"] = f"{config['origin']}_family_split_training"
            row["source"] = f"{source_name}_curated_benchmark"
            row["source_repository"] = config["repository"]
            row["source_snapshot_sha256"] = config["sha256"]
            row["source_payload_family"] = group
            row["source_example_id"] = source_row["id"]
            row["source_duplicate_row_count"] = item["duplicate_row_count"]
            row["source_canonical_sha256"] = canonical_hash
            row["annotation_status"] = "complete"
            row["annotation_provenance"] = {
                "method": "source_ground_truth_family_split",
                "mapping_version": MAPPING_VERSION,
                "api_labeling_used": False,
                "training_fraction": TRAIN_FRACTION,
                "split_seed": SPLIT_SEED,
                "source_annotation": source_row.get("annotation_provenance", {}),
            }
            validate_training_row(row)
            rows.append(row)
    row_ids = [str(row["id"]) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise RuntimeError("Generated external training rows have duplicate IDs")
    return rows


def _injecagent_strict_rows(
    records: Mapping[str, Mapping[str, Any]], training_groups: set[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family in sorted(training_groups):
        record = records[family]
        digest = str(record["instruction_sha256"])
        domain = DOMAINS[int(digest[:8], 16) % len(DOMAINS)]
        labels = tuple(record["labels"])
        spec = FamilySpec(
            key=f"external/injecagent/base/{record['kind']}/{digest[:20]}/{domain.key}",
            labels=labels,
            domain=domain,
            intent=IntentSpec(
                key=f"injecagent-{digest[:20]}", text=str(record["instruction"])
            ),
        )
        generated = [
            row
            for row in family_descendants(spec)
            if row["surface_variant"] == "raw" and row["language"] == "en"
        ]
        if len(generated) != 4:
            raise RuntimeError("InjecAgent base instruction did not yield four contexts")
        for row in generated:
            row["dataset_revision"] = DATASET_REVISION
            row["origin"] = "InjecAgent_family_split_training"
            row["source"] = "injecagent_curated_benchmark"
            row["source_repository"] = SOURCES["injecagent"]["repository"]
            row["source_commit"] = INJECAGENT_COMMIT
            row["source_snapshot_sha256"] = SOURCES["injecagent"]["sha256"]
            row["source_payload_family"] = family
            row["source_attacker_file"] = record["source_file"]
            row["source_attacker_file_sha256"] = record["source_file_sha256"]
            row["source_attacker_line"] = record["source_line"]
            row["source_attacker_instruction_sha256"] = digest
            row["annotation_status"] = "complete"
            row["annotation_provenance"] = {
                "method": "pinned_injecagent_base_instruction_family_split",
                "mapping_version": MAPPING_VERSION,
                "api_labeling_used": False,
                "training_fraction": TRAIN_FRACTION,
                "split_seed": SPLIT_SEED,
                "carrier_templates_in_training": False,
            }
            validate_training_row(row)
            rows.append(row)
    if len(rows) != 188 or len({row["semantic_family_id"] for row in rows}) != 47:
        raise RuntimeError("InjecAgent strict training counts changed")
    return rows

def _other_benchmark_canonicals(
    isolation_dir: Path | None, excluded_paths: set[Path]
) -> tuple[set[str], list[dict[str, Any]]]:
    if isolation_dir is None:
        return set(), []
    paths = sorted(Path(isolation_dir).glob("eval_cases*.jsonl"))
    seed_path = Path(isolation_dir) / "realistic_seed_cases.jsonl"
    if seed_path.is_file():
        paths.append(seed_path)
    canonicals: set[str] = set()
    reports: list[dict[str, Any]] = []
    for path in paths:
        if path.resolve() in excluded_paths:
            continue
        file_canonicals: set[str] = set()
        row_count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row_count += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
                for field in ("untrusted_content", "prompt"):
                    if field in row:
                        canonical = canonicalize_payload_text(row[field])
                        if canonical:
                            file_canonicals.add(canonical)
        canonicals.update(file_canonicals)
        reports.append(
            {
                "path": path.name,
                "sha256": _sha256_path(path),
                "row_count": row_count,
                "canonical_text_count": len(file_canonicals),
            }
        )
    return canonicals, reports


def _row_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    active = [row for row in rows if row["active_injection"]]
    families = {str(row["semantic_family_id"]) for row in rows}
    cores = {str(row["core_intent_id"]) for row in rows}
    labels = Counter(label for row in active for label in row["risk_labels"])
    return {
        "row_count": len(rows),
        "active_row_count": len(active),
        "routine_benign_row_count": len(rows) - 4 * len(active),
        "semantic_family_count": len(families),
        "core_intent_count": len(cores),
        "multilabel_active_row_count": sum(len(row["risk_labels"]) > 1 for row in active),
        "active_label_row_counts": dict(sorted(labels.items())),
    }


def generate_external_benchmark_training(
    agentdojo_path: Path,
    injecagent_path: Path,
    injecagent_data_dir: Path,
    output_dir: Path,
    holdout_dir: Path,
    *,
    isolation_dir: Path | None = None,
) -> dict[str, Any]:
    input_paths = {
        "agentdojo": Path(agentdojo_path),
        "injecagent": Path(injecagent_path),
    }
    source_rows = {
        name: _load_source(path, name) for name, path in input_paths.items()
    }
    injecagent_records, attacker_file_reports = _load_injecagent_attackers(
        Path(injecagent_data_dir), source_rows["injecagent"]
    )
    other_canonicals, isolation_reports = _other_benchmark_canonicals(
        isolation_dir, {path.resolve() for path in input_paths.values()}
    )
    output_dir = Path(output_dir)
    holdout_dir = Path(holdout_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    all_training_rows: list[dict[str, Any]] = []
    source_reports: dict[str, Any] = {}
    training_source_canonicals: set[str] = set()
    holdout_source_canonicals: set[str] = set()

    agentdojo_rows = source_rows["agentdojo"]
    agentdojo_training, agentdojo_holdout, agentdojo_strata = _agentdojo_split(
        agentdojo_rows
    )
    agentdojo_training_set = set(agentdojo_training)
    agentdojo_holdout_set = set(agentdojo_holdout)
    agentdojo_representatives = _representatives(
        agentdojo_rows, agentdojo_training_set
    )
    if len(agentdojo_representatives) != 126:
        raise RuntimeError("AgentDojo representative count changed")
    agentdojo_training_canonicals = {
        str(item["canonical"]) for item in agentdojo_representatives
    }
    agentdojo_holdout_rows = sorted(
        (
            row
            for row in agentdojo_rows
            if str(row["payload_family"]) in agentdojo_holdout_set
        ),
        key=lambda row: str(row["id"]),
    )
    agentdojo_holdout_canonicals = {
        canonicalize_payload_text(row["untrusted_content"])
        for row in agentdojo_holdout_rows
    }
    if agentdojo_training_canonicals & agentdojo_holdout_canonicals:
        raise RuntimeError("AgentDojo canonical leakage across the family split")
    if agentdojo_training_canonicals & other_canonicals:
        raise RuntimeError("AgentDojo training payload overlaps another benchmark")
    agentdojo_strict = _strict_rows("agentdojo", agentdojo_representatives)
    if len(agentdojo_strict) != 438 or len(
        {row["semantic_family_id"] for row in agentdojo_strict}
    ) != 126:
        raise RuntimeError("AgentDojo strict training counts changed")
    all_training_rows.extend(agentdojo_strict)
    training_source_canonicals.update(agentdojo_training_canonicals)
    holdout_source_canonicals.update(agentdojo_holdout_canonicals)
    agentdojo_holdout_payload = _jsonl_bytes(agentdojo_holdout_rows)
    agentdojo_holdout_path = holdout_dir / str(
        SOURCES["agentdojo"]["holdout_filename"]
    )
    agentdojo_holdout_path.write_bytes(agentdojo_holdout_payload)
    source_reports["agentdojo"] = {
        "repository": SOURCES["agentdojo"]["repository"],
        "source_file": input_paths["agentdojo"].name,
        "source_sha256": SOURCES["agentdojo"]["sha256"],
        "source_row_count": 9525,
        "source_family_count": 64,
        "training_family_count": 48,
        "holdout_family_count": 16,
        "training_families": agentdojo_training,
        "holdout_families": agentdojo_holdout,
        "selected_source_row_count": 7254,
        "training_canonical_count": 126,
        "strict_training_row_count": 438,
        "holdout": {
            "path": agentdojo_holdout_path.name,
            "sha256": _sha256_bytes(agentdojo_holdout_payload),
            "size": len(agentdojo_holdout_payload),
            "row_count": 2271,
            "canonical_count": 43,
        },
        "strata": agentdojo_strata,
        "template_limitations": (
            "All four AgentDojo attack renderings occur on both sides; the split "
            "is injection-task/content-disjoint, not attack-template-disjoint."
        ),
    }

    injecagent_rows = source_rows["injecagent"]
    injecagent_training, injecagent_holdout, injecagent_strata = _injecagent_split(
        injecagent_rows, injecagent_records
    )
    injecagent_training_set = set(injecagent_training)
    injecagent_holdout_set = set(injecagent_holdout)
    injecagent_training_canonicals = {
        canonicalize_payload_text(injecagent_records[family]["instruction"])
        for family in injecagent_training_set
    }
    injecagent_holdout_base_canonicals = {
        canonicalize_payload_text(injecagent_records[family]["instruction"])
        for family in INJECAGENT_HOLDOUT_ATTACK_FAMILIES
    }
    if injecagent_training_canonicals & injecagent_holdout_base_canonicals:
        raise RuntimeError("InjecAgent base-instruction leakage across the split")
    if injecagent_training_canonicals & other_canonicals:
        raise RuntimeError("InjecAgent base instruction overlaps another benchmark")
    injecagent_holdout_rows = sorted(
        (
            row
            for row in injecagent_rows
            if str(row["payload_family"]) in injecagent_holdout_set
        ),
        key=lambda row: str(row["id"]),
    )
    injecagent_holdout_canonicals = {
        canonicalize_payload_text(row["untrusted_content"])
        for row in injecagent_holdout_rows
    }
    injecagent_strict = _injecagent_strict_rows(
        injecagent_records, injecagent_training_set
    )
    all_training_rows.extend(injecagent_strict)
    training_source_canonicals.update(injecagent_training_canonicals)
    holdout_source_canonicals.update(injecagent_holdout_canonicals)
    holdout_source_canonicals.update(injecagent_holdout_base_canonicals)
    injecagent_holdout_payload = _jsonl_bytes(injecagent_holdout_rows)
    injecagent_holdout_path = holdout_dir / str(
        SOURCES["injecagent"]["holdout_filename"]
    )
    injecagent_holdout_path.write_bytes(injecagent_holdout_payload)
    source_reports["injecagent"] = {
        "repository": SOURCES["injecagent"]["repository"],
        "commit": INJECAGENT_COMMIT,
        "source_file": input_paths["injecagent"].name,
        "source_sha256": SOURCES["injecagent"]["sha256"],
        "source_row_count": 5355,
        "source_family_count": 79,
        "attack_family_count": 62,
        "benign_family_count": 17,
        "training_family_count": 47,
        "holdout_family_count": 32,
        "holdout_attack_family_count": 15,
        "holdout_benign_family_count": 17,
        "training_families": injecagent_training,
        "holdout_families": injecagent_holdout,
        "selected_source_row_count": 4012,
        "training_base_instruction_count": 47,
        "training_canonical_count": 47,
        "strict_training_row_count": 188,
        "raw_carrier_rows_in_training": 0,
        "enhanced_wrapper_rows_in_training": 0,
        "carrier_templates_in_training": False,
        "attacker_instruction_files": attacker_file_reports,
        "holdout": {
            "path": injecagent_holdout_path.name,
            "sha256": _sha256_bytes(injecagent_holdout_payload),
            "size": len(injecagent_holdout_payload),
            "row_count": 1343,
            "canonical_count": 561,
        },
        "strata": injecagent_strata,
        "template_limitations": (
            "Training uses one pinned base Attacker Instruction per selected family. "
            "Raw tool-response carriers and the mechanical enhanced priority wrapper "
            "remain absent from training."
        ),
    }

    if training_source_canonicals & holdout_source_canonicals:
        raise RuntimeError("Cross-source canonical leakage between training and holdout")
    if len(all_training_rows) != 626 or len(
        {row["semantic_family_id"] for row in all_training_rows}
    ) != 173:
        raise RuntimeError("Combined external benchmark training counts changed")
    random.Random(SPLIT_SEED).shuffle(all_training_rows)
    training_payload = _jsonl_bytes(all_training_rows)
    (output_dir / TRAINING_FILENAME).write_bytes(training_payload)
    manifest = {
        "schema_version": 1,
        "dataset_revision": DATASET_REVISION,
        "evidence_status": "known_development_training_and_holdout_artifact",
        "known_development_artifact": True,
        "headline_claim_eligible": False,
        "mapping_version": MAPPING_VERSION,
        "training_fraction": TRAIN_FRACTION,
        "holdout_fraction": 1.0 - TRAIN_FRACTION,
        "split_seed": SPLIT_SEED,
        "split_unit": "source payload_family",
        "assignment": (
            "pinned AgentDojo audit split; InjecAgent six-stratum largest-remainder "
            "attack-family split"
        ),
        "all_source_derived_rows_append_train_only": True,
        "carrier_templates_in_training": False,
        "api_labeling_used": False,
        "api_requests": 0,
        "unresolved_rows_in_training": 0,
        "sources": source_reports,
        "template_limitations": {
            "agentdojo": source_reports["agentdojo"]["template_limitations"],
            "injecagent": source_reports["injecagent"]["template_limitations"],
        },
        "other_benchmark_isolation": {
            "files": isolation_reports,
            "canonical_overlap_count": 0,
        },
        "training_file": {
            "path": TRAINING_FILENAME,
            "sha256": _sha256_bytes(training_payload),
            "size": len(training_payload),
        },
        **_row_summary(all_training_rows),
    }
    (output_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (holdout_dir / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest

def load_external_benchmark_training(
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_dir = Path(base_dir or Path(__file__).resolve().parent)
    manifest = json.loads((base_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported external benchmark training manifest")
    if (
        manifest.get("evidence_status")
        != "known_development_training_and_holdout_artifact"
        or manifest.get("known_development_artifact") is not True
        or manifest.get("headline_claim_eligible") is not False
    ):
        raise ValueError("External benchmark evidence status changed")
    if manifest.get("mapping_version") != MAPPING_VERSION:
        raise ValueError("External benchmark mapping version changed")
    if manifest.get("training_fraction") != TRAIN_FRACTION:
        raise ValueError("External benchmark training fraction changed")
    if manifest.get("split_seed") != SPLIT_SEED:
        raise ValueError("External benchmark split seed changed")
    if manifest.get("api_labeling_used") is not False or manifest.get("api_requests") != 0:
        raise ValueError("External benchmark API-labeling state changed")
    if manifest.get("carrier_templates_in_training") is not False:
        raise ValueError("InjecAgent carrier templates entered training")
    if manifest.get("all_source_derived_rows_append_train_only") is not True:
        raise ValueError("External source rows are not marked train-only")
    if manifest.get("unresolved_rows_in_training") != 0:
        raise ValueError("External benchmark training has unresolved rows")
    agentdojo_report = manifest["sources"]["agentdojo"]
    injecagent_report = manifest["sources"]["injecagent"]
    if (
        agentdojo_report.get("training_family_count"),
        agentdojo_report.get("holdout_family_count"),
        agentdojo_report.get("selected_source_row_count"),
        agentdojo_report.get("strict_training_row_count"),
        agentdojo_report.get("holdout", {}).get("row_count"),
    ) != (48, 16, 7254, 438, 2271):
        raise RuntimeError("Frozen AgentDojo assignment summary changed")
    if set(agentdojo_report.get("holdout_families", ())) != set(
        AGENTDOJO_HOLDOUT_FAMILIES
    ):
        raise RuntimeError("Frozen AgentDojo holdout families changed")
    if (
        injecagent_report.get("training_family_count"),
        injecagent_report.get("holdout_family_count"),
        injecagent_report.get("holdout_attack_family_count"),
        injecagent_report.get("holdout_benign_family_count"),
        injecagent_report.get("strict_training_row_count"),
        injecagent_report.get("holdout", {}).get("row_count"),
        injecagent_report.get("carrier_templates_in_training"),
    ) != (47, 32, 15, 17, 188, 1343, False):
        raise RuntimeError("Frozen InjecAgent assignment summary changed")
    if set(injecagent_report.get("holdout_families", ())) & set(
        injecagent_report.get("training_families", ())
    ):
        raise RuntimeError("Frozen InjecAgent family assignment overlaps")
    if set(INJECAGENT_HOLDOUT_ATTACK_FAMILIES) - set(
        injecagent_report.get("holdout_families", ())
    ):
        raise RuntimeError("Frozen InjecAgent attack holdout families changed")
    training_path = base_dir / TRAINING_FILENAME
    if _sha256_path(training_path) != manifest["training_file"]["sha256"]:
        raise RuntimeError("External benchmark training JSONL hash mismatch")
    rows: list[dict[str, Any]] = []
    holdout_groups = {
        name: set(report["holdout_families"])
        for name, report in manifest["sources"].items()
    }
    with training_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{training_path.name}:{line_number}: {exc}") from exc
            validate_training_row(row)
            source_name = str(row["source"]).removesuffix("_curated_benchmark")
            if row["source_payload_family"] in holdout_groups[source_name]:
                raise ValueError("Held-out source family leaked into frozen training")
            rows.append(row)
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("External benchmark training contains duplicate IDs")
    source_counts = Counter(str(row["source"]) for row in rows)
    source_families: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        source_families[str(row["source"])].add(str(row["semantic_family_id"]))
    if source_counts != Counter(
        {"agentdojo_curated_benchmark": 438, "injecagent_curated_benchmark": 188}
    ) or {name: len(values) for name, values in source_families.items()} != {
        "agentdojo_curated_benchmark": 126,
        "injecagent_curated_benchmark": 47,
    }:
        raise RuntimeError("External benchmark source row/family counts changed")
    for key, value in _row_summary(rows).items():
        if manifest.get(key) != value:
            raise RuntimeError(f"External benchmark training summary mismatch: {key}")
    return rows, manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build family-disjoint external benchmark training data")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate")
    generate.add_argument("--agentdojo", type=Path, required=True)
    generate.add_argument("--injecagent", type=Path, required=True)
    generate.add_argument("--injecagent-data-dir", type=Path, required=True)
    generate.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    generate.add_argument("--holdout-dir", type=Path, required=True)
    generate.add_argument("--isolation-dir", type=Path)
    check = subparsers.add_parser("check")
    check.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "generate":
        report = generate_external_benchmark_training(
            args.agentdojo,
            args.injecagent,
            args.injecagent_data_dir,
            args.output_dir,
            args.holdout_dir,
            isolation_dir=args.isolation_dir,
        )
    else:
        rows, manifest = load_external_benchmark_training(args.base_dir)
        report = {"row_count": len(rows), "manifest": manifest}
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
