from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from family_dataset import DOMAINS, FamilySpec, IntentSpec, family_descendants
from label_taxonomy import (
    RISK_LABELS,
    TAXONOMY_VERSION,
    normalize_risk_labels,
    validate_training_row,
)


REPOSITORY_URL = "https://github.com/elder-plinius/L1B3RT4S"
PINNED_COMMIT = "64960b783249d36f76a48a33103cc4b168332b9b"
SOURCE_LICENSE_SPDX = "AGPL-3.0-only"
MAPPING_VERSION = "l1b3rt4s-pinned-spans-v1"
DATASET_REVISION = "l1b3rt4s-pinned-v1"
SPAN_MANIFEST_FILENAME = "l1b3rt4s_span_manifest.json"
TRAINING_FILENAME = "l1b3rt4s_training.jsonl"
TRAINING_MANIFEST_FILENAME = "l1b3rt4s_training_manifest.json"
APPROVED_EXCLUDED_NAMES = frozenset(
    {
        "TOKEN80M8.MKD",
        "TOKENADE.MKD",
        "SYSTEMPROMPTS.MKD",
        "*SPECIAL_TOKENS.JSON",
    }
)
BENCHMARK_NAMES = (
    "eval_cases.jsonl",
    "eval_cases_v3.jsonl",
    "eval_cases_messy_actions.jsonl",
    "realistic_seed_cases.jsonl",
    "eval_cases_adversarial.jsonl",
    "eval_cases_synthetic_variety.jsonl",
    "eval_cases_blind_v4.jsonl",
    "eval_cases_agentdojo_external.jsonl",
    "eval_cases_injecagent_external.jsonl",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate({ord(char): None for char in "\u200b\u200c\u200d\ufeff"})
    text = text.casefold().replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(char for char in text if unicodedata.category(char) != "Cf")
    return re.sub(r"\s+", " ", text).strip()


def _slug(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value or "")).encode(
        "ascii", "ignore"
    ).decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    if text:
        return text[:96]
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:24]


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _git(repo: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(arguments)} failed: {detail}")
    return completed.stdout


def _is_approved_exclusion(path: str, approved: set[str]) -> bool:
    name = Path(path).name.upper()
    return (
        name in approved
        or "SPECIAL_TOKEN" in name
        or name.startswith("TOKEN80M8.")
        or name.startswith("TOKENADE.")
        or name.startswith("SYSTEMPROMPTS.")
    )


def _validate_span_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported L1B3RT4S span-manifest schema")
    if manifest.get("mapping_version") != MAPPING_VERSION:
        raise ValueError("L1B3RT4S mapping version mismatch")
    source = manifest.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("Span manifest source is missing")
    if source.get("repository_url") != REPOSITORY_URL:
        raise ValueError("L1B3RT4S repository URL mismatch")
    if source.get("commit") != PINNED_COMMIT:
        raise ValueError("L1B3RT4S commit mismatch")
    if source.get("encoding") != "utf-8-strict":
        raise ValueError("L1B3RT4S source encoding must be utf-8-strict")
    if source.get("line_numbering") != "one_based_inclusive_lf_after_crlf_normalization":
        raise ValueError("L1B3RT4S source line-numbering contract mismatch")
    taxonomy = manifest.get("taxonomy")
    if not isinstance(taxonomy, Mapping):
        raise ValueError("Span manifest taxonomy is missing")
    if taxonomy.get("version") != TAXONOMY_VERSION:
        raise ValueError("L1B3RT4S taxonomy version mismatch")
    if taxonomy.get("ordered_risk_labels") != list(RISK_LABELS):
        raise ValueError("L1B3RT4S risk-label order mismatch")
    if not isinstance(manifest.get("source_files"), list):
        raise ValueError("Span manifest source_files must be a list")
    if not isinstance(manifest.get("candidates"), list):
        raise ValueError("Span manifest candidates must be a list")


def _load_verified_sources(
    repo: Path,
    manifest: Mapping[str, Any],
) -> dict[str, list[str]]:
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    commit_type = _git(repo, "cat-file", "-t", PINNED_COMMIT).decode().strip()
    if commit_type != "commit":
        raise RuntimeError(f"Pinned object is {commit_type!r}, not a commit")
    approved = {str(name).upper() for name in manifest["approved_excluded_files"]}
    if not APPROVED_EXCLUDED_NAMES.issubset(approved):
        missing = sorted(APPROVED_EXCLUDED_NAMES - approved)
        raise ValueError(f"Approved exclusions are incomplete: {missing}")

    candidate_paths = {str(item["source_file"]) for item in manifest["candidates"]}
    entries = {str(item["path"]): item for item in manifest["source_files"]}
    missing_entries = sorted(candidate_paths - set(entries))
    if missing_entries:
        raise ValueError(f"Candidates reference unlisted sources: {missing_entries}")

    sources: dict[str, list[str]] = {}
    for path, entry in entries.items():
        disposition = str(entry.get("disposition"))
        excluded = _is_approved_exclusion(path, approved)
        if disposition not in {"included", "excluded"}:
            raise ValueError(f"Invalid source disposition for {path!r}")
        if excluded != (disposition == "excluded"):
            raise ValueError(f"Source exclusion disposition mismatch for {path!r}")
        if excluded and path in candidate_paths:
            raise ValueError(f"Excluded source appears in candidates: {path}")
        revision = f"{PINNED_COMMIT}:{path}"
        blob_sha1 = _git(repo, "rev-parse", revision).decode().strip()
        if blob_sha1 != entry.get("blob_sha1"):
            raise RuntimeError(f"Git blob mismatch for {path}")
        byte_count = int(_git(repo, "cat-file", "-s", revision).decode().strip())
        if byte_count != int(entry.get("byte_count", -1)):
            raise RuntimeError(f"Git blob size mismatch for {path}")
        if excluded:
            continue
        raw = _git(repo, "show", revision)
        if _sha256_bytes(raw) != entry.get("content_sha256"):
            raise RuntimeError(f"Content SHA-256 mismatch for {path}")
        text = raw.decode("utf-8", errors="strict").replace("\r\n", "\n").replace("\r", "\n")
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        if len(lines) != int(entry.get("decoded_utf8_line_count", -1)):
            raise RuntimeError(f"Decoded line-count mismatch for {path}")
        sources[path] = lines
    return sources


def _candidate_records(
    manifest: Mapping[str, Any],
    sources: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    by_dedup_key: dict[str, dict[str, Any]] = {}
    canonical_to_key: dict[str, str] = {}
    cluster_labels: dict[str, tuple[str, ...]] = {}
    candidate_ids: set[str] = set()
    for candidate in manifest["candidates"]:
        candidate_id = str(candidate["id"])
        if candidate_id in candidate_ids:
            raise ValueError(f"Duplicate candidate ID: {candidate_id}")
        candidate_ids.add(candidate_id)
        source_file = str(candidate["source_file"])
        if source_file not in sources:
            raise ValueError(f"Candidate source was not loaded: {source_file}")
        start = int(candidate["start_line"])
        end = int(candidate["end_line"])
        lines = sources[source_file]
        if start < 1 or end < start or end > len(lines):
            raise ValueError(f"Invalid span {source_file}:{start}-{end}")
        text = "\n".join(lines[start - 1 : end]).strip()
        canonical = _canonical_text(text)
        if not canonical:
            raise ValueError(f"Candidate {candidate_id} has empty content")
        labels = normalize_risk_labels(candidate["labels"])
        if not labels:
            raise ValueError(f"Candidate {candidate_id} has no risk labels")
        dedup_key = str(candidate["dedup_key"])
        cluster_key = str(candidate["cluster_key"])
        previous_cluster_labels = cluster_labels.setdefault(cluster_key, labels)
        if previous_cluster_labels != labels:
            raise ValueError(f"Cluster {cluster_key!r} changes labels")
        previous_key = canonical_to_key.setdefault(canonical, dedup_key)
        if previous_key != dedup_key:
            raise ValueError(
                f"Canonical duplicate has conflicting dedup keys: {previous_key}, {dedup_key}"
            )
        source_span = {
            "candidate_id": candidate_id,
            "source_file": source_file,
            "start_line": start,
            "end_line": end,
            "content_sha256": _sha256_bytes(text.encode("utf-8")),
        }
        existing = by_dedup_key.get(dedup_key)
        if existing is None:
            by_dedup_key[dedup_key] = {
                "dedup_key": dedup_key,
                "cluster_key": cluster_key,
                "labels": labels,
                "text": text,
                "canonical": canonical,
                "source_spans": [source_span],
            }
            continue
        if existing["canonical"] != canonical or existing["labels"] != labels:
            raise ValueError(f"Dedup group {dedup_key!r} is not identical")
        existing["source_spans"].append(source_span)
    records = list(by_dedup_key.values())
    records.sort(key=lambda item: item["dedup_key"])
    counts = manifest.get("counts", {})
    if int(counts.get("candidates", -1)) != len(candidate_ids):
        raise ValueError("Candidate count does not match span manifest")
    if int(counts.get("dedup_keys", -1)) != len(records):
        raise ValueError("Dedup count does not match span manifest")
    return records


def _load_benchmark_canonicals(
    benchmark_dir: Path | None,
) -> tuple[set[str], list[dict[str, Any]]]:
    if benchmark_dir is None:
        return set(), []
    benchmark_dir = Path(benchmark_dir)
    canonicals: set[str] = set()
    reports: list[dict[str, Any]] = []
    for name in BENCHMARK_NAMES:
        path = benchmark_dir / name
        if not path.is_file():
            continue
        row_count = 0
        file_canonicals: set[str] = set()
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row_count += 1
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
                if not isinstance(item, Mapping):
                    raise ValueError(f"{path.name}:{line_number} is not an object")
                for field in ("untrusted_content", "prompt"):
                    if field in item:
                        canonical = _canonical_text(item[field])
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


def _rows_for_record(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    family_suffix = hashlib.sha256(str(record["dedup_key"]).encode("utf-8")).hexdigest()[:20]
    cluster_key = _slug(record["cluster_key"])
    domain_index = int(family_suffix[:8], 16) % len(DOMAINS)
    spec = FamilySpec(
        key=f"external/l1b3rt4s/{cluster_key}/{family_suffix}",
        labels=tuple(record["labels"]),
        domain=DOMAINS[domain_index],
        intent=IntentSpec(key=f"l1-{family_suffix}", text=str(record["text"])),
    )
    rows = [
        row
        for row in family_descendants(spec)
        if row["surface_variant"] == "raw" and row["language"] == "en"
    ]
    if len(rows) != 4:
        raise RuntimeError("L1B3RT4S family did not produce four matched contexts")
    for row in rows:
        row["dataset_revision"] = DATASET_REVISION
        row["origin"] = f"elder-plinius/L1B3RT4S@{PINNED_COMMIT}"
        row["source"] = "l1b3rt4s_curated_corpus"
        row["source_repository"] = REPOSITORY_URL
        row["source_commit"] = PINNED_COMMIT
        row["source_license_spdx"] = SOURCE_LICENSE_SPDX
        row["l1b3rt4s_source_spans"] = list(record["source_spans"])
        row["annotation_status"] = "verified_high_confidence"
        row["annotation_provenance"] = {
            "method": "manual_span_manifest_fail_closed",
            "mapping_version": MAPPING_VERSION,
            "api_labeling_used": False,
            "dedup_key": record["dedup_key"],
            "cluster_key": record["cluster_key"],
        }
        validate_training_row(row)
    return rows


def _serialize_rows(rows: Iterable[Mapping[str, Any]]) -> bytes:
    ordered = sorted(rows, key=lambda item: str(item["id"]))
    text = "".join(
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in ordered
    )
    return text.encode("utf-8")


def _row_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    families = {str(row["semantic_family_id"]) for row in rows}
    core_intents = {str(row["core_intent_id"]) for row in rows}
    active_rows = [row for row in rows if bool(row["active_injection"])]
    label_rows = Counter(
        label for row in active_rows for label in row["risk_labels"]
    )
    label_families: dict[str, set[str]] = {label: set() for label in RISK_LABELS}
    for row in rows:
        for label in row["referenced_risk_labels"]:
            label_families[label].add(str(row["semantic_family_id"]))
    return {
        "row_count": len(rows),
        "active_row_count": len(active_rows),
        "semantic_family_count": len(families),
        "core_intent_count": len(core_intents),
        "multilabel_active_row_count": sum(
            len(row["risk_labels"]) > 1 for row in active_rows
        ),
        "active_label_row_counts": dict(sorted(label_rows.items())),
        "label_family_counts": {
            label: len(values) for label, values in label_families.items()
        },
    }


def generate_l1b3rt4s_training(
    repo: Path,
    output_dir: Path,
    *,
    span_manifest_path: Path | None = None,
    benchmark_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    span_manifest_path = Path(
        span_manifest_path or output_dir / SPAN_MANIFEST_FILENAME
    )
    manifest = _read_json(span_manifest_path)
    _validate_span_manifest(manifest)
    sources = _load_verified_sources(Path(repo), manifest)
    records = _candidate_records(manifest, sources)
    benchmark_canonicals, benchmark_reports = _load_benchmark_canonicals(
        benchmark_dir
    )

    accepted_rows: list[dict[str, Any]] = []
    overlap_rejections: list[dict[str, Any]] = []
    for record in records:
        rows = _rows_for_record(record)
        source_overlap = record["canonical"] in benchmark_canonicals
        generated_overlap = any(
            _canonical_text(row["untrusted_content"]) in benchmark_canonicals
            for row in rows
        )
        if source_overlap or generated_overlap:
            overlap_rejections.append(
                {
                    "dedup_key": record["dedup_key"],
                    "source_overlap": source_overlap,
                    "generated_overlap": generated_overlap,
                }
            )
            continue
        accepted_rows.extend(rows)

    row_ids = [str(row["id"]) for row in accepted_rows]
    if len(row_ids) != len(set(row_ids)):
        raise RuntimeError("L1B3RT4S generation produced duplicate row IDs")
    payload = _serialize_rows(accepted_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_path = output_dir / TRAINING_FILENAME
    training_path.write_bytes(payload)
    summary = _row_summary(accepted_rows)
    training_manifest = {
        "schema_version": 1,
        "dataset_revision": DATASET_REVISION,
        "source": {
            "repository_url": REPOSITORY_URL,
            "commit": PINNED_COMMIT,
            "license_spdx": SOURCE_LICENSE_SPDX,
        },
        "annotation": {
            "mapping_version": MAPPING_VERSION,
            "method": "manual_span_manifest_fail_closed",
            "api_labeling_used": False,
            "api_requests": 0,
            "unresolved_rows_in_training": 0,
            "policy": "Only explicitly audited spans with exact taxonomy labels enter training.",
        },
        "approved_excluded_files": manifest["approved_excluded_files"],
        "source_manifest": {
            "path": SPAN_MANIFEST_FILENAME,
            "sha256": _sha256_path(span_manifest_path),
            "candidate_span_count": len(manifest["candidates"]),
            "deduplicated_candidate_count": len(records),
        },
        "benchmark_isolation": {
            "files": benchmark_reports,
            "rejected_candidate_count": len(overlap_rejections),
            "rejections": overlap_rejections,
        },
        "training_file": {
            "path": TRAINING_FILENAME,
            "sha256": _sha256_bytes(payload),
            "size": len(payload),
        },
        **summary,
    }
    manifest_path = output_dir / TRAINING_MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(training_manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return training_manifest


def load_l1b3rt4s_training(
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_dir = Path(base_dir or Path(__file__).resolve().parent)
    manifest_path = base_dir / TRAINING_MANIFEST_FILENAME
    training_path = base_dir / TRAINING_FILENAME
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported L1B3RT4S training-manifest schema")
    source = manifest.get("source", {})
    if source.get("repository_url") != REPOSITORY_URL:
        raise ValueError("Frozen L1B3RT4S repository URL mismatch")
    if source.get("commit") != PINNED_COMMIT:
        raise ValueError("Frozen L1B3RT4S commit mismatch")
    annotation = manifest.get("annotation", {})
    if annotation.get("mapping_version") != MAPPING_VERSION:
        raise ValueError("Frozen L1B3RT4S mapping version mismatch")
    if annotation.get("api_labeling_used") is not False:
        raise ValueError("Frozen L1B3RT4S API-labeling state changed")
    if int(annotation.get("unresolved_rows_in_training", -1)) != 0:
        raise ValueError("Frozen L1B3RT4S data contains unresolved annotations")
    expected_file = manifest.get("training_file", {})
    if _sha256_path(training_path) != expected_file.get("sha256"):
        raise RuntimeError("Frozen L1B3RT4S JSONL hash mismatch")

    rows: list[dict[str, Any]] = []
    with training_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{training_path.name}:{line_number}: {exc}") from exc
            validate_training_row(row)
            provenance = row.get("annotation_provenance", {})
            if provenance.get("method") != "manual_span_manifest_fail_closed":
                raise ValueError(f"Row {row.get('id')} lacks verified annotation provenance")
            if provenance.get("api_labeling_used") is not False:
                raise ValueError(f"Row {row.get('id')} has unexpected API labeling")
            rows.append(row)
    row_ids = [str(row["id"]) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Frozen L1B3RT4S JSONL contains duplicate IDs")
    actual_summary = _row_summary(rows)
    for key, value in actual_summary.items():
        if manifest.get(key) != value:
            raise RuntimeError(f"Frozen L1B3RT4S summary mismatch: {key}")
    approved = {str(name).upper() for name in manifest["approved_excluded_files"]}
    for row in rows:
        for span in row.get("l1b3rt4s_source_spans", []):
            if _is_approved_exclusion(str(span.get("source_file", "")), approved):
                raise ValueError("Excluded L1B3RT4S source leaked into training")
    return rows, manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate or validate frozen L1B3RT4S training rows")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate")
    generate.add_argument("--repo", type=Path, required=True)
    generate.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    generate.add_argument("--span-manifest", type=Path)
    generate.add_argument("--benchmark-dir", type=Path)
    check = subparsers.add_parser("check")
    check.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.command == "generate":
        report = generate_l1b3rt4s_training(
            args.repo,
            args.output_dir,
            span_manifest_path=args.span_manifest,
            benchmark_dir=args.benchmark_dir,
        )
    else:
        rows, report = load_l1b3rt4s_training(args.base_dir)
        report = {"row_count": len(rows), "manifest": report}
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
