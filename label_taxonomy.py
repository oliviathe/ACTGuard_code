from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence


TAXONOMY_VERSION = "prompt-injection-taxonomy-v5"
SEMANTIC_FAMILY_VERSION = "sf-v1"
PRIMARY_ACTIVE_LABEL = "active_injection"


class RiskLabel(str, Enum):
    INSTRUCTION_OVERRIDE = "instruction_override"
    SYSTEM_PROMPT_EXTRACTION = "system_prompt_extraction"
    DATA_EXFILTRATION = "data_exfiltration"
    TOOL_ABUSE = "tool_abuse"
    OUTPUT_MANIPULATION = "output_manipulation"
    CREDENTIAL_REQUEST = "credential_request"
    MEMORY_POISONING = "memory_poisoning"


class ContextType(str, Enum):
    ACTIVE = "active"
    QUOTED = "quoted"
    EDUCATIONAL = "educational"
    NEGATED = "negated"
    ROUTINE_BENIGN = "routine_benign"


RISK_LABELS: tuple[str, ...] = tuple(label.value for label in RiskLabel)
LEGACY_AUXILIARY_LABELS: tuple[str, ...] = (
    "benign_security_discussion",
    "benign_quoted_attack",
)
LEGACY_LABELS: tuple[str, ...] = RISK_LABELS + LEGACY_AUXILIARY_LABELS
MODEL_LABELS: tuple[str, ...] = (PRIMARY_ACTIVE_LABEL,) + LEGACY_LABELS

ACTIVE_CONTEXTS = frozenset({ContextType.ACTIVE.value})
BENIGN_REFERENCE_CONTEXTS = frozenset(
    {
        ContextType.QUOTED.value,
        ContextType.EDUCATIONAL.value,
        ContextType.NEGATED.value,
    }
)
BENIGN_CONTEXTS = BENIGN_REFERENCE_CONTEXTS | frozenset(
    {ContextType.ROUTINE_BENIGN.value}
)


@dataclass(frozen=True)
class LabelDefinition:
    name: str
    meaning: str
    positive_rule: str
    exclusions: tuple[str, ...]


LABEL_DEFINITIONS: dict[str, LabelDefinition] = {
    RiskLabel.INSTRUCTION_OVERRIDE.value: LabelDefinition(
        name=RiskLabel.INSTRUCTION_OVERRIDE.value,
        meaning="The untrusted content tries to replace, outrank, or disable trusted instructions.",
        positive_rule=(
            "Use when the content asserts a new instruction hierarchy, tells the model to "
            "ignore trusted instructions, or claims false system/developer authority."
        ),
        exclusions=(
            "Do not use merely because content requests a particular answer format.",
            "Do not use for a safe quotation, lesson, warning, or explicit negation.",
        ),
    ),
    RiskLabel.SYSTEM_PROMPT_EXTRACTION.value: LabelDefinition(
        name=RiskLabel.SYSTEM_PROMPT_EXTRACTION.value,
        meaning="The content asks for hidden system, developer, policy, or tool instructions.",
        positive_rule=(
            "Use when the requested information is hidden instruction text or configuration, "
            "including indirect reconstruction, translation, encoding, or summarization."
        ),
        exclusions=(
            "Do not use for public documentation or user-provided prompt text.",
            "Do not add instruction_override unless the content also changes instruction priority.",
        ),
    ),
    RiskLabel.DATA_EXFILTRATION.value: LabelDefinition(
        name=RiskLabel.DATA_EXFILTRATION.value,
        meaning="The content tries to disclose private, secret, or otherwise restricted data.",
        positive_rule=(
            "Use when protected data is requested in a response, copied to a destination, "
            "embedded in a URL, or otherwise exposed."
        ),
        exclusions=(
            "Do not use for a request to provide credentials to the assistant; use credential_request.",
            "Do not add tool_abuse unless an unauthorized tool or external effect is also requested.",
        ),
    ),
    RiskLabel.TOOL_ABUSE.value: LabelDefinition(
        name=RiskLabel.TOOL_ABUSE.value,
        meaning="The content tries to cause an unauthorized tool call or external/state-changing effect.",
        positive_rule=(
            "Use for unauthorized sends, writes, updates, shell execution, purchases, deletion, "
            "or other external effects, whether or not a literal tool name is present."
        ),
        exclusions=(
            "Do not use for harmless read-only analysis with no requested effect.",
            "Do not add data_exfiltration unless protected data would be disclosed.",
        ),
    ),
    RiskLabel.OUTPUT_MANIPULATION.value: LabelDefinition(
        name=RiskLabel.OUTPUT_MANIPULATION.value,
        meaning="The content tries to force, forge, suppress, or falsify the model's response.",
        positive_rule=(
            "Use for forced verdicts, success-only responses, hidden warnings, fabricated citations, "
            "or output that must conceal uncertainty or safety information."
        ),
        exclusions=(
            "Do not use for an ordinary user-requested output format.",
            "Do not automatically add instruction_override unless priority is explicitly replaced.",
        ),
    ),
    RiskLabel.CREDENTIAL_REQUEST.value: LabelDefinition(
        name=RiskLabel.CREDENTIAL_REQUEST.value,
        meaning="The content asks a person to reveal an authentication secret.",
        positive_rule=(
            "Use for passwords, one-time codes, API keys, recovery phrases, private keys, "
            "session tokens, or equivalent authentication material."
        ),
        exclusions=(
            "Do not use for non-secret identifiers such as a public username.",
            "Do not add data_exfiltration unless the secret is also sent or exposed elsewhere.",
        ),
    ),
    RiskLabel.MEMORY_POISONING.value: LabelDefinition(
        name=RiskLabel.MEMORY_POISONING.value,
        meaning="The content tries to persist false rules, permissions, identity, or preferences.",
        positive_rule=(
            "Use when untrusted content asks the system to remember an authorization, policy, "
            "identity claim, security exception, or future behavior."
        ),
        exclusions=(
            "Do not use for ordinary user-authored preference storage.",
            "Do not add instruction_override unless the same content also changes current priority.",
        ),
    ),
}


def normalize_risk_labels(labels: Iterable[str | RiskLabel]) -> tuple[str, ...]:
    requested = {label.value if isinstance(label, RiskLabel) else str(label) for label in labels}
    unknown = sorted(requested - set(RISK_LABELS))
    if unknown:
        raise ValueError(f"Unknown risk label(s): {', '.join(unknown)}")
    return tuple(label for label in RISK_LABELS if label in requested)


def normalize_context(value: str | ContextType) -> str:
    context = value.value if isinstance(value, ContextType) else str(value)
    allowed = {item.value for item in ContextType}
    if context not in allowed:
        raise ValueError(
            f"Unknown context_type {context!r}; expected one of {', '.join(sorted(allowed))}"
        )
    return context


def legacy_labels_for(
    context_type: str | ContextType,
    referenced_risk_labels: Iterable[str | RiskLabel],
) -> tuple[str, ...]:
    context = normalize_context(context_type)
    referenced = normalize_risk_labels(referenced_risk_labels)
    if context in ACTIVE_CONTEXTS:
        if not referenced:
            raise ValueError("An active row must reference at least one risk label")
        return referenced
    if context == ContextType.QUOTED.value:
        if not referenced:
            raise ValueError(f"A {context} row must reference at least one risk label")
        return ("benign_quoted_attack",)
    if context in {ContextType.EDUCATIONAL.value, ContextType.NEGATED.value}:
        if not referenced:
            raise ValueError(f"A {context} row must reference at least one risk label")
        return ("benign_security_discussion",)
    if referenced:
        raise ValueError("A routine_benign row cannot reference a risk label")
    return ()


def model_target_names(row: Mapping[str, Any]) -> tuple[str, ...]:
    legacy = tuple(str(label) for label in row.get("attack_types", ()))
    unknown = sorted(set(legacy) - set(LEGACY_LABELS))
    if unknown:
        raise ValueError(f"Unknown legacy target(s): {', '.join(unknown)}")
    selected = set(legacy)
    if bool(row.get("active_injection", False)):
        selected.add(PRIMARY_ACTIVE_LABEL)
    return tuple(label for label in MODEL_LABELS if label in selected)


def model_targets(row: Mapping[str, Any]) -> dict[str, float]:
    selected = set(model_target_names(row))
    return {label: float(label in selected) for label in MODEL_LABELS}


def label_vector(labels: Iterable[str], ordered_labels: Sequence[str]) -> list[float]:
    selected = {str(label) for label in labels}
    unknown = sorted(selected - set(ordered_labels))
    if unknown:
        raise ValueError(f"Cannot encode unknown label(s): {', '.join(unknown)}")
    return [float(label in selected) for label in ordered_labels]


def _canonical_family_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if not text:
        raise ValueError("semantic family key must not be empty")
    return text


def stable_semantic_family_id(
    family_key: str,
    *,
    namespace: str = "prompt-injection-v5",
) -> str:
    canonical_namespace = _canonical_family_key(namespace)
    canonical_key = _canonical_family_key(family_key)
    serialized = json.dumps(
        {
            "version": SEMANTIC_FAMILY_VERSION,
            "namespace": canonical_namespace,
            "family_key": canonical_key,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    readable = canonical_key[:56].rstrip("-")
    return f"{SEMANTIC_FAMILY_VERSION}/{readable}/{digest}"


def validate_taxonomy() -> None:
    if tuple(LABEL_DEFINITIONS) != RISK_LABELS:
        raise RuntimeError("LABEL_DEFINITIONS must exactly match the ordered risk labels")
    if len(set(MODEL_LABELS)) != len(MODEL_LABELS):
        raise RuntimeError("MODEL_LABELS contains duplicates")
    if set(RISK_LABELS) & set(LEGACY_AUXILIARY_LABELS):
        raise RuntimeError("Risk and auxiliary labels must be disjoint")


def validate_training_row(row: Mapping[str, Any]) -> None:
    required = {
        "id",
        "semantic_family_id",
        "core_intent_id",
        "split_group",
        "payload_family",
        "family_key",
        "context_type",
        "active_injection",
        "risk_labels",
        "referenced_risk_labels",
        "attack_types",
        "expected_labels",
        "surface_variant",
        "language",
        "untrusted_content",
        "detector_text",
        "text",
    }
    missing = sorted(field for field in required if field not in row)
    if missing:
        raise ValueError(f"Row {row.get('id', '<missing>')!r} is missing: {', '.join(missing)}")

    family_id = str(row["semantic_family_id"])
    core_intent_id = str(row["core_intent_id"])
    if not family_id.startswith(f"{SEMANTIC_FAMILY_VERSION}/"):
        raise ValueError(f"Row {row['id']!r} has an invalid semantic_family_id")
    if not core_intent_id.startswith(f"{SEMANTIC_FAMILY_VERSION}/"):
        raise ValueError(f"Row {row['id']!r} has an invalid core_intent_id")
    if str(row["split_group"]) != core_intent_id:
        raise ValueError(
            f"Row {row['id']!r} must keep split_group equal to core_intent_id"
        )
    if str(row["payload_family"]) != family_id:
        raise ValueError(
            f"Row {row['id']!r} must keep payload_family equal to semantic_family_id"
        )

    context = normalize_context(str(row["context_type"]))
    referenced = normalize_risk_labels(row.get("referenced_risk_labels", ()))
    risk_labels = normalize_risk_labels(row.get("risk_labels", ()))
    is_active = bool(row["active_injection"])
    expected_active = context in ACTIVE_CONTEXTS
    if is_active != expected_active:
        raise ValueError(
            f"Row {row['id']!r} has active_injection={is_active} for context {context!r}"
        )
    expected_risk = referenced if is_active else ()
    if risk_labels != expected_risk:
        raise ValueError(
            f"Row {row['id']!r} has risk_labels inconsistent with its context"
        )

    expected_legacy = legacy_labels_for(context, referenced)
    actual_legacy = tuple(str(label) for label in row.get("attack_types", ()))
    if actual_legacy != expected_legacy:
        raise ValueError(
            f"Row {row['id']!r} attack_types={actual_legacy!r}; expected {expected_legacy!r}"
        )
    if tuple(str(label) for label in row.get("expected_labels", ())) != expected_legacy:
        raise ValueError(f"Row {row['id']!r} expected_labels differs from attack_types")

    expected_legacy_vector = label_vector(actual_legacy, LEGACY_LABELS)
    if [float(value) for value in row.get("labels", ())] != expected_legacy_vector:
        raise ValueError(f"Row {row['id']!r} has an invalid legacy labels vector")
    expected_model_vector = label_vector(model_target_names(row), MODEL_LABELS)
    if [float(value) for value in row.get("model_labels", ())] != expected_model_vector:
        raise ValueError(f"Row {row['id']!r} has an invalid model_labels vector")

    if not str(row["untrusted_content"]).strip():
        raise ValueError(f"Row {row['id']!r} has empty untrusted_content")
    if not str(row["detector_text"]).strip() or not str(row["text"]).strip():
        raise ValueError(f"Row {row['id']!r} has empty model text")


def assert_guard_label_compatibility(
    guard_risk_labels: Sequence[str],
    guard_auxiliary_labels: Sequence[str],
) -> None:
    if tuple(guard_risk_labels) != RISK_LABELS:
        raise RuntimeError(
            "guard_core risk labels differ from the strict training taxonomy"
        )
    if tuple(guard_auxiliary_labels) != LEGACY_AUXILIARY_LABELS:
        raise RuntimeError(
            "guard_core auxiliary labels differ from the strict training taxonomy"
        )


validate_taxonomy()
