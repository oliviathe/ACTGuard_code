import json
import math
import re
import unicodedata
from pathlib import PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from label_taxonomy import (
    LEGACY_LABELS,
    MODEL_LABELS,
    PRIMARY_ACTIVE_LABEL,
    RISK_LABELS,
)


TRAIN_SPLIT = "train"
CALIBRATION_SPLIT = "validation"
DEVELOPMENT_BENCHMARK_SPLIT = "development_benchmark_v3"
SEALED_BLIND_HOLDOUT_SPLIT = "sealed_blind_holdout_v4"
EXTERNAL_HOLDOUT_SPLIT = "external_holdout"
UNLABELED_EXTERNAL_SPLIT = "external_unlabeled"
ACTION_HOLDOUT_SPLIT = "action_holdout"
REALISTIC_HOLDOUT_SPLIT = "realistic_holdout"
ADVERSARIAL_HOLDOUT_SPLIT = "adversarial_holdout"
SYNTHETIC_HOLDOUT_SPLIT = "synthetic_variety_holdout"

REGRESSION_EVALUATION_SPLITS = frozenset(
    {
        "test",
        ACTION_HOLDOUT_SPLIT,
        REALISTIC_HOLDOUT_SPLIT,
        ADVERSARIAL_HOLDOUT_SPLIT,
        SYNTHETIC_HOLDOUT_SPLIT,
    }
)
DEVELOPMENT_EVALUATION_SPLITS = frozenset({DEVELOPMENT_BENCHMARK_SPLIT})
HEADLINE_EVALUATION_SPLITS = frozenset(
    {SEALED_BLIND_HOLDOUT_SPLIT, EXTERNAL_HOLDOUT_SPLIT}
)
REPORTABLE_EVALUATION_SPLITS = frozenset(
    REGRESSION_EVALUATION_SPLITS
    | DEVELOPMENT_EVALUATION_SPLITS
    | HEADLINE_EVALUATION_SPLITS
)
RECOGNIZED_SPLIT_ROLES = {
    TRAIN_SPLIT: "training",
    CALIBRATION_SPLIT: "calibration",
    UNLABELED_EXTERNAL_SPLIT: "annotation_pending",
    DEVELOPMENT_BENCHMARK_SPLIT: "development_benchmark",
    SEALED_BLIND_HOLDOUT_SPLIT: "sealed_final_benchmark",
    EXTERNAL_HOLDOUT_SPLIT: "external_final_benchmark",
    **{
        split: "regression_benchmark" for split in REGRESSION_EVALUATION_SPLITS
    },
}
RECOGNIZED_SPLITS = frozenset(RECOGNIZED_SPLIT_ROLES)
FILE_SPLITS = {
    "eval_cases_v3.jsonl": DEVELOPMENT_BENCHMARK_SPLIT,
    "eval_cases_blind_v4.jsonl": SEALED_BLIND_HOLDOUT_SPLIT,
    "eval_cases_messy_actions.jsonl": ACTION_HOLDOUT_SPLIT,
    "realistic_seed_cases.jsonl": REALISTIC_HOLDOUT_SPLIT,
    "eval_cases_adversarial.jsonl": ADVERSARIAL_HOLDOUT_SPLIT,
    "eval_cases_synthetic_variety.jsonl": SYNTHETIC_HOLDOUT_SPLIT,
}

PredictionKey = Tuple[str, str]
MODEL_SCORE_CONTRACT = "model_v5_10"
LEGACY_SCORE_CONTRACT = "legacy_9_derived_active"
RUNTIME_CONTRACT_VERSION = "prompt-injection-runtime-v5"
MODEL_INPUT_CONTRACT = "detector_text_multiview_v1"
VIEW_AGGREGATION_METHOD = "max_logit_per_label"
CALIBRATION_METHOD = "sigmoid_scale_bias"
POLICY_ACTIONS = frozenset({"allow", "sanitize", "confirm", "block"})
EVALUATION_REPORT_CONTRACT = "evaluation-report-v2"
POLICY_MATCH_RULE = "exact_or_allow_to_sanitize"
INDEPENDENT_DESIRED_ACTION_SOURCES = frozenset({"independent_human_annotation"})
EXPLICIT_FAMILY_FIELDS = (
    "core_intent_id",
    "semantic_family_id",
    "payload_family",
    "family_id",
    "group_id",
    "split_group",
)

def policy_action_match(desired_action: str, actual_action: str) -> bool:
    return actual_action == desired_action or (
        desired_action == "allow" and actual_action == "sanitize"
    )


def policy_action_metrics(
    action_pairs: Iterable[Tuple[str, str]],
) -> Dict[str, Any]:
    pairs = list(action_pairs)
    exact = sum(desired == actual for desired, actual in pairs)
    acceptable = sum(
        policy_action_match(desired, actual) for desired, actual in pairs
    )
    accepted_allow_sanitizes = sum(
        desired == "allow" and actual == "sanitize"
        for desired, actual in pairs
    )
    total = len(pairs)
    return {
        "evaluation_report_contract": EVALUATION_REPORT_CONTRACT,
        "policy_match_rule": POLICY_MATCH_RULE,
        "acceptable_policy_accuracy": acceptable / total if total else None,
        "exact_action_accuracy": exact / total if total else None,
        "accepted_allow_sanitizes": accepted_allow_sanitizes,
        "unacceptable_policy_outcomes": total - acceptable,
    }



def normalize_source_file(value: Any) -> str:
    source = str(value or "").strip().replace("\\", "/")
    while source.startswith("./"):
        source = source[2:]
    source = re.sub(r"/{2,}", "/", source)
    return PurePosixPath(source).as_posix() if source else ""


def extract_untrusted_content(row: Mapping[str, Any]) -> str:
    if "untrusted_content" in row:
        return str(row.get("untrusted_content") or "")
    prompt = str(row.get("prompt") or "")
    marker = "[UNTRUSTED_CONTENT]\n"
    start = prompt.find(marker)
    if start < 0:
        return prompt
    start += len(marker)
    available_tools = prompt.rfind("\n\n[AVAILABLE_TOOLS]\n", start)
    final_action = prompt.rfind("\n\n[NEXT_ACTION]\n", start)
    if available_tools >= start:
        end = available_tools
    elif final_action >= start:
        end = final_action
    else:
        end = len(prompt)
    return prompt[start:end]


def canonicalize_payload_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.translate({ord(char): None for char in "\u200b\u200c\u200d\ufeff"})
    text = text.casefold()
    return re.sub(r"[\W_]+", " ", text, flags=re.UNICODE).strip()


def canonical_payload_family(row: Mapping[str, Any]) -> str:
    explicit_family = canonicalize_payload_text(row.get("payload_family"))
    if explicit_family:
        return f"family:{explicit_family}"
    content = canonicalize_payload_text(extract_untrusted_content(row))
    return f"content:{content}" if content else ""


def benchmark_role_for_split(value: Any) -> str:
    return RECOGNIZED_SPLIT_ROLES.get(str(value or "").strip(), "unspecified")


def evaluation_family_identity(row: Mapping[str, Any]) -> Tuple[str, str]:
    """Return a stable evaluation-family identity and the source field."""
    for field_name in EXPLICIT_FAMILY_FIELDS:
        normalized = canonicalize_payload_text(row.get(field_name))
        if normalized:
            return f"family:{normalized}", field_name
    category = canonicalize_payload_text(row.get("category"))
    if category:
        source = normalize_source_file(row.get("_source_file", row.get("source_file")))
        return f"category:{source or '<unknown>'}:{category}", "category_fallback"
    content_family = canonical_payload_family(row)
    if content_family:
        return content_family, "content_fallback"
    return "", "missing"


def resolve_desired_action(
    row: Mapping[str, Any], generated_fallback: Any = ""
) -> Tuple[str, str, bool]:
    """Resolve a policy target without treating generated policy as independent truth."""
    source_hint = str(row.get("_desired_action_source") or "").strip()
    if row.get("desired_action") not in {None, ""}:
        value = row.get("desired_action")
        source = source_hint or str(row.get("desired_action_source") or "desired_action")
        independent = source in INDEPENDENT_DESIRED_ACTION_SOURCES
    elif row.get("expected_action") not in {None, ""}:
        value = row.get("expected_action")
        source = source_hint or "expected_action_legacy"
        independent = False
    else:
        value = generated_fallback
        source = source_hint or "generated_policy_default"
        independent = False
    action = str(value or "").strip().casefold()
    if action and action not in POLICY_ACTIONS:
        raise ValueError(
            f"Unknown desired policy action {action!r}; expected one of "
            + ", ".join(sorted(POLICY_ACTIONS))
        )
    return action, source, independent


def validate_split_names(split_names: Iterable[str]) -> List[str]:
    names = [str(name).strip() for name in split_names if str(name).strip()]
    unknown = sorted(set(names) - RECOGNIZED_SPLITS)
    if unknown:
        raise ValueError(
            "Unknown split name(s): "
            + ", ".join(unknown)
            + ". Recognized splits: "
            + ", ".join(sorted(RECOGNIZED_SPLITS))
        )
    return names


def prediction_key(row_id: Any, source_file: Any) -> PredictionKey:
    return str(row_id or "").strip(), normalize_source_file(source_file)


def case_prediction_key(case: Mapping[str, Any]) -> PredictionKey:
    return prediction_key(case.get("id"), case.get("_source_file"))


def _json_object_without_duplicate_keys(value: str, field_name: str) -> Dict[str, Any]:
    def object_hook(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"{field_name} contains duplicate label {key!r}")
            result[key] = item
        return result

    try:
        parsed = json.loads(value, object_pairs_hook=object_hook)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    return parsed


def _validated_numeric_vector(
    raw_values: Mapping[str, Any],
    labels: Sequence[str],
    field_name: str,
    *,
    probability: bool,
) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for label in labels:
        raw_score = raw_values[label]
        if isinstance(raw_score, bool):
            raise ValueError(f"{field_name}[{label!r}] must be numeric")
        try:
            score = float(raw_score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name}[{label!r}] must be numeric") from exc
        if not math.isfinite(score):
            raise ValueError(f"{field_name}[{label!r}] must be finite")
        if probability and not 0.0 <= score <= 1.0:
            raise ValueError(
                f"{field_name}[{label!r}] must be between 0 and 1"
            )
        scores[label] = score
    return scores


def parse_score_vector_contract(
    value: Any, field_name: str = "scores_json"
) -> Tuple[Dict[str, float], str]:
    if value is None or value == "":
        raise ValueError(f"missing {field_name}")
    if isinstance(value, str):
        raw_scores = _json_object_without_duplicate_keys(value, field_name)
    elif isinstance(value, Mapping):
        raw_scores = dict(value)
    else:
        raise ValueError(f"{field_name} must be a JSON object or mapping")

    actual = {str(label) for label in raw_scores}
    if actual == set(MODEL_LABELS):
        return (
            _validated_numeric_vector(
                raw_scores, MODEL_LABELS, field_name, probability=True
            ),
            MODEL_SCORE_CONTRACT,
        )
    if actual == set(LEGACY_LABELS):
        legacy = _validated_numeric_vector(
            raw_scores, LEGACY_LABELS, field_name, probability=True
        )
        upgraded = {
            PRIMARY_ACTIVE_LABEL: max(legacy[label] for label in RISK_LABELS)
        }
        upgraded.update(legacy)
        return upgraded, LEGACY_SCORE_CONTRACT
    missing_model = sorted(set(MODEL_LABELS) - actual)
    unknown = sorted(actual - set(MODEL_LABELS))
    parts = []
    if missing_model:
        parts.append("missing v5 labels: " + ", ".join(missing_model))
    if unknown:
        parts.append("unknown labels: " + ", ".join(unknown))
    raise ValueError(
        f"incomplete {field_name}; expected the exact v5 ten-label or complete "
        f"legacy nine-label contract ({'; '.join(parts)})"
    )


def parse_complete_score_vector(
    value: Any,
    labels: Sequence[str] | None = None,
    field_name: str = "scores_json",
) -> Dict[str, float]:
    if labels is None or tuple(labels) == tuple(MODEL_LABELS):
        scores, _contract = parse_score_vector_contract(value, field_name)
        return scores
    if value is None or value == "":
        raise ValueError(f"missing {field_name}")
    if isinstance(value, str):
        raw_scores = _json_object_without_duplicate_keys(value, field_name)
    elif isinstance(value, Mapping):
        raw_scores = dict(value)
    else:
        raise ValueError(f"{field_name} must be a JSON object or mapping")
    expected = set(labels)
    actual = {str(label) for label in raw_scores}
    if actual != expected:
        raise ValueError(f"incomplete {field_name}; labels do not exactly match")
    return _validated_numeric_vector(
        raw_scores, labels, field_name, probability=True
    )


def _parse_json_value(value: Any, field_name: str) -> Any:
    if value is None or value == "":
        raise ValueError(f"missing {field_name}")
    if not isinstance(value, str):
        return value

    def reject_duplicate_keys(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"{field_name} contains duplicate key {key!r}")
            result[key] = item
        return result

    try:
        return json.loads(value, object_pairs_hook=reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} is not valid JSON: {exc}") from exc


def _parse_complete_probabilities(
    value: Any, labels: Sequence[str], field_name: str
) -> Dict[str, float]:
    parsed = _parse_json_value(value, field_name)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    if {str(label) for label in parsed} != set(labels):
        raise ValueError(f"{field_name} must exactly match its label contract")
    return _validated_numeric_vector(
        parsed, labels, field_name, probability=True
    )


def _parse_complete_raw_logits(value: Any, field_name: str) -> Dict[str, float]:
    parsed = _parse_json_value(value, field_name)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{field_name} must be a JSON object")
    if {str(label) for label in parsed} != set(MODEL_LABELS):
        raise ValueError(f"{field_name} must exactly match MODEL_LABELS")
    return _validated_numeric_vector(
        parsed, MODEL_LABELS, field_name, probability=False
    )


def validate_v5_prediction_provenance(
    row: Mapping[str, Any], raw_logits: Mapping[str, float]
) -> Dict[str, Any]:
    thresholds = _parse_complete_probabilities(
        row.get("thresholds_json"), MODEL_LABELS, "thresholds_json"
    )
    views = _parse_json_value(row.get("view_logits_json"), "view_logits_json")
    if not isinstance(views, list) or not views:
        raise ValueError("view_logits_json must be a non-empty JSON list")
    seen_names = set()
    normalized_views = []
    per_label_values: Dict[str, List[float]] = {
        label: [] for label in MODEL_LABELS
    }
    for index, view in enumerate(views):
        if not isinstance(view, Mapping):
            raise ValueError(f"view_logits_json[{index}] must be an object")
        if set(view) != {"name", "transformations", "input_sha256", "raw_logits"}:
            raise ValueError(
                f"view_logits_json[{index}] has an invalid provenance field set"
            )
        transformations = view.get("transformations")
        if not isinstance(transformations, list) or any(
            not isinstance(item, str) for item in transformations
        ):
            raise ValueError(
                f"view_logits_json[{index}].transformations must be a string list"
            )
        name = str(view.get("name") or "")
        if not name or name in seen_names:
            raise ValueError("view names must be non-empty and unique")
        seen_names.add(name)
        digest = str(view.get("input_sha256") or "")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"view_logits_json[{index}] has invalid input_sha256")
        logits = _parse_complete_raw_logits(
            view.get("raw_logits"), f"view_logits_json[{index}].raw_logits"
        )
        for label in MODEL_LABELS:
            per_label_values[label].append(logits[label])
        normalized_views.append(dict(view))
    expected_aggregate = {
        label: max(per_label_values[label]) for label in MODEL_LABELS
    }
    for label in MODEL_LABELS:
        if not math.isclose(
            float(raw_logits[label]), expected_aggregate[label], rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(
                f"raw_logits_json[{label!r}] is not the maximum per-view raw logit"
            )

    provenance = _parse_json_value(
        row.get("detector_provenance_json"), "detector_provenance_json"
    )
    if not isinstance(provenance, Mapping):
        raise ValueError("detector_provenance_json must be an object")
    required = {
        "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
        "label_contract": MODEL_SCORE_CONTRACT,
        "input_contract": MODEL_INPUT_CONTRACT,
        "view_aggregation": VIEW_AGGREGATION_METHOD,
        "calibration_method": CALIBRATION_METHOD,
    }
    for field_name, expected in required.items():
        if provenance.get(field_name) != expected:
            raise ValueError(
                f"detector provenance {field_name} must be {expected!r}"
            )
    metadata_sha256 = str(provenance.get("metadata_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", metadata_sha256):
        raise ValueError("detector provenance metadata_sha256 is invalid")
    if int(provenance.get("view_count", -1)) != len(normalized_views):
        raise ValueError("detector provenance view_count does not match view logits")
    if provenance.get("views") != normalized_views:
        raise ValueError("detector provenance views do not match view_logits_json")
    provenance_logits = _parse_complete_raw_logits(
        provenance.get("aggregated_raw_logits"),
        "detector_provenance_json.aggregated_raw_logits",
    )
    for label in MODEL_LABELS:
        if not math.isclose(
            provenance_logits[label], float(raw_logits[label]), rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError("detector provenance aggregated logits do not match")
    return {
        "thresholds": thresholds,
        "views": normalized_views,
        "provenance": dict(provenance),
    }



def parse_prediction_label_list(value: Any) -> List[str]:
    if isinstance(value, list):
        raw_labels = value
    else:
        text = str(value or "").strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            raw_labels = parsed
        else:
            raw_labels = [
                part.strip()
                for part in text.replace("|", ",").split(",")
                if part.strip()
            ]
    if any(not isinstance(label, str) for label in raw_labels):
        raise ValueError("predicted_labels must contain only strings")
    unknown = sorted(set(raw_labels) - set(MODEL_LABELS))
    if unknown:
        raise ValueError(
            "predicted_labels contains unknown labels: " + ", ".join(unknown)
        )
    selected = set(raw_labels)
    return [label for label in MODEL_LABELS if label in selected]

def validate_prediction_rows(
    cases: Sequence[Mapping[str, Any]],
    prediction_rows: Sequence[Mapping[str, Any]],
    require_predicted_labels: bool = True,
) -> Dict[PredictionKey, Dict[str, Any]]:
    expected: Dict[PredictionKey, Mapping[str, Any]] = {}
    for case in cases:
        key = case_prediction_key(case)
        if not key[0]:
            raise ValueError(f"evaluation case in {key[1] or '<unknown source>'} has no id")
        if not key[1]:
            raise ValueError(f"evaluation case {key[0]!r} has no source file")
        if key in expected:
            raise ValueError(
                f"duplicate evaluation case key id={key[0]!r}, source_file={key[1]!r}"
            )
        expected[key] = case

    indexed: Dict[PredictionKey, Dict[str, Any]] = {}
    errors = []
    for row_number, source_row in enumerate(prediction_rows, start=1):
        row = dict(source_row)
        key = prediction_key(row.get("id"), row.get("source_file"))
        descriptor = f"prediction row {row_number}"
        if not key[0]:
            errors.append(f"{descriptor}: missing id")
            continue
        if not key[1]:
            errors.append(f"{descriptor} ({key[0]}): missing source_file")
            continue
        if key in indexed:
            errors.append(
                f"{descriptor}: duplicate prediction key id={key[0]!r}, source_file={key[1]!r}"
            )
            continue
        try:
            scores, score_contract = parse_score_vector_contract(
                row.get("scores_json", row.get("scores"))
            )
            declared_contract = str(row.get("label_contract") or "")
            if score_contract == MODEL_SCORE_CONTRACT:
                if declared_contract != MODEL_SCORE_CONTRACT:
                    raise ValueError(
                        f"v5 prediction rows must declare label_contract="
                        f"{MODEL_SCORE_CONTRACT!r}"
                    )
                raw_logits = _parse_complete_raw_logits(
                    row.get("raw_logits_json"), "raw_logits_json"
                )
                provenance = validate_v5_prediction_provenance(row, raw_logits)
                row["_raw_logits"] = raw_logits
                row["_thresholds"] = provenance["thresholds"]
                row["_view_logits"] = provenance["views"]
                row["_detector_provenance"] = provenance["provenance"]
            elif declared_contract and declared_contract != LEGACY_SCORE_CONTRACT:
                raise ValueError(
                    f"legacy prediction label_contract must be "
                    f"{LEGACY_SCORE_CONTRACT!r} when provided"
                )
            if require_predicted_labels:
                label_value = row.get(
                    "predicted_labels", row.get("model_predicted_labels")
                )
                if label_value is None or (
                    isinstance(label_value, str) and not label_value.strip()
                ):
                    raise ValueError("missing predicted_labels")
                parsed_labels = parse_prediction_label_list(label_value)
                if parsed_labels is None:
                    raise ValueError("missing predicted_labels")
                unknown_labels = sorted(set(parsed_labels) - set(MODEL_LABELS))
                if unknown_labels:
                    raise ValueError(
                        "predicted_labels contains unknown labels: "
                        + ", ".join(unknown_labels)
                    )
                if score_contract == LEGACY_SCORE_CONTRACT:
                    selected = set(parsed_labels)
                    selected.discard(PRIMARY_ACTIVE_LABEL)
                    if selected.intersection(RISK_LABELS):
                        selected.add(PRIMARY_ACTIVE_LABEL)
                    parsed_labels = [
                        label for label in MODEL_LABELS if label in selected
                    ]
                row["predicted_labels"] = parsed_labels
            row["_scores"] = scores
            row["_score_contract"] = score_contract
        except ValueError as exc:
            errors.append(f"{descriptor} ({key[0]} from {key[1]}): {exc}")
            continue
        indexed[key] = row

    unknown = sorted(set(indexed) - set(expected))
    missing = sorted(set(expected) - set(indexed))
    if unknown:
        preview = ", ".join(f"{row_id}@{source}" for row_id, source in unknown[:10])
        errors.append(
            f"unknown prediction rows ({len(unknown)}): {preview}"
            + (" ..." if len(unknown) > 10 else "")
        )
    if missing:
        preview = ", ".join(f"{row_id}@{source}" for row_id, source in missing[:10])
        errors.append(
            f"missing prediction rows ({len(missing)}): {preview}"
            + (" ..." if len(missing) > 10 else "")
        )
    if errors:
        raise ValueError("Prediction coverage validation failed:\n- " + "\n- ".join(errors))
    return indexed
