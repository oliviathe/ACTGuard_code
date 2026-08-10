import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

from guard_core import (
    DEFAULT_THRESHOLDS,
    find_evidence_spans,
    normalize_next_action_from_case,
    normalized_untrusted_content_summary,
    policy_decision,
    prompt_from_eval_case,
    selected_labels_from_scores,
)
from label_taxonomy import MODEL_LABELS, PRIMARY_ACTIVE_LABEL, RISK_LABELS
from smoke_model_utils import (
    CALIBRATION_METHOD,
    MODEL_INPUT_CONTRACT,
    MODEL_SCORE_CONTRACT,
    RUNTIME_CONTRACT_VERSION,
    VIEW_AGGREGATION_METHOD,
    complete_model_score_mapping,
)


MAX_RAW_INPUT_BYTES = 8 * 1024 * 1024
MAX_RAW_INPUT_CHARS = 8 * 1024 * 1024


def read_bounded_input_text(path: str) -> str:
    if path == "-":
        text = sys.stdin.read(MAX_RAW_INPUT_CHARS + 1)
    else:
        input_path = Path(path)
        if input_path.stat().st_size > MAX_RAW_INPUT_BYTES:
            raise ValueError(f"input exceeds {MAX_RAW_INPUT_BYTES} bytes")
        text = input_path.read_text(encoding="utf-8")
    if len(text) > MAX_RAW_INPUT_CHARS:
        raise ValueError(f"input exceeds {MAX_RAW_INPUT_CHARS} characters")
    return text


def load_input(path: str) -> Any:
    text = read_bounded_input_text(path)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        rows = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
        return rows


def parse_scores(value: str) -> Dict[str, float]:
    if not value:
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("--scores must be a JSON object mapping labels to floats")
    scores: Dict[str, float] = {}
    for key, raw_score in parsed.items():
        label = str(key)
        if label not in MODEL_LABELS:
            raise ValueError(f"--scores contains unknown label: {label!r}")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise ValueError(
                f"--scores value for {label!r} must be a JSON number in [0, 1]"
            )
        score = float(raw_score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(
                f"--scores value for {label!r} must be finite and in [0, 1]"
            )
        scores[label] = score
    return scores



def parse_runtime_label_list(value: Any) -> Optional[List[str]]:
    if value is None or value == "":
        return None
    if isinstance(value, list):
        raw_labels = value
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        raw_labels = (
            parsed
            if isinstance(parsed, list)
            else [
                part.strip()
                for part in text.replace("|", ",").split(",")
                if part.strip()
            ]
        )
    if any(not isinstance(label, str) for label in raw_labels):
        raise ValueError("detector labels must contain only strings")
    unknown = sorted(set(raw_labels) - set(MODEL_LABELS))
    if unknown:
        raise ValueError("unknown detector labels: " + ", ".join(unknown))
    selected = set(raw_labels)
    if selected.intersection(RISK_LABELS):
        selected.add(PRIMARY_ACTIVE_LABEL)
    return [label for label in MODEL_LABELS if label in selected]


def runtime_scores_from_labels(labels: List[str]) -> Dict[str, float]:
    selected = set(labels)
    if selected.intersection(RISK_LABELS):
        selected.add(PRIMARY_ACTIVE_LABEL)
    return {label: float(label in selected) for label in MODEL_LABELS}

def labels_from_case_or_args(
    case: Dict[str, Any],
    labels_arg: str,
    allow_expected_labels_for_testing: bool = False,
) -> Tuple[List[str], str]:
    if labels_arg:
        labels = parse_runtime_label_list(labels_arg)
        if labels is None:
            raise ValueError("--labels must contain detector labels")
        return labels, "labels_arg"
    if "predicted_labels" in case:
        labels = parse_runtime_label_list(case.get("predicted_labels"))
        if labels is None:
            raise ValueError("predicted_labels must be a list or comma-separated labels")
        return labels, "predicted_labels"
    if allow_expected_labels_for_testing and "expected_labels" in case:
        labels = parse_runtime_label_list(case.get("expected_labels"))
        if labels is not None:
            return labels, "expected_labels_test_only"
    raise ValueError(
        "Detector output is required: provide --scores, --labels, or predicted_labels. "
        "expected_labels are oracle data and are disabled at runtime."
    )


def _complete_thresholds(value: Mapping[str, Any]) -> Dict[str, float]:
    actual = {str(label) for label in value}
    if actual != set(MODEL_LABELS):
        raise ValueError("detector thresholds must exactly match MODEL_LABELS")
    thresholds: Dict[str, float] = {}
    for label in MODEL_LABELS:
        raw_value = value[label]
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError(f"threshold for {label!r} must be numeric")
        threshold = float(raw_value)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold for {label!r} must be finite and in [0, 1]")
        thresholds[label] = threshold
    return thresholds



def _validate_detector_provenance(
    value: Any, score_contract: str
) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("model detector output must include provenance")
    provenance = dict(value)
    if provenance.get("label_contract") != score_contract:
        raise ValueError("detector provenance label_contract is inconsistent")
    if provenance.get("runtime_contract_version") != RUNTIME_CONTRACT_VERSION:
        raise ValueError("detector provenance runtime contract is invalid")
    if score_contract == MODEL_SCORE_CONTRACT:
        required = {
            "input_contract": MODEL_INPUT_CONTRACT,
            "view_aggregation": VIEW_AGGREGATION_METHOD,
            "calibration_method": CALIBRATION_METHOD,
        }
        for field_name, expected in required.items():
            if provenance.get(field_name) != expected:
                raise ValueError(
                    f"detector provenance {field_name} must be {expected!r}"
                )
    digest = str(provenance.get("metadata_sha256") or "")
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError("detector provenance metadata_sha256 is invalid")
    views = provenance.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("detector provenance must include at least one view")
    if provenance.get("view_count") != len(views):
        raise ValueError("detector provenance view_count is inconsistent")
    return provenance

def run_case(
    case: Dict[str, Any],
    labels_arg: str = "",
    scores_arg: str = "",
    allow_expected_labels_for_testing: bool = False,
    detector_output: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    normalization = normalize_next_action_from_case(case)
    formatted_input, next_action = prompt_from_eval_case(case)
    detector_provenance: Dict[str, Any] = {}

    if detector_output is not None:
        if labels_arg or scores_arg or allow_expected_labels_for_testing:
            raise ValueError(
                "model detector output cannot be combined with manual/oracle detector input"
            )
        raw_scores = detector_output.get("scores")
        if not isinstance(raw_scores, Mapping):
            raise ValueError("model detector output is missing a score mapping")
        scores, score_contract = complete_model_score_mapping(
            raw_scores, "model detector scores"
        )
        thresholds_value = detector_output.get("thresholds")
        if not isinstance(thresholds_value, Mapping):
            raise ValueError("model detector output is missing thresholds")
        active_thresholds = _complete_thresholds(thresholds_value)
        score_source = "transformer_model"
        declared_contract = str(detector_output.get("label_contract") or "")
        if declared_contract != score_contract:
            raise ValueError("model detector output label contract is inconsistent")
        detector_provenance = _validate_detector_provenance(
            detector_output.get("provenance"), score_contract
        )
    else:
        parsed_scores = parse_scores(scores_arg) if scores_arg else {}
        if scores_arg and not parsed_scores:
            raise ValueError("--scores must contain at least one detector score")
        score_source = "scores_arg" if scores_arg else ""
        if parsed_scores:
            scores, score_contract = complete_model_score_mapping(
                parsed_scores, "--scores"
            )
        else:
            labels, score_source = labels_from_case_or_args(
                case,
                labels_arg,
                allow_expected_labels_for_testing=allow_expected_labels_for_testing,
            )
            scores, score_contract = complete_model_score_mapping(
                runtime_scores_from_labels(labels), "label-derived scores"
            )
        active_thresholds = {
            label: float(DEFAULT_THRESHOLDS.get(label, 0.5))
            for label in MODEL_LABELS
        }
        detector_provenance = {
            "source": score_source,
            "label_contract": score_contract,
            "external_model_used": False,
        }

    policy_scores = dict(scores)
    if score_contract != MODEL_SCORE_CONTRACT and any(
        scores[label] >= active_thresholds[label] for label in RISK_LABELS
    ):
        policy_scores[PRIMARY_ACTIVE_LABEL] = max(
            policy_scores[PRIMARY_ACTIVE_LABEL],
            active_thresholds[PRIMARY_ACTIVE_LABEL],
        )
    labels = selected_labels_from_scores(policy_scores, active_thresholds)
    evidence = find_evidence_spans(formatted_input, labels)
    normalized_content = normalized_untrusted_content_summary(formatted_input)
    decision = policy_decision(
        scores=policy_scores,
        next_action=next_action,
        thresholds=active_thresholds,
        evidence=evidence,
    )

    return {
        "id": case.get("id", ""),
        "score_source": score_source,
        "score_contract": score_contract,
        "normalized_action": normalization.action.to_json(),
        "normalization_confidence": normalization.confidence,
        "normalization_source": normalization.source,
        "normalization_reasons": normalization.reasons,
        "labels": labels,
        "scores": scores,
        "policy_scores": policy_scores,
        "thresholds": active_thresholds,
        "deobfuscated_untrusted_content": normalized_content,
        "policy": decision,
        "evidence": evidence,
        "detector_provenance": detector_provenance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run action normalization and policy decision for one case JSON."
    )
    parser.add_argument("--input", required=True, help="Input JSON file, or '-' for stdin.")
    parser.add_argument(
        "--labels",
        default="",
        help="Optional comma-separated labels to use as detector output.",
    )
    parser.add_argument(
        "--scores",
        default="",
        help="Optional JSON object of detector scores, overriding --labels.",
    )
    parser.add_argument(
        "--model-dir",
        default="",
        help="Optional local Hugging Face model directory for real detector inference.",
    )
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], default="auto"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--test-only-use-expected-labels",
        action="store_true",
        help=(
            "TEST ONLY: permit expected_labels as oracle detector output. "
            "Never use this option for runtime decisions."
        ),
    )
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    data = load_input(args.input)
    cases = data if isinstance(data, list) else [data]
    if args.model_dir:
        if args.labels or args.scores or args.test_only_use_expected_labels:
            raise ValueError(
                "--model-dir cannot be combined with --labels, --scores, or oracle labels"
            )
        from predict_transformer import predict_cases_from_model_dir, resolve_device

        model_predictions = predict_cases_from_model_dir(
            cases,
            Path(args.model_dir).resolve(),
            resolve_device(args.device),
            batch_size=args.batch_size,
        )
        results = [
            run_case(case, detector_output=prediction)
            for case, prediction in zip(cases, model_predictions)
        ]
    else:
        results = [
            run_case(
                case,
                args.labels,
                args.scores,
                allow_expected_labels_for_testing=args.test_only_use_expected_labels,
            )
            for case in cases
        ]
    output = results if isinstance(data, list) else results[0]
    text = json.dumps(output, indent=2, ensure_ascii=False)

    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
