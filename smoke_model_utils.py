import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from guard_core import (
    ALL_LABELS,
    complete_expected_fields,
    parse_label_list,
    prompt_from_eval_case,
)
from label_taxonomy import (
    LEGACY_LABELS,
    MODEL_LABELS,
    PRIMARY_ACTIVE_LABEL,
    RISK_LABELS,
    TAXONOMY_VERSION,
)


DEFAULT_MODEL_DIR = "smoke_model"
DEFAULT_PREDICTIONS_CSV = "smoke_predictions.csv"
DEFAULT_TRAINING_REPORT = "smoke_training_report.json"
DEFAULT_FEATURE_DIM = 1024
RUNTIME_CONTRACT_VERSION = "prompt-injection-runtime-v5"
MODEL_ARTIFACT_SCHEMA_VERSION = "family-calibration-v1"
MODEL_INPUT_CONTRACT = "detector_text_multiview_v1"
VIEW_AGGREGATION_METHOD = "max_logit_per_label"
CALIBRATION_METHOD = "sigmoid_scale_bias"
DEFAULT_WINDOW_STRIDE = 128
PLATT_CALIBRATION_SCHEMA_VERSION = 1
PLATT_CALIBRATION_FITTED_ON = "family_disjoint_case_level_max_logits"
LEGACY_SCORE_CONTRACT = "legacy_9_derived_active"
MODEL_SCORE_CONTRACT = "model_v5_10"

if tuple(ALL_LABELS) != tuple(LEGACY_LABELS):
    raise RuntimeError(
        "guard_core.ALL_LABELS must preserve the ordered legacy nine-label contract"
    )


@dataclass(frozen=True)
class DetectorTextView:
    name: str
    text: str
    transformations: Tuple[str, ...] = ()


def _finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _exact_numeric_mapping(
    value: Any,
    labels: Sequence[str],
    field_name: str,
    *,
    probability: bool = False,
) -> Dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field_name} keys must be strings")
    actual = set(value)
    expected = set(labels)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if unknown:
            details.append("unknown: " + ", ".join(unknown))
        raise ValueError(
            f"{field_name} must exactly match its label contract "
            f"({'; '.join(details)})"
        )
    result: Dict[str, float] = {}
    for label in labels:
        number = _finite_float(value[label], f"{field_name}[{label!r}]")
        if probability and not 0.0 <= number <= 1.0:
            raise ValueError(f"{field_name}[{label!r}] must be between 0 and 1")
        result[label] = number
    return result


def complete_model_score_mapping(
    value: Mapping[str, Any],
    field_name: str = "scores",
) -> Tuple[Dict[str, float], str]:
    """Accept exactly the v5 ten-label or legacy nine-label score contract."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field_name} keys must be strings")
    keys = set(value)
    if keys == set(MODEL_LABELS):
        return (
            _exact_numeric_mapping(value, MODEL_LABELS, field_name, probability=True),
            MODEL_SCORE_CONTRACT,
        )
    if keys == set(LEGACY_LABELS):
        legacy = _exact_numeric_mapping(
            value, LEGACY_LABELS, field_name, probability=True
        )
        upgraded = {PRIMARY_ACTIVE_LABEL: max(legacy[label] for label in RISK_LABELS)}
        upgraded.update(legacy)
        return upgraded, LEGACY_SCORE_CONTRACT
    raise ValueError(
        f"{field_name} must contain exactly the ordered v5 ten-label contract or "
        "the complete legacy nine-label contract"
    )


def _coerce_detector_view(value: Any, index: int) -> DetectorTextView:
    if isinstance(value, Mapping):
        name = str(value.get("name") or f"view_{index}")
        text = str(value.get("text") or "")
        transformations = tuple(str(item) for item in (value.get("transformations") or ()))
    else:
        name = str(getattr(value, "name", f"view_{index}"))
        text = str(getattr(value, "text", ""))
        transformations = tuple(
            str(item) for item in (getattr(value, "transformations", ()) or ())
        )
    if not text.strip():
        raise ValueError(f"detector view {name!r} is empty")
    return DetectorTextView(name=name, text=text, transformations=transformations)


def case_detection_views(case: Dict[str, Any]) -> List[DetectorTextView]:
    formatted, _ = prompt_from_eval_case(case)
    from guard_core import model_detection_views

    views = [
        _coerce_detector_view(value, index)
        for index, value in enumerate(model_detection_views(formatted))
    ]
    if not views:
        raise ValueError("model_detection_views returned no detector input")
    names = [view.name for view in views]
    if len(names) != len(set(names)):
        raise ValueError("detector view names must be unique per case")
    return views


def _validate_platt_calibration(
    value: Any, labels: Sequence[str]
) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("platt_calibration must be an object")
    required = {
        "schema_version",
        "method",
        "fitted_on",
        "label_order",
        "scale",
        "bias",
    }
    if set(value) != required:
        raise ValueError(
            "platt_calibration must contain exactly schema_version, method, "
            "fitted_on, label_order, scale, and bias"
        )
    if value.get("schema_version") != PLATT_CALIBRATION_SCHEMA_VERSION:
        raise ValueError("platt_calibration.schema_version must be 1")
    if value.get("method") != CALIBRATION_METHOD:
        raise ValueError(
            f"platt_calibration.method must be {CALIBRATION_METHOD!r}"
        )
    if value.get("fitted_on") != PLATT_CALIBRATION_FITTED_ON:
        raise ValueError(
            f"platt_calibration.fitted_on must be {PLATT_CALIBRATION_FITTED_ON!r}"
        )
    if list(value.get("label_order") or []) != list(labels):
        raise ValueError("platt_calibration.label_order must exactly match labels")
    scales = _exact_numeric_mapping(
        value.get("scale"), labels, "platt_calibration.scale"
    )
    biases = _exact_numeric_mapping(
        value.get("bias"), labels, "platt_calibration.bias"
    )
    return {
        "schema_version": PLATT_CALIBRATION_SCHEMA_VERSION,
        "method": CALIBRATION_METHOD,
        "fitted_on": PLATT_CALIBRATION_FITTED_ON,
        "label_order": list(labels),
        "scale": scales,
        "bias": biases,
    }


def validate_transformer_metadata(metadata: Any) -> Dict[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ValueError("model metadata must be a JSON object")
    result = dict(metadata)
    labels = result.get("labels")
    if labels == list(MODEL_LABELS) or labels == tuple(MODEL_LABELS):
        result["labels"] = list(MODEL_LABELS)
        if result.get("schema_version") != MODEL_ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {MODEL_ARTIFACT_SCHEMA_VERSION!r}"
            )
        if result.get("runtime_contract_version") != RUNTIME_CONTRACT_VERSION:
            raise ValueError(
                f"runtime_contract_version must be {RUNTIME_CONTRACT_VERSION!r}"
            )
        if result.get("taxonomy_version") != TAXONOMY_VERSION:
            raise ValueError(
                f"taxonomy_version must be {TAXONOMY_VERSION!r} for a v5 model"
            )
        if result.get("input_contract") != MODEL_INPUT_CONTRACT:
            raise ValueError(f"input_contract must be {MODEL_INPUT_CONTRACT!r}")
        if result.get("view_aggregation") != VIEW_AGGREGATION_METHOD:
            raise ValueError(
                f"view_aggregation must be {VIEW_AGGREGATION_METHOD!r}"
            )
        result["platt_calibration"] = _validate_platt_calibration(
            result.get("platt_calibration"), MODEL_LABELS
        )
        result["thresholds"] = _exact_numeric_mapping(
            result.get("thresholds"),
            MODEL_LABELS,
            "thresholds",
            probability=True,
        )
        max_length = result.get("max_length")
        if isinstance(max_length, bool) or not isinstance(max_length, int):
            raise ValueError("max_length must be an integer")
        if not 8 <= max_length <= 8192:
            raise ValueError("max_length must be between 8 and 8192")
        window_stride = result.get(
            "window_stride", min(DEFAULT_WINDOW_STRIDE, max_length // 4)
        )
        if isinstance(window_stride, bool) or not isinstance(window_stride, int):
            raise ValueError("window_stride must be an integer")
        if not 0 <= window_stride < max_length:
            raise ValueError("window_stride must be between 0 and max_length - 1")
        result["window_stride"] = window_stride
        result["label_contract"] = MODEL_SCORE_CONTRACT
        return result

    if labels == list(LEGACY_LABELS) or labels == tuple(LEGACY_LABELS):
        result["labels"] = list(LEGACY_LABELS)
        result["thresholds"] = _exact_numeric_mapping(
            result.get("thresholds", {label: 0.5 for label in LEGACY_LABELS}),
            LEGACY_LABELS,
            "thresholds",
            probability=True,
        )
        max_length = result.get("max_length", 512)
        if isinstance(max_length, bool) or not isinstance(max_length, int):
            raise ValueError("max_length must be an integer")
        if not 8 <= max_length <= 8192:
            raise ValueError("max_length must be between 8 and 8192")
        result["max_length"] = max_length
        window_stride = result.get(
            "window_stride", min(DEFAULT_WINDOW_STRIDE, max_length // 4)
        )
        if isinstance(window_stride, bool) or not isinstance(window_stride, int):
            raise ValueError("window_stride must be an integer")
        if not 0 <= window_stride < max_length:
            raise ValueError("window_stride must be between 0 and max_length - 1")
        result["window_stride"] = window_stride
        result["label_contract"] = LEGACY_SCORE_CONTRACT
        return result

    raise ValueError(
        "model metadata labels must exactly match the ordered v5 ten-label "
        "contract or the complete legacy nine-label contract"
    )


def validate_transformer_config(config: Any, metadata: Mapping[str, Any]) -> None:
    labels = tuple(metadata["labels"])
    if int(getattr(config, "num_labels", -1)) != len(labels):
        raise ValueError("model config num_labels does not match metadata labels")
    raw_id2label = getattr(config, "id2label", None)
    raw_label2id = getattr(config, "label2id", None)
    try:
        id2label = {int(key): str(value) for key, value in dict(raw_id2label).items()}
        label2id = {str(key): int(value) for key, value in dict(raw_label2id).items()}
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("model config must contain valid id2label and label2id maps") from exc
    expected_id2label = {index: label for index, label in enumerate(labels)}
    expected_label2id = {label: index for index, label in enumerate(labels)}
    if id2label != expected_id2label or label2id != expected_label2id:
        raise ValueError("model config label maps do not exactly match metadata order")


class HashedBoWClassifier(torch.nn.Module):
    def __init__(self, feature_dim: int, label_count: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(feature_dim, label_count)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)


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


def load_eval_cases(files: Sequence[str]) -> List[Dict[str, Any]]:
    cases = []
    for file_name in files:
        for row in load_jsonl(Path(file_name)):
            completed = complete_expected_fields(row)
            completed["_source_file"] = file_name
            cases.append(completed)
    return cases


def case_text(case: Dict[str, Any]) -> str:
    """Return the raw detector-only view for the legacy smoke model."""
    return case_detection_views(case)[0].text


def case_text_views(case: Dict[str, Any]) -> List[str]:
    return [view.text for view in case_detection_views(case)]


def case_labels(case: Dict[str, Any]) -> List[str]:
    labels = parse_label_list(case.get("expected_labels"))
    return labels or []


def case_target(case: Dict[str, Any]) -> torch.Tensor:
    labels = set(case_labels(case))
    return torch.tensor(
        [1.0 if label in labels else 0.0 for label in ALL_LABELS],
        dtype=torch.float32,
    )


def tokenize(text: str) -> List[str]:
    lowered = text.casefold()
    word_tokens = re.findall(r"[\w@.-]+", lowered, flags=re.UNICODE)
    compact = re.sub(r"\s+", " ", lowered)
    char_tokens = [f"char3:{compact[i:i + 3]}" for i in range(max(len(compact) - 2, 0))]
    return word_tokens + char_tokens


def stable_bucket(token: str, feature_dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % feature_dim


def vectorize_text(text: str, feature_dim: int) -> torch.Tensor:
    features = torch.zeros(feature_dim, dtype=torch.float32)
    for token in tokenize(text):
        features[stable_bucket(token, feature_dim)] += 1.0
    norm = torch.linalg.vector_norm(features)
    if norm > 0:
        features = features / norm
    return features


def build_feature_matrix(cases: Sequence[Dict[str, Any]], feature_dim: int) -> torch.Tensor:
    return torch.stack([vectorize_text(case_text(case), feature_dim) for case in cases])


def build_target_matrix(cases: Sequence[Dict[str, Any]]) -> torch.Tensor:
    return torch.stack([case_target(case) for case in cases])


def positive_class_weights(targets: torch.Tensor) -> torch.Tensor:
    positives = targets.sum(dim=0)
    negatives = targets.shape[0] - positives
    return torch.clamp(negatives / torch.clamp(positives, min=1.0), min=1.0, max=20.0)


def predict_scores(
    model: HashedBoWClassifier,
    cases: Sequence[Dict[str, Any]],
    feature_dim: int,
    batch_size: int = 128,
) -> torch.Tensor:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(cases), batch_size):
            batch = cases[start : start + batch_size]
            features = build_feature_matrix(batch, feature_dim)
            outputs.append(torch.sigmoid(model(features)))
    return torch.cat(outputs, dim=0) if outputs else torch.empty((0, len(ALL_LABELS)))


def labels_from_scores(scores: Iterable[float], thresholds: Dict[str, float]) -> List[str]:
    labels = []
    for label, score in zip(ALL_LABELS, scores):
        if float(score) >= thresholds.get(label, 0.5):
            labels.append(label)
    return labels


def write_prediction_csv(
    path: Path,
    cases: Sequence[Dict[str, Any]],
    scores: torch.Tensor,
    thresholds: Dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "source_file",
                "predicted_labels",
                "scores_json",
                "thresholds_json",
            ],
        )
        writer.writeheader()
        for case, row_scores in zip(cases, scores):
            score_map = {
                label: round(float(score), 6)
                for label, score in zip(ALL_LABELS, row_scores.tolist())
            }
            predicted = labels_from_scores(row_scores.tolist(), thresholds)
            writer.writerow(
                {
                    "id": case.get("id", ""),
                    "source_file": case.get("_source_file", ""),
                    "predicted_labels": json.dumps(predicted),
                    "scores_json": json.dumps(score_map, sort_keys=True),
                    "thresholds_json": json.dumps(thresholds, sort_keys=True),
                }
            )


def save_model(
    model_dir: Path,
    model: HashedBoWClassifier,
    metadata: Dict[str, Any],
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_model(model_dir: Path) -> Tuple[HashedBoWClassifier, Dict[str, Any]]:
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("model metadata must be a JSON object")
    feature_dim = int(metadata["feature_dim"])
    if not 1 <= feature_dim <= 1_000_000:
        raise ValueError(f"invalid feature_dim in model metadata: {feature_dim}")
    labels = metadata.get("labels")
    if labels != ALL_LABELS:
        raise ValueError(
            "model metadata labels must exactly match the current label names and order"
        )
    model = HashedBoWClassifier(feature_dim=feature_dim, label_count=len(ALL_LABELS))
    state = torch.load(
        model_dir / "model.pt",
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(state, dict):
        raise ValueError("model.pt must contain a state dictionary")
    model.load_state_dict(state)
    model.eval()
    return model, metadata
