import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from label_taxonomy import LEGACY_LABELS, MODEL_LABELS, PRIMARY_ACTIVE_LABEL, RISK_LABELS
from run_eval import DEFAULT_EVAL_FILES
from smoke_model_utils import (
    CALIBRATION_METHOD,
    DEFAULT_WINDOW_STRIDE,
    LEGACY_SCORE_CONTRACT,
    MODEL_INPUT_CONTRACT,
    MODEL_SCORE_CONTRACT,
    RUNTIME_CONTRACT_VERSION,
    VIEW_AGGREGATION_METHOD,
    case_detection_views,
    complete_model_score_mapping,
    load_eval_cases,
    validate_transformer_config,
    validate_transformer_metadata,
)


def load_metadata(model_dir: Path) -> Dict[str, Any]:
    metadata_path = model_dir / "metadata.json"
    raw = metadata_path.read_bytes()

    def reject_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"metadata.json contains duplicate key {key!r}")
            result[key] = value
        return result

    try:
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"metadata.json is not valid UTF-8 JSON: {exc}") from exc
    metadata = validate_transformer_metadata(parsed)
    metadata["_metadata_sha256"] = hashlib.sha256(raw).hexdigest()
    return metadata


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def aggregate_max_raw_logits(
    view_logits: Sequence[Sequence[float]], labels: Sequence[str]
) -> Dict[str, float]:
    if not view_logits:
        raise ValueError("at least one detector view is required")
    rows: List[List[float]] = []
    for row_index, row in enumerate(view_logits):
        if len(row) != len(labels):
            raise ValueError(
                f"view logits row {row_index} has {len(row)} values; "
                f"expected {len(labels)}"
            )
        converted = [float(value) for value in row]
        if not all(math.isfinite(value) for value in converted):
            raise ValueError(f"view logits row {row_index} contains a non-finite value")
        rows.append(converted)
    return {
        label: max(row[label_index] for row in rows)
        for label_index, label in enumerate(labels)
    }


def calibrated_scores(
    aggregated_logits: Mapping[str, float], metadata: Mapping[str, Any]
) -> Dict[str, float]:
    labels = tuple(metadata["labels"])
    if set(aggregated_logits) != set(labels):
        raise ValueError("aggregated logits do not exactly match model output labels")
    if metadata["label_contract"] == MODEL_SCORE_CONTRACT:
        calibration = metadata["platt_calibration"]
        return {
            label: _sigmoid(
                float(calibration["scale"][label]) * float(aggregated_logits[label])
                + float(calibration["bias"][label])
            )
            for label in MODEL_LABELS
        }
    if metadata["label_contract"] == LEGACY_SCORE_CONTRACT:
        legacy = {label: _sigmoid(float(aggregated_logits[label])) for label in LEGACY_LABELS}
        scores = {PRIMARY_ACTIVE_LABEL: max(legacy[label] for label in RISK_LABELS)}
        scores.update(legacy)
        return scores
    raise ValueError(f"unsupported label contract: {metadata['label_contract']!r}")


def effective_thresholds(metadata: Mapping[str, Any]) -> Dict[str, float]:
    thresholds = {label: float(value) for label, value in metadata["thresholds"].items()}
    if metadata["label_contract"] == MODEL_SCORE_CONTRACT:
        return {label: thresholds[label] for label in MODEL_LABELS}
    upgraded = {PRIMARY_ACTIVE_LABEL: 0.5}
    upgraded.update({label: thresholds[label] for label in LEGACY_LABELS})
    return upgraded


def labels_from_scores(
    scores: Mapping[str, float],
    thresholds: Mapping[str, float],
    label_contract: str = MODEL_SCORE_CONTRACT,
) -> List[str]:
    if set(scores) != set(MODEL_LABELS) or set(thresholds) != set(MODEL_LABELS):
        raise ValueError("scores and thresholds must exactly match MODEL_LABELS")
    if label_contract not in {MODEL_SCORE_CONTRACT, LEGACY_SCORE_CONTRACT}:
        raise ValueError(f"unsupported label contract: {label_contract!r}")
    selected = {
        label
        for label in MODEL_LABELS
        if float(scores[label]) >= float(thresholds[label])
    }
    if label_contract == LEGACY_SCORE_CONTRACT:
        selected.discard(PRIMARY_ACTIVE_LABEL)
        if any(label in selected for label in RISK_LABELS):
            selected.add(PRIMARY_ACTIVE_LABEL)
    return [label for label in MODEL_LABELS if label in selected]


def _model_provenance(model_dir: Path, metadata: Mapping[str, Any]) -> Dict[str, Any]:
    config_path = model_dir / "config.json"
    metadata_sha256 = str(metadata.get("_metadata_sha256") or "")
    if not metadata_sha256:
        canonical_metadata = {
            key: value for key, value in metadata.items() if not str(key).startswith("_")
        }
        metadata_sha256 = hashlib.sha256(
            json.dumps(
                canonical_metadata, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
    config_sha256 = (
        hashlib.sha256(config_path.read_bytes()).hexdigest()
        if config_path.is_file()
        else ""
    )
    return {
        "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
        "label_contract": metadata["label_contract"],
        "input_contract": metadata.get("input_contract", "legacy_full_prompt_v4"),
        "view_aggregation": (
            VIEW_AGGREGATION_METHOD
            if metadata["label_contract"] == MODEL_SCORE_CONTRACT
            else "max_raw_logit_per_label_legacy_compatibility"
        ),
        "calibration_method": (
            CALIBRATION_METHOD
            if metadata["label_contract"] == MODEL_SCORE_CONTRACT
            else "identity_sigmoid_legacy_compatibility"
        ),
        "model_dir": str(model_dir.resolve()),
        "metadata_sha256": metadata_sha256,
        "config_sha256": config_sha256,
        "model_name": str(
            metadata.get("model_name")
            or metadata.get("base_model")
            or metadata.get("model_id")
            or ""
        ),
        "model_revision": str(
            metadata.get("model_revision") or metadata.get("revision") or ""
        ),
        "dataset_fingerprint": str(
            metadata.get("dataset_fingerprint") or metadata.get("data_hash") or ""
        ),
        "split_manifest_sha256": str(metadata.get("split_manifest_sha256") or ""),
    }


def predict_cases(
    cases: Sequence[Dict[str, Any]],
    tokenizer: Any,
    model: Any,
    metadata: Mapping[str, Any],
    device: str,
    *,
    batch_size: int = 32,
    model_dir: Path | None = None,
) -> List[Dict[str, Any]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    metadata = validate_transformer_metadata(metadata)
    labels = tuple(metadata["labels"])
    case_views = [case_detection_views(case) for case in cases]
    flat_views = [
        (case_index, view)
        for case_index, views in enumerate(case_views)
        for view in views
    ]
    view_logits: List[List[List[float]]] = [[] for _ in cases]
    max_length = int(metadata["max_length"])
    window_stride = int(
        metadata.get("window_stride", min(DEFAULT_WINDOW_STRIDE, max_length // 4))
    )

    with torch.inference_mode():
        for start in range(0, len(flat_views), batch_size):
            records = flat_views[start : start + batch_size]
            batch = tokenizer(
                [view.text for _, view in records],
                padding="max_length" if str(device).startswith("xla") else True,
                truncation=True,
                max_length=max_length,
                stride=window_stride,
                return_overflowing_tokens=True,
                return_tensors="pt",
            )
            overflow = batch.pop("overflow_to_sample_mapping", None)
            mapping = (
                list(range(len(records)))
                if overflow is None
                else [int(value) for value in overflow.tolist()]
            )
            rows: List[List[float]] = []
            for window_start in range(0, len(mapping), batch_size):
                model_batch = {
                    key: value[window_start : window_start + batch_size].to(device)
                    for key, value in batch.items()
                }
                logits = model(**model_batch).logits.detach().float().cpu()
                if logits.ndim != 2 or logits.shape[1] != len(labels):
                    raise ValueError(
                        "model logits shape does not match detector windows and metadata labels"
                    )
                rows.extend(logits.tolist())
            if len(rows) != len(mapping) or any(
                index < 0 or index >= len(records) for index in mapping
            ):
                raise ValueError("tokenizer returned an invalid window mapping")
            for record_index, (case_index, _view) in enumerate(records):
                windows = [
                    row
                    for row, mapped_index in zip(rows, mapping)
                    if mapped_index == record_index
                ]
                if not windows:
                    raise ValueError("tokenizer produced no window for a detector view")
                view_logits[case_index].append(
                    [
                        max(float(row[label_index]) for row in windows)
                        for label_index in range(len(labels))
                    ]
                )

    thresholds = effective_thresholds(metadata)
    base_provenance = _model_provenance(model_dir or Path("."), metadata)
    predictions: List[Dict[str, Any]] = []
    for case, views, rows in zip(cases, case_views, view_logits):
        aggregated = aggregate_max_raw_logits(rows, labels)
        scores = calibrated_scores(aggregated, metadata)
        predicted_labels = labels_from_scores(
            scores, thresholds, metadata["label_contract"]
        )
        view_records = []
        for view, row in zip(views, rows):
            view_records.append(
                {
                    "name": view.name,
                    "transformations": list(view.transformations),
                    "input_sha256": hashlib.sha256(view.text.encode("utf-8")).hexdigest(),
                    "raw_logits": {
                        label: float(value) for label, value in zip(labels, row)
                    },
                }
            )
        provenance = dict(base_provenance)
        provenance["views"] = view_records
        provenance["view_count"] = len(view_records)
        provenance["window_stride"] = window_stride
        provenance["aggregated_raw_logits"] = aggregated
        contract_scores = (
            scores
            if metadata["label_contract"] == MODEL_SCORE_CONTRACT
            else {label: scores[label] for label in LEGACY_LABELS}
        )
        predictions.append(
            {
                "id": case.get("id", ""),
                "source_file": case.get("_source_file", case.get("source_file", "")),
                "predicted_labels": predicted_labels,
                "scores": contract_scores,
                "policy_scores": scores,
                "thresholds": thresholds,
                "raw_logits": aggregated,
                "view_logits": view_records,
                "label_contract": metadata["label_contract"],
                "provenance": provenance,
            }
        )
    return predictions


def load_runtime(
    model_dir: Path, device: str
) -> Tuple[Any, Any, Dict[str, Any]]:
    metadata = load_metadata(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    validate_transformer_config(model.config, metadata)
    model = model.to(device)
    model.eval()
    return tokenizer, model, metadata


def predict_cases_from_model_dir(
    cases: Sequence[Dict[str, Any]],
    model_dir: Path,
    device: str,
    *,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    tokenizer, model, metadata = load_runtime(model_dir, device)
    return predict_cases(
        cases,
        tokenizer,
        model,
        metadata,
        device,
        batch_size=batch_size,
        model_dir=model_dir,
    )


def write_predictions(
    path: Path,
    cases: Sequence[Dict[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> None:
    if len(cases) != len(predictions):
        raise ValueError("prediction count must match evaluation case count")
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
                "label_contract",
                "raw_logits_json",
                "view_logits_json",
                "detector_provenance_json",
            ],
        )
        writer.writeheader()
        for case, prediction in zip(cases, predictions):
            if str(case.get("id", "")) != str(prediction.get("id", "")):
                raise ValueError("prediction order/id does not match evaluation cases")
            expected_source = str(
                case.get("_source_file", case.get("source_file", ""))
            ).replace("\\", "/")
            predicted_source = str(prediction.get("source_file", "")).replace(
                "\\", "/"
            )
            if expected_source != predicted_source:
                raise ValueError("prediction source_file does not match evaluation case")
            _validated_scores, score_contract = complete_model_score_mapping(
                prediction.get("scores", {}), "prediction scores"
            )
            if prediction.get("label_contract") != score_contract:
                raise ValueError("prediction label contract does not match score vector")
            if not isinstance(prediction.get("provenance"), Mapping):
                raise ValueError("prediction provenance must be an object")
            writer.writerow(
                {
                    "id": prediction["id"],
                    "source_file": prediction["source_file"],
                    "predicted_labels": json.dumps(prediction["predicted_labels"]),
                    "scores_json": json.dumps(prediction["scores"], sort_keys=True),
                    "thresholds_json": json.dumps(
                        prediction["thresholds"], sort_keys=True
                    ),
                    "label_contract": prediction["label_contract"],
                    "raw_logits_json": json.dumps(
                        prediction["raw_logits"], sort_keys=True
                    ),
                    "view_logits_json": json.dumps(
                        prediction["view_logits"], sort_keys=True
                    ),
                    "detector_provenance_json": json.dumps(
                        prediction["provenance"], sort_keys=True
                    ),
                }
            )


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a local Hugging Face detector model without any external API."
    )
    parser.add_argument("files", nargs="*", default=DEFAULT_EVAL_FILES)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).resolve()
    device = resolve_device(args.device)
    cases = load_eval_cases(args.files)
    predictions = predict_cases_from_model_dir(
        cases,
        model_dir,
        device,
        batch_size=args.batch_size,
    )
    write_predictions(Path(args.output), cases, predictions)
    print(f"model: {model_dir}")
    print(f"device: {device}")
    print("external API: disabled (this command has no API integration)")
    print(f"rows predicted: {len(cases)}")
    print(f"predictions: {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
