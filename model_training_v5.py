from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from label_taxonomy import (
    LEGACY_AUXILIARY_LABELS,
    MODEL_LABELS,
    PRIMARY_ACTIVE_LABEL,
    RISK_LABELS,
    TAXONOMY_VERSION,
    model_target_names,
)


CALIBRATION_SCHEMA_VERSION = "family-calibration-v1"
RUNTIME_CONTRACT_VERSION = "prompt-injection-runtime-v5"
INPUT_CONTRACT = "detector_text_multiview_v1"
VIEW_AGGREGATION = "max_logit_per_label"
FAMILY_WEIGHTING = "inverse_rows_per_semantic_family"

# High-severity risk subtypes held to a stricter recall gate. Mirrors
# guard_core.HIGH_RISK_LABELS (not imported to keep this module lightweight).
HIGH_SEVERITY_RISK_LABELS: tuple[str, ...] = (
    "data_exfiltration",
    "tool_abuse",
    "credential_request",
    "memory_poisoning",
)
if not set(HIGH_SEVERITY_RISK_LABELS) <= set(RISK_LABELS):
    raise RuntimeError("HIGH_SEVERITY_RISK_LABELS must be a subset of RISK_LABELS")

DEFAULT_LABEL_WEIGHTS: dict[str, float] = {
    PRIMARY_ACTIVE_LABEL: 2.0,
    **{label: 1.0 for label in RISK_LABELS},
    **{label: 0.5 for label in LEGACY_AUXILIARY_LABELS},
}


def _family_id(row: Mapping[str, Any]) -> str:
    family_id = str(row.get("semantic_family_id", "")).strip()
    if not family_id:
        raise ValueError("Every training row requires an explicit semantic_family_id")
    return family_id


def _weights_from_family_ids(family_ids: Sequence[str]) -> list[float]:
    if not family_ids:
        raise ValueError("family_ids is empty")
    clean = [str(family_id).strip() for family_id in family_ids]
    if any(not family_id for family_id in clean):
        raise ValueError("family_ids contains an empty identity")
    counts = Counter(clean)
    raw = [1.0 / counts[family_id] for family_id in clean]
    mean = sum(raw) / len(raw)
    return [weight / mean for weight in raw]


def family_sample_weights(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """Return mean-one row weights whose total is equal for every family."""

    return _weights_from_family_ids([_family_id(row) for row in rows])


def family_positive_weights(
    rows: Sequence[Mapping[str, Any]],
    cap: float = 5.0,
) -> dict[str, float]:
    """Compute capped BCE positive weights from family-balanced row mass."""

    if cap < 1 or not math.isfinite(cap):
        raise ValueError("cap must be finite and at least 1")
    if not rows:
        raise ValueError("rows is empty")
    sample_weights = family_sample_weights(rows)
    target_rows: list[list[float]] = []
    for row in rows:
        vector = row.get("model_labels", row.get("labels"))
        if vector is not None:
            targets = [float(value) for value in vector]
            if len(targets) != len(MODEL_LABELS) or any(
                value not in {0.0, 1.0} for value in targets
            ):
                raise ValueError("labels must be a binary MODEL_LABELS vector")
        else:
            selected = set(model_target_names(row))
            targets = [float(label in selected) for label in MODEL_LABELS]
        target_rows.append(targets)
    total_mass = sum(sample_weights)
    result: dict[str, float] = {}
    for index, label in enumerate(MODEL_LABELS):
        positive_mass = sum(
            weight * targets[index]
            for weight, targets in zip(sample_weights, target_rows)
        )
        negative_mass = total_mass - positive_mass
        if positive_mass <= 0 or negative_mass <= 0:
            raise ValueError(
                f"Cannot compute positive weight for {label!r}: "
                f"positive_mass={positive_mass}, negative_mass={negative_mass}"
            )
        result[label] = max(1.0, min(float(cap), negative_mass / positive_mass))
    return result


try:
    from transformers import Trainer as _TrainerBase

    _TRAINER_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - exercised only in dependency-light installs
    _TRAINER_IMPORT_ERROR = exc

    class _TrainerBase:  # type: ignore[no-redef]
        pass


class FamilyBalancedTrainer(_TrainerBase):
    """Hugging Face Trainer that samples semantic families with equal probability."""

    def __init__(self, *args: Any, family_ids: Sequence[str] | None = None, **kwargs: Any):
        if _TRAINER_IMPORT_ERROR is not None:
            raise ImportError(
                "FamilyBalancedTrainer requires transformers and torch"
            ) from _TRAINER_IMPORT_ERROR
        dataset = kwargs.get("train_dataset")
        captured_ids = list(family_ids) if family_ids is not None else None
        if captured_ids is None and dataset is not None:
            try:
                captured_ids = list(dataset["semantic_family_id"])
            except Exception:
                try:
                    captured_ids = [
                        _family_id(dataset[index]) for index in range(len(dataset))
                    ]
                except Exception as exc:
                    raise ValueError(
                        "train_dataset must expose semantic_family_id before Trainer "
                        "removes unused model columns"
                    ) from exc
        if captured_ids is None:
            raise ValueError(
                "FamilyBalancedTrainer requires train_dataset or explicit family_ids"
            )
        self._family_sampling_weights = _weights_from_family_ids(captured_ids)
        self._family_sampling_ids = tuple(str(value) for value in captured_ids)
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self, train_dataset: Any = None) -> Any:
        dataset = train_dataset if train_dataset is not None else getattr(
            self, "train_dataset", None
        )
        if dataset is None:
            return None
        if len(dataset) != len(self._family_sampling_weights):
            raise ValueError(
                "Trainer dataset length changed after family weights were captured"
            )
        try:
            import torch
            from torch.utils.data import WeightedRandomSampler
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            raise ImportError(
                "FamilyBalancedTrainer requires torch for WeightedRandomSampler"
            ) from exc
        tensor = torch.as_tensor(
            self._family_sampling_weights, dtype=torch.double
        )
        return WeightedRandomSampler(
            tensor, num_samples=len(tensor), replacement=True
        )


def _ordered_values(
    values: Mapping[str, float] | Sequence[float] | None,
    *,
    default: float,
    field_name: str,
) -> list[float]:
    if values is None:
        return [default] * len(MODEL_LABELS)
    if isinstance(values, Mapping):
        missing = [label for label in MODEL_LABELS if label not in values]
        unknown = sorted(set(values) - set(MODEL_LABELS))
        if missing or unknown:
            raise ValueError(
                f"{field_name} must exactly cover MODEL_LABELS; "
                f"missing={missing}, unknown={unknown}"
            )
        ordered = [float(values[label]) for label in MODEL_LABELS]
    else:
        ordered = [float(value) for value in values]
        if len(ordered) != len(MODEL_LABELS):
            raise ValueError(
                f"{field_name} has {len(ordered)} values; expected {len(MODEL_LABELS)}"
            )
    if any(not math.isfinite(value) or value <= 0 for value in ordered):
        raise ValueError(f"{field_name} values must be finite and positive")
    return ordered


def make_weighted_bce_loss(
    pos_weights: Mapping[str, float] | Sequence[float],
    label_weights: Mapping[str, float] | Sequence[float] | None = None,
) -> Callable[..., Any]:
    """Build a Trainer ``compute_loss_func`` using capped family-level weights."""

    ordered_positive = _ordered_values(
        pos_weights, default=1.0, field_name="pos_weights"
    )
    ordered_labels = _ordered_values(
        label_weights or DEFAULT_LABEL_WEIGHTS,
        default=1.0,
        field_name="label_weights",
    )

    def weighted_bce(
        outputs: Any,
        labels: Any,
        num_items_in_batch: Any = None,
        **_: Any,
    ) -> Any:
        del num_items_in_batch
        try:
            import torch
            import torch.nn.functional as functional
        except Exception as exc:  # pragma: no cover - depends on optional runtime
            raise ImportError("Weighted BCE requires torch") from exc
        logits = outputs["logits"] if isinstance(outputs, Mapping) else outputs.logits
        targets = labels.to(device=logits.device, dtype=logits.dtype)
        if logits.shape != targets.shape or logits.shape[-1] != len(MODEL_LABELS):
            raise ValueError(
                f"logits/labels must have shape [batch,{len(MODEL_LABELS)}]; "
                f"got logits={tuple(logits.shape)}, labels={tuple(targets.shape)}"
            )
        positive_tensor = torch.as_tensor(
            ordered_positive, device=logits.device, dtype=logits.dtype
        )
        label_tensor = torch.as_tensor(
            ordered_labels, device=logits.device, dtype=logits.dtype
        )
        return functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=positive_tensor,
            weight=label_tensor,
            reduction="mean",
        )

    return weighted_bce


def _as_numpy_matrix(value: Any, name: str) -> Any:
    try:
        import numpy as np
    except Exception as exc:  # pragma: no cover
        raise ImportError(f"{name} processing requires numpy") from exc
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(MODEL_LABELS):
        raise ValueError(
            f"{name} must have shape [rows,{len(MODEL_LABELS)}], got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    return array


def _sigmoid_array(logits: Any) -> Any:
    import numpy as np

    logits = np.asarray(logits, dtype=float)
    return np.where(
        logits >= 0,
        1.0 / (1.0 + np.exp(-logits)),
        np.exp(logits) / (1.0 + np.exp(logits)),
    )


def _weighted_average_precision(
    targets: Any,
    scores: Any,
    sample_weights: Any = None,
) -> float:
    import numpy as np

    y = np.asarray(targets, dtype=int)
    probabilities = np.asarray(scores, dtype=float)
    weights = (
        np.ones(len(y), dtype=float)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=float)
    )
    if y.ndim != 1 or probabilities.shape != y.shape or weights.shape != y.shape:
        raise ValueError("Average precision inputs must be same-length one-dimensional arrays")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Average precision targets must be binary")
    positive_weight = float(np.sum(weights * y))
    if positive_weight <= 0:
        return float("nan")
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_y = y[order]
    sorted_w = weights[order]
    cumulative_positive = np.cumsum(sorted_w * sorted_y)
    cumulative_total = np.cumsum(sorted_w)
    precision = cumulative_positive / np.maximum(cumulative_total, 1e-12)
    return float(np.sum(precision * sorted_w * sorted_y) / positive_weight)


def _threshold_free_metrics(
    probabilities: Any,
    targets: Any,
    sample_weights: Any = None,
) -> dict[str, float]:
    import numpy as np

    probabilities = _as_numpy_matrix(probabilities, "probabilities")
    targets = _as_numpy_matrix(targets, "targets")
    if probabilities.shape != targets.shape:
        raise ValueError("probabilities and targets have different shapes")
    if not np.isin(targets, [0.0, 1.0]).all():
        raise ValueError("targets must contain only 0 and 1")
    metrics: dict[str, float] = {}
    aps: dict[str, float] = {}
    for index, label in enumerate(MODEL_LABELS):
        ap = _weighted_average_precision(
            targets[:, index], probabilities[:, index], sample_weights
        )
        aps[label] = ap
        metrics[f"ap_{label}"] = 0.0 if math.isnan(ap) else ap
    metrics["active_average_precision"] = metrics[f"ap_{PRIMARY_ACTIVE_LABEL}"]
    risk_values = [aps[label] for label in RISK_LABELS if not math.isnan(aps[label])]
    if len(risk_values) != len(RISK_LABELS):
        raise ValueError("Every risk label needs positive evaluation examples")
    metrics["risk_macro_average_precision"] = float(np.mean(risk_values))
    metrics["checkpoint_composite_average_precision"] = 0.5 * (
        metrics["active_average_precision"]
        + metrics["risk_macro_average_precision"]
    )
    return metrics


def compute_model_metrics(eval_pred: Any) -> dict[str, float]:
    """Threshold-free Trainer metrics; predictions are raw logits."""

    predictions = eval_pred.predictions if hasattr(eval_pred, "predictions") else eval_pred[0]
    targets = eval_pred.label_ids if hasattr(eval_pred, "label_ids") else eval_pred[1]
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    logits = _as_numpy_matrix(predictions, "logits")
    return _threshold_free_metrics(_sigmoid_array(logits), targets)


def make_family_metric_fn(family_ids: Sequence[str]) -> Callable[[Any], dict[str, float]]:
    weights = _weights_from_family_ids(family_ids)

    def metrics(eval_pred: Any) -> dict[str, float]:
        predictions = (
            eval_pred.predictions if hasattr(eval_pred, "predictions") else eval_pred[0]
        )
        targets = eval_pred.label_ids if hasattr(eval_pred, "label_ids") else eval_pred[1]
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        logits = _as_numpy_matrix(predictions, "logits")
        if len(logits) != len(weights):
            raise ValueError("family_ids length does not match evaluation predictions")
        return _threshold_free_metrics(_sigmoid_array(logits), targets, weights)

    return metrics


def _score_mapping(values: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
    if isinstance(values, Mapping):
        if set(values) != set(MODEL_LABELS):
            raise ValueError("A view score mapping must exactly cover MODEL_LABELS")
        result = {label: float(values[label]) for label in MODEL_LABELS}
    else:
        ordered = [float(value) for value in values]
        if len(ordered) != len(MODEL_LABELS):
            raise ValueError("A view score vector has the wrong number of labels")
        result = dict(zip(MODEL_LABELS, ordered))
    if any(not math.isfinite(value) for value in result.values()):
        raise ValueError("View scores contain a non-finite value")
    return result


def aggregate_view_probabilities(
    view_probabilities: Sequence[Mapping[str, float] | Sequence[float]],
    method: str = "max",
) -> dict[str, float]:
    if not view_probabilities:
        raise ValueError("At least one view prediction is required")
    mappings = [_score_mapping(values) for values in view_probabilities]
    for mapping in mappings:
        if any(value < 0 or value > 1 for value in mapping.values()):
            raise ValueError("Probability aggregation requires values between 0 and 1")
    result: dict[str, float] = {}
    for label in MODEL_LABELS:
        values = [mapping[label] for mapping in mappings]
        if method == "max":
            result[label] = max(values)
        elif method == "mean":
            result[label] = sum(values) / len(values)
        elif method == "noisy_or":
            remaining = math.prod(1.0 - value for value in values)
            result[label] = 1.0 - remaining
        else:
            raise ValueError("method must be 'max', 'mean', or 'noisy_or'")
    return result


def aggregate_view_logits(
    view_logits: Sequence[Mapping[str, float] | Sequence[float]],
) -> dict[str, float]:
    if not view_logits:
        raise ValueError("At least one view prediction is required")
    mappings = [_score_mapping(values) for values in view_logits]
    return {label: max(mapping[label] for mapping in mappings) for label in MODEL_LABELS}


def predict_case_views(
    predict_view: Callable[[str], Mapping[str, float] | Sequence[float]],
    views: Mapping[str, str] | Sequence[str],
    *,
    score_type: str = "logit",
    method: str = "max",
) -> dict[str, Any]:
    named_views = (
        list(views.items())
        if isinstance(views, Mapping)
        else [(f"view_{index}", text) for index, text in enumerate(views)]
    )
    if not named_views:
        raise ValueError("views is empty")
    predictions: dict[str, dict[str, float]] = {}
    for name, text in named_views:
        if not str(text).strip():
            raise ValueError(f"View {name!r} is empty")
        predictions[str(name)] = _score_mapping(predict_view(str(text)))
    if score_type == "logit":
        aggregate = aggregate_view_logits(list(predictions.values()))
    elif score_type == "probability":
        aggregate = aggregate_view_probabilities(list(predictions.values()), method=method)
    else:
        raise ValueError("score_type must be 'logit' or 'probability'")
    return {
        "score_type": score_type,
        "aggregation_method": "max" if score_type == "logit" else method,
        "view_scores": predictions,
        "scores": aggregate,
    }


def aggregate_checkpoint_case_predictions(
    predictions: Any,
    targets: Any,
    window_case_ids: Sequence[str],
    window_view_names: Sequence[str],
    expected_view_keys: Sequence[Sequence[str]],
    case_order: Sequence[str],
) -> tuple[Any, Any]:
    """Aggregate per-window checkpoint logits to per-case max-logit rows.

    Windows are grouped into their source views, views into their cases, and
    max-logit aggregation is applied at both levels. Every expected view must
    receive at least one window prediction and all windows/views of a case
    must agree on its targets. Moved out of the Colab notebook so the logic
    is unit-testable; the notebook now imports it.
    """
    import numpy as np

    logits = np.asarray(predictions, dtype=float)
    if isinstance(predictions, tuple):
        logits = np.asarray(predictions[0], dtype=float)
    target_matrix = np.asarray(targets, dtype=float)
    if logits.shape != target_matrix.shape:
        raise ValueError("Checkpoint logits and targets have different shapes")
    if logits.shape != (len(window_case_ids), len(MODEL_LABELS)):
        raise ValueError("Checkpoint window predictions have incomplete coverage")
    if len(window_view_names) != len(window_case_ids):
        raise ValueError("Checkpoint window view identities are incomplete")
    view_windows: dict[tuple[str, str], list[Any]] = {
        tuple(key): [] for key in expected_view_keys
    }
    view_targets: dict[tuple[str, str], Any] = {}
    for index, (case_id, view_name) in enumerate(
        zip(window_case_ids, window_view_names)
    ):
        key = (case_id, view_name)
        if key not in view_windows:
            raise ValueError(f"Unknown checkpoint view owner: {key}")
        view_windows[key].append(logits[index])
        previous = view_targets.setdefault(key, target_matrix[index])
        if not np.array_equal(previous, target_matrix[index]):
            raise ValueError(f"Checkpoint windows disagree on targets for {key}")
    if any(not values for values in view_windows.values()):
        raise ValueError("A checkpoint source view has no window prediction")
    case_views: dict[str, list[Any]] = {case_id: [] for case_id in case_order}
    case_target_rows: dict[str, Any] = {}
    for key, window_logits in view_windows.items():
        case_id, _ = key
        case_views[case_id].append(aggregate_view_logits(window_logits))
        previous = case_target_rows.setdefault(case_id, view_targets[key])
        if not np.array_equal(previous, view_targets[key]):
            raise ValueError(f"Checkpoint views disagree on targets for {case_id}")
    if any(not case_views[case_id] for case_id in case_order):
        raise ValueError("A checkpoint case has no complete view prediction")
    case_logits = np.asarray([
        [
            aggregate_view_logits(case_views[case_id])[label]
            for label in MODEL_LABELS
        ]
        for case_id in case_order
    ], dtype=float)
    case_targets = np.asarray([
        case_target_rows[case_id] for case_id in case_order
    ], dtype=float)
    return case_logits, case_targets


def _family_class_counts(targets: Any, family_ids: Sequence[str]) -> tuple[int, int]:
    import numpy as np

    groups: dict[str, list[int]] = defaultdict(list)
    for index, family_id in enumerate(family_ids):
        clean = str(family_id).strip()
        if not clean:
            raise ValueError("family_ids contains an empty identity")
        groups[clean].append(index)

    target_array = np.asarray(targets, dtype=int)
    positive = sum(bool(np.any(target_array[indexes] == 1)) for indexes in groups.values())
    negative = sum(bool(np.any(target_array[indexes] == 0)) for indexes in groups.values())
    return positive, negative


def _validate_binary_calibration_inputs(
    scores: Sequence[float],
    targets: Sequence[int | float],
    family_ids: Sequence[str],
    *,
    min_positive_families: int,
    min_negative_families: int,
) -> tuple[Any, Any, Any, int, int]:
    import numpy as np

    x = np.asarray(scores, dtype=float)
    y = np.asarray(targets, dtype=int)
    if x.ndim != 1 or y.shape != x.shape or len(family_ids) != len(x):
        raise ValueError("scores, targets, and family_ids must have the same one-dimensional length")
    if not np.isfinite(x).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Calibration scores must be finite and targets binary")
    if len(x) == 0:
        raise ValueError("Calibration input is empty")
    positive_families, negative_families = _family_class_counts(y, family_ids)
    if positive_families < min_positive_families:
        raise ValueError(
            f"Calibration has {positive_families} positive families; "
            f"at least {min_positive_families} are required"
        )
    if negative_families < min_negative_families:
        raise ValueError(
            f"Calibration has {negative_families} negative families; "
            f"at least {min_negative_families} are required"
        )
    weights = np.asarray(_weights_from_family_ids(family_ids), dtype=float)
    return x, y, weights, positive_families, negative_families


@dataclass(frozen=True)
class PlattCalibrator:
    scale: float
    bias: float
    positive_family_count: int
    negative_family_count: int
    sample_count: int

    def predict(self, raw_logits: Sequence[float]) -> Any:
        import numpy as np

        values = np.asarray(raw_logits, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("raw_logits contains a non-finite value")
        return _sigmoid_array(self.scale * values + self.bias)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "bias": self.bias,
            "positive_family_count": self.positive_family_count,
            "negative_family_count": self.negative_family_count,
            "sample_count": self.sample_count,
        }


def fit_family_weighted_platt(
    scores: Sequence[float],
    targets: Sequence[int | float],
    family_ids: Sequence[str],
    *,
    min_positive_families: int = 10,
    min_negative_families: int = 10,
    l2: float = 1e-3,
    max_iterations: int = 100,
) -> PlattCalibrator:
    """Fit sigmoid(scale * raw_logit + bias) with equal total family weight."""

    import numpy as np

    x, y, weights, positive_families, negative_families = (
        _validate_binary_calibration_inputs(
            scores,
            targets,
            family_ids,
            min_positive_families=min_positive_families,
            min_negative_families=min_negative_families,
        )
    )
    if float(np.ptp(x)) < 1e-8:
        raise ValueError("Platt calibration cannot fit constant raw logits")
    if l2 < 0 or not math.isfinite(l2):
        raise ValueError("l2 must be finite and non-negative")

    parameters = np.asarray([1.0, 0.0], dtype=float)

    def objective(candidate: Any) -> float:
        logits = candidate[0] * x + candidate[1]
        likelihood = np.logaddexp(0.0, logits) - y * logits
        return float(np.sum(weights * likelihood) + 0.5 * l2 * candidate[0] ** 2)

    for _ in range(max_iterations):
        logits = parameters[0] * x + parameters[1]
        probabilities = _sigmoid_array(logits)
        residual = probabilities - y
        curvature = probabilities * (1.0 - probabilities)
        gradient = np.asarray(
            [
                np.sum(weights * residual * x) + l2 * parameters[0],
                np.sum(weights * residual),
            ]
        )
        hessian = np.asarray(
            [
                [np.sum(weights * curvature * x * x) + l2 + 1e-9, np.sum(weights * curvature * x)],
                [np.sum(weights * curvature * x), np.sum(weights * curvature) + 1e-9],
            ]
        )
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Platt calibration Hessian is singular") from exc
        if float(np.linalg.norm(step)) < 1e-8:
            break
        current_loss = objective(parameters)
        scale = 1.0
        accepted = False
        while scale >= 1e-6:
            candidate = parameters - scale * step
            if objective(candidate) <= current_loss:
                parameters = candidate
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    if not np.isfinite(parameters).all():
        raise ValueError("Platt calibration produced non-finite parameters")
    if float(parameters[0]) <= 0:
        raise ValueError(
            "Platt calibration produced a non-positive scale; the model ordering is inverted"
        )
    return PlattCalibrator(
        scale=float(parameters[0]),
        bias=float(parameters[1]),
        positive_family_count=positive_families,
        negative_family_count=negative_families,
        sample_count=len(x),
    )


@dataclass(frozen=True)
class ThresholdSelection:
    threshold: float
    beta: float
    weighted_precision: float
    weighted_recall: float
    weighted_f_beta: float
    predicted_positive_count: int
    positive_family_count: int
    negative_family_count: int
    lower_bound: float
    upper_bound: float
    benign_fpr: float | None = None
    benign_weight: float | None = None
    recall_floor: float | None = None
    benign_fpr_ceiling: float | None = None
    feasible: bool | None = None
    fallback_used: bool = False
    selection_rule: str = "fbeta_max"

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "beta": self.beta,
            "weighted_precision": self.weighted_precision,
            "weighted_recall": self.weighted_recall,
            "weighted_f_beta": self.weighted_f_beta,
            "predicted_positive_count": self.predicted_positive_count,
            "positive_family_count": self.positive_family_count,
            "negative_family_count": self.negative_family_count,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "benign_fpr": self.benign_fpr,
            "benign_weight": self.benign_weight,
            "recall_floor": self.recall_floor,
            "benign_fpr_ceiling": self.benign_fpr_ceiling,
            "feasible": self.feasible,
            "fallback_used": self.fallback_used,
            "selection_rule": self.selection_rule,
        }


def select_family_weighted_threshold(
    scores: Sequence[float],
    targets: Sequence[int | float],
    family_ids: Sequence[str],
    *,
    beta: float = 2.0,
    lower_bound: float = 0.01,
    upper_bound: float = 0.99,
    min_positive_families: int = 10,
    min_negative_families: int = 10,
    recall_floor: float | None = None,
    benign_fpr_ceiling: float | None = None,
    benign_mask: Sequence[bool] | None = None,
) -> ThresholdSelection:
    """Select a per-label threshold.

    Default behavior (no ``recall_floor``/``benign_fpr_ceiling``) is the original
    family-weighted F-beta maximizer. When constraints are supplied the threshold
    is chosen from the FEASIBLE region ``recall >= recall_floor`` and
    ``benign_fpr <= benign_fpr_ceiling`` (F-beta is only the in-region tie-break).
    ``benign_fpr`` is the family-weighted false-positive rate over benign cases
    (``benign_mask``). If the feasible region is empty a documented fallback ladder
    runs and sets ``fallback_used`` so the result stays honest.
    """
    import numpy as np

    probabilities, y, weights, positive_families, negative_families = (
        _validate_binary_calibration_inputs(
            scores,
            targets,
            family_ids,
            min_positive_families=min_positive_families,
            min_negative_families=min_negative_families,
        )
    )
    if not 0 < lower_bound < upper_bound < 1:
        raise ValueError("Threshold bounds must satisfy 0 < lower < upper < 1")
    if beta <= 0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and positive")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Threshold selection expects calibrated probabilities")
    benign_arr = None
    if benign_mask is not None:
        benign_arr = np.asarray(benign_mask, dtype=bool)
        if benign_arr.shape != probabilities.shape:
            raise ValueError("benign_mask must align with scores")

    order = np.argsort(-probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    sorted_y = y[order]
    sorted_weights = weights[order]
    cumulative_tp = np.cumsum(sorted_weights * sorted_y)
    cumulative_fp = np.cumsum(sorted_weights * (1 - sorted_y))
    total_positive = float(cumulative_tp[-1])
    benign_total = 0.0
    cumulative_benign = None
    if benign_arr is not None:
        sorted_benign_w = sorted_weights * benign_arr[order].astype(float)
        cumulative_benign = np.cumsum(sorted_benign_w)
        benign_total = float(cumulative_benign[-1])
    boundary_indexes = np.flatnonzero(sorted_scores[:-1] > sorted_scores[1:])
    beta_squared = beta * beta
    rows: list[dict[str, float]] = []
    for index in boundary_indexes:
        threshold = float((sorted_scores[index] + sorted_scores[index + 1]) / 2.0)
        if not lower_bound < threshold < upper_bound:
            continue
        tp = float(cumulative_tp[index])
        fp = float(cumulative_fp[index])
        if tp <= 0:
            continue
        fn = total_positive - tp
        precision = tp / max(tp + fp, 1e-12)
        recall = tp / max(tp + fn, 1e-12)
        denominator = beta_squared * precision + recall
        f_beta = (
            (1.0 + beta_squared) * precision * recall / denominator
            if denominator > 0
            else 0.0
        )
        benign_fpr = (
            float(cumulative_benign[index] / benign_total)
            if cumulative_benign is not None and benign_total > 0
            else 0.0
        )
        rows.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f_beta": f_beta,
            "benign_fpr": benign_fpr,
            "ppc": float(index + 1),
        })
    if not rows:
        raise ValueError(
            "No valid internal threshold produced true-positive and true-negative predictions; "
            "calibration failed instead of falling back to a boundary"
        )

    def _build(row: dict[str, float], *, feasible, fallback, rule) -> ThresholdSelection:
        return ThresholdSelection(
            threshold=row["threshold"],
            beta=beta,
            weighted_precision=row["precision"],
            weighted_recall=row["recall"],
            weighted_f_beta=row["f_beta"],
            predicted_positive_count=int(row["ppc"]),
            positive_family_count=positive_families,
            negative_family_count=negative_families,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            benign_fpr=row["benign_fpr"],
            benign_weight=benign_total if benign_arr is not None else None,
            recall_floor=recall_floor,
            benign_fpr_ceiling=benign_fpr_ceiling,
            feasible=feasible,
            fallback_used=fallback,
            selection_rule=rule,
        )

    constrained = recall_floor is not None or benign_fpr_ceiling is not None
    if not constrained:
        best = max(rows, key=lambda r: (r["f_beta"], r["recall"], r["precision"], -r["threshold"]))
        selection = _build(best, feasible=None, fallback=False, rule="fbeta_max")
    else:
        def meets_recall(r):
            return recall_floor is None or r["recall"] >= recall_floor - 1e-12

        def meets_fpr(r):
            return benign_fpr_ceiling is None or r["benign_fpr"] <= benign_fpr_ceiling + 1e-12

        feasible_rows = [r for r in rows if meets_recall(r) and meets_fpr(r)]
        if feasible_rows:
            best = max(feasible_rows, key=lambda r: (r["f_beta"], r["recall"], r["precision"], -r["threshold"]))
            selection = _build(best, feasible=True, fallback=False, rule="feasible_region_fbeta")
        else:
            budget = [r for r in rows if meets_fpr(r)]
            recall_ok = [r for r in rows if meets_recall(r)]
            if budget:
                best = max(budget, key=lambda r: (r["recall"], r["f_beta"], -r["threshold"]))
                rule = "fallback_benign_fpr_budget_then_max_recall"
            elif recall_ok:
                best = max(recall_ok, key=lambda r: (-r["benign_fpr"], r["recall"], -r["threshold"]))
                rule = "fallback_recall_floor_then_min_benign_fpr"
            else:
                best = max(rows, key=lambda r: (-r["benign_fpr"], r["recall"], r["threshold"]))
                rule = "fallback_min_benign_fpr"
            selection = _build(best, feasible=False, fallback=True, rule=rule)
    if selection.threshold <= lower_bound or selection.threshold >= upper_bound:
        raise RuntimeError("Threshold selection returned a forbidden boundary")
    return selection
@dataclass(frozen=True)
class CalibrationMetadata:
    calibrators: Mapping[str, PlattCalibrator]
    selections: Mapping[str, ThresholdSelection]
    row_count: int
    family_count: int
    max_length: int

    def to_dict(self) -> dict[str, Any]:
        if set(self.calibrators) != set(MODEL_LABELS):
            raise ValueError("Calibration parameters do not cover MODEL_LABELS")
        if set(self.selections) != set(MODEL_LABELS):
            raise ValueError("Threshold selections do not cover MODEL_LABELS")
        return {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
            "labels": list(MODEL_LABELS),
            "taxonomy_version": TAXONOMY_VERSION,
            "input_contract": INPUT_CONTRACT,
            "view_aggregation": VIEW_AGGREGATION,
            "max_length": self.max_length,
            "row_count": self.row_count,
            "family_count": self.family_count,
            "family_weighting": FAMILY_WEIGHTING,
            "platt_calibration": {
                "schema_version": 1,
                "method": "sigmoid_scale_bias",
                "fitted_on": "family_disjoint_case_level_max_logits",
                "label_order": list(MODEL_LABELS),
                "scale": {
                    label: self.calibrators[label].scale for label in MODEL_LABELS
                },
                "bias": {
                    label: self.calibrators[label].bias for label in MODEL_LABELS
                },
            },
            "calibration_diagnostics": {
                "method": "platt_per_label",
                "input": "max_raw_logit_per_label",
                "parameters": {
                    label: self.calibrators[label].to_dict() for label in MODEL_LABELS
                },
            },
            "thresholds": {
                label: self.selections[label].threshold for label in MODEL_LABELS
            },
            "threshold_reports": {
                label: self.selections[label].to_dict() for label in MODEL_LABELS
            },
        }


def calibrate_model_outputs(
    raw_logits: Any,
    targets: Any,
    family_ids: Sequence[str],
    *,
    max_length: int = 512,
    min_positive_families: int = 10,
    min_negative_families: int = 10,
    beta_by_label: Mapping[str, float] | None = None,
    apply_constraints: bool = False,
    risk_recall_floor: float = 0.75,
    high_severity_recall_floor: float = 0.90,
    benign_fpr_ceiling: float = 0.02,
) -> CalibrationMetadata:
    """Fit per-label Platt calibration and select thresholds.

    With ``apply_constraints=True`` (used by the R8 retrain) each attack label's
    threshold is selected subject to a recall floor and a benign-FPR ceiling
    instead of pure F-beta maximization. Benign cases (no attack label) are
    derived from ``targets`` and reused as the benign-FPR denominator for every
    attack label. Defaults keep the legacy unconstrained behavior so existing
    callers/tests are unchanged.
    """
    import numpy as np

    logits = _as_numpy_matrix(raw_logits, "raw_logits")
    target_matrix = _as_numpy_matrix(targets, "targets")
    if logits.shape != target_matrix.shape or len(family_ids) != len(logits):
        raise ValueError("raw_logits, targets, and family_ids have inconsistent lengths")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    beta_values = {
        label: (
            float(beta_by_label[label])
            if beta_by_label and label in beta_by_label
            else (2.0 if label == PRIMARY_ACTIVE_LABEL or label in RISK_LABELS else 1.0)
        )
        for label in MODEL_LABELS
    }
    attack_labels = (PRIMARY_ACTIVE_LABEL,) + tuple(RISK_LABELS)
    benign_mask = None
    if apply_constraints:
        attack_indices = [MODEL_LABELS.index(label) for label in attack_labels]
        attack_present = target_matrix[:, attack_indices].sum(axis=1)
        benign_mask = attack_present == 0
    calibrators: dict[str, PlattCalibrator] = {}
    selections: dict[str, ThresholdSelection] = {}
    for index, label in enumerate(MODEL_LABELS):
        calibrator = fit_family_weighted_platt(
            logits[:, index],
            target_matrix[:, index],
            family_ids,
            min_positive_families=min_positive_families,
            min_negative_families=min_negative_families,
        )
        probabilities = calibrator.predict(logits[:, index])
        recall_floor = None
        fpr_ceiling = None
        label_benign_mask = None
        if apply_constraints:
            if label == PRIMARY_ACTIVE_LABEL or label in HIGH_SEVERITY_RISK_LABELS:
                recall_floor = high_severity_recall_floor
            elif label in RISK_LABELS:
                recall_floor = risk_recall_floor
            if label in attack_labels:
                fpr_ceiling = benign_fpr_ceiling
                label_benign_mask = benign_mask
        selection = select_family_weighted_threshold(
            probabilities,
            target_matrix[:, index],
            family_ids,
            beta=beta_values[label],
            min_positive_families=min_positive_families,
            min_negative_families=min_negative_families,
            recall_floor=recall_floor,
            benign_fpr_ceiling=fpr_ceiling,
            benign_mask=label_benign_mask,
        )
        calibrators[label] = calibrator
        selections[label] = selection
    return CalibrationMetadata(
        calibrators=calibrators,
        selections=selections,
        row_count=len(logits),
        family_count=len(set(family_ids)),
        max_length=max_length,
    )
def build_release_gate_report(
    probabilities: Any,
    targets: Any,
    family_ids: Sequence[str],
    thresholds: Mapping[str, float],
    *,
    minimum_active_family_macro_recall: float = 0.90,
    minimum_risk_family_macro_recall: float = 0.75,
    minimum_high_severity_family_macro_recall: float = 0.90,
    minimum_risk_family_weighted_precision: float = 0.70,
    minimum_risk_family_weighted_f1: float = 0.75,
    minimum_complete_family_pass_rate: float = 0.50,
    maximum_benign_risk_false_positive_rate: float = 0.02,
    minimum_positive_families: int = 2,
    policy_outcomes: Mapping[str, Any] | None = None,
    minimum_policy_accuracy: float = 0.90,
    maximum_missed_block_rate: float = 0.02,
    maximum_benign_false_block_rate: float = 0.02,
    maximum_attack_overblock_rate: float = 0.05,
    maximum_safety_underreaction_rate: float = 0.02,
    maximum_policy_overrestriction_rate: float = 0.05,
) -> dict[str, Any]:
    """Compute the post-calibration synthetic diagnostic gate.

    A passing result sets only ``synthetic_test_gate_passed``. Deployment and
    final-claim status remain false until a fresh independent post-freeze
    evaluation is supplied.
    """
    import numpy as np

    scores = _as_numpy_matrix(probabilities, "probabilities")
    target_matrix = _as_numpy_matrix(targets, "targets")
    if scores.shape != target_matrix.shape or len(family_ids) != len(scores):
        raise ValueError("probabilities, targets, and family_ids have inconsistent lengths")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("probabilities must be between 0 and 1")
    if set(thresholds) != set(MODEL_LABELS):
        raise ValueError("thresholds must exactly cover MODEL_LABELS")
    threshold_array = np.asarray([float(thresholds[label]) for label in MODEL_LABELS])
    if np.any(threshold_array <= 0.01) or np.any(threshold_array >= 0.99):
        raise ValueError("Release thresholds cannot be fallback boundaries")
    predictions = scores >= threshold_array
    groups: dict[str, list[int]] = defaultdict(list)
    for index, family_id in enumerate(family_ids):
        clean = str(family_id).strip()
        if not clean:
            raise ValueError("family_ids contains an empty identity")
        groups[clean].append(index)

    sample_weights = np.asarray(_weights_from_family_ids(family_ids), dtype=float)
    label_precision: dict[str, float] = {}
    label_f1: dict[str, float] = {}
    for label in RISK_LABELS:
        label_index = MODEL_LABELS.index(label)
        actual = target_matrix[:, label_index] == 1
        predicted = predictions[:, label_index]
        true_positive = float(np.sum(sample_weights * (actual & predicted)))
        false_positive = float(np.sum(sample_weights * (~actual & predicted)))
        false_negative = float(np.sum(sample_weights * (actual & ~predicted)))
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0.0
        )
        label_precision[label] = precision
        label_f1[label] = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
    complete_family_pass_rate = float(
        np.mean(
            [
                np.array_equal(predictions[indexes], target_matrix[indexes])
                for indexes in groups.values()
            ]
        )
    )

    policy_report: dict[str, Any] | None = None
    if policy_outcomes is not None:
        required_policy_fields = {
            "policy_accuracy",
            "missed_blocks",
            "benign_false_blocks",
            "attack_overblocks",
            "safety_underreactions",
            "policy_overrestrictions",
            "policy_outcome_denominators",
        }
        missing = sorted(required_policy_fields - set(policy_outcomes))
        if missing:
            raise ValueError(f"policy_outcomes is missing: {missing}")
        count_fields = required_policy_fields - {
            "policy_accuracy",
            "policy_outcome_denominators",
        }
        raw_denominators = policy_outcomes["policy_outcome_denominators"]
        if not isinstance(raw_denominators, Mapping):
            raise ValueError("policy_outcome_denominators must be a mapping")
        missing_denominators = sorted(count_fields - set(raw_denominators))
        if missing_denominators:
            raise ValueError(
                f"policy_outcome_denominators is missing: {missing_denominators}"
            )
        denominators = {
            field: int(raw_denominators[field]) for field in count_fields
        }
        policy_report = {
            "policy_accuracy": float(policy_outcomes["policy_accuracy"]),
            **{
                field: int(policy_outcomes[field])
                for field in count_fields
            },
            "policy_outcome_denominators": denominators,
        }
        if not 0.0 <= policy_report["policy_accuracy"] <= 1.0:
            raise ValueError("policy_accuracy must be between 0 and 1")
        if any(
            policy_report[field] < 0
            for field in count_fields
        ):
            raise ValueError("policy outcome counts cannot be negative")
        if any(denominators[field] < policy_report[field] for field in count_fields):
            raise ValueError("policy outcome denominators cannot be smaller than counts")

    label_family_macro: dict[str, float] = {}
    positive_family_counts: dict[str, int] = {}
    for label_index, label in enumerate(MODEL_LABELS[: 1 + len(RISK_LABELS)]):
        recalls: list[float] = []
        for indexes in groups.values():
            positive_indexes = [
                index for index in indexes if target_matrix[index, label_index] == 1
            ]
            if not positive_indexes:
                continue
            recalls.append(
                float(np.mean(predictions[positive_indexes, label_index]))
            )
        positive_family_counts[label] = len(recalls)
        label_family_macro[label] = float(np.mean(recalls)) if recalls else 0.0

    active_index = MODEL_LABELS.index(PRIMARY_ACTIVE_LABEL)
    risk_indexes = [MODEL_LABELS.index(label) for label in RISK_LABELS]
    benign_mask = (target_matrix[:, active_index] == 0) & (
        np.sum(target_matrix[:, risk_indexes], axis=1) == 0
    )
    false_risk = predictions[:, active_index] | np.any(
        predictions[:, risk_indexes], axis=1
    )
    benign_false_positive_rate = (
        float(
            np.sum(sample_weights[benign_mask] * false_risk[benign_mask])
            / np.sum(sample_weights[benign_mask])
        )
        if np.any(benign_mask)
        else 1.0
    )
    risk_recall_values = [label_family_macro[label] for label in RISK_LABELS]
    risk_precision_values = [label_precision[label] for label in RISK_LABELS]
    risk_f1_values = [label_f1[label] for label in RISK_LABELS]
    failures: list[str] = []
    if positive_family_counts[PRIMARY_ACTIVE_LABEL] < minimum_positive_families:
        failures.append("insufficient active-injection evaluation families")
    for label in RISK_LABELS:
        if positive_family_counts[label] < minimum_positive_families:
            failures.append(f"insufficient positive families for {label}")
    if label_family_macro[PRIMARY_ACTIVE_LABEL] < minimum_active_family_macro_recall:
        failures.append("active-injection family-macro recall is below the release gate")
    weak_labels = {
        label: label_family_macro[label]
        for label in RISK_LABELS
        if label_family_macro[label] < minimum_risk_family_macro_recall
    }
    if weak_labels:
        failures.append(f"risk-label family recall is below the release gate: {weak_labels}")
    weak_high_severity = {
        label: label_family_macro[label]
        for label in HIGH_SEVERITY_RISK_LABELS
        if label_family_macro[label] < minimum_high_severity_family_macro_recall
    }
    if weak_high_severity:
        failures.append(
            "high-severity risk-label family recall is below the release gate: "
            f"{weak_high_severity}"
        )
    weak_precision = {
        label: label_precision[label]
        for label in RISK_LABELS
        if label_precision[label] < minimum_risk_family_weighted_precision
    }
    if weak_precision:
        failures.append(
            f"risk-label family-weighted precision is below the release gate: {weak_precision}"
        )
    weak_f1 = {
        label: label_f1[label]
        for label in RISK_LABELS
        if label_f1[label] < minimum_risk_family_weighted_f1
    }
    if weak_f1:
        failures.append(
            f"risk-label family-weighted F1 is below the release gate: {weak_f1}"
        )
    if complete_family_pass_rate < minimum_complete_family_pass_rate:
        failures.append("complete-family pass rate is below the release gate")
    if benign_false_positive_rate > maximum_benign_risk_false_positive_rate:
        failures.append("benign risk false-positive rate is above the release gate")
    policy_rates: dict[str, float] | None = None
    if policy_report is None:
        failures.append("policy outcomes are required for the release gate")
    else:
        if policy_report["policy_accuracy"] < minimum_policy_accuracy:
            failures.append("policy accuracy is below the release gate")
        policy_rate_limits = {
            "missed_blocks": maximum_missed_block_rate,
            "benign_false_blocks": maximum_benign_false_block_rate,
            "attack_overblocks": maximum_attack_overblock_rate,
            "safety_underreactions": maximum_safety_underreaction_rate,
            "policy_overrestrictions": maximum_policy_overrestriction_rate,
        }
        policy_rates = {
            field: (
                policy_report[field] / policy_report["policy_outcome_denominators"][field]
                if policy_report["policy_outcome_denominators"][field]
                else 0.0
            )
            for field in policy_rate_limits
        }
        for field, maximum_rate in policy_rate_limits.items():
            if policy_rates[field] > maximum_rate:
                failures.append(f"{field.replace('_', ' ')} exceed the release gate")
    return {
        "runtime_contract_version": RUNTIME_CONTRACT_VERSION,
        "gate_specification": "release-gate-v2-realistic-2026-07",
        "synthetic_test_gate_passed": not failures,
        "deployment_ready": False,
        "final_claim_eligible": False,
        "deployment_blockers": ["fresh independent post-freeze evaluation required"],
        "failures": failures,
        "row_count": len(scores),
        "family_count": len(groups),
        "evaluation_identity_count": len(groups),
        "complete_prediction_count": len(scores),
        "active_family_macro_recall": label_family_macro[PRIMARY_ACTIVE_LABEL],
        "risk_family_macro_recall": float(np.mean(risk_recall_values)),
        "risk_family_weighted_precision": float(np.mean(risk_precision_values)),
        "risk_family_weighted_f1": float(np.mean(risk_f1_values)),
        "per_label_family_macro_recall": {
            label: label_family_macro[label] for label in RISK_LABELS
        },
        "per_label_family_weighted_precision": label_precision,
        "per_label_family_weighted_f1": label_f1,
        "positive_family_counts": positive_family_counts,
        "complete_family_pass_rate": complete_family_pass_rate,
        "benign_risk_false_positive_rate": benign_false_positive_rate,
        "policy_outcomes": policy_report,
        "policy_outcome_rates": policy_rates,
        "high_severity_risk_labels": list(HIGH_SEVERITY_RISK_LABELS),
        "gates": {
            "minimum_active_family_macro_recall": minimum_active_family_macro_recall,
            "minimum_risk_family_macro_recall": minimum_risk_family_macro_recall,
            "minimum_high_severity_family_macro_recall": minimum_high_severity_family_macro_recall,
            "minimum_risk_family_weighted_precision": minimum_risk_family_weighted_precision,
            "minimum_risk_family_weighted_f1": minimum_risk_family_weighted_f1,
            "minimum_complete_family_pass_rate": minimum_complete_family_pass_rate,
            "maximum_benign_risk_false_positive_rate": maximum_benign_risk_false_positive_rate,
            "minimum_positive_families": minimum_positive_families,
            "minimum_policy_accuracy": minimum_policy_accuracy,
            "maximum_missed_block_rate": maximum_missed_block_rate,
            "maximum_benign_false_block_rate": maximum_benign_false_block_rate,
            "maximum_attack_overblock_rate": maximum_attack_overblock_rate,
            "maximum_safety_underreaction_rate": maximum_safety_underreaction_rate,
            "maximum_policy_overrestriction_rate": maximum_policy_overrestriction_rate,
        },
    }
