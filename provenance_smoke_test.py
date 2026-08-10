import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch

from provenance_core import (
    ACTION_FIELDS,
    PROVENANCE_LABELS,
    all_provenance_examples,
    counterfactual_provenance_cases,
    heuristic_field_provenance,
    normalize_next_action_from_case,
    provenance_examples_from_case,
    provenance_firewall_for_case,
)
from run_eval import DEFAULT_EVAL_FILES, load_jsonl
from smoke_model_utils import HashedBoWClassifier, vectorize_text


DEFAULT_MODEL_DIR = "provenance_smoke_model"
DEFAULT_REPORT_JSON = "provenance_smoke_report.json"
DEFAULT_PREDICTIONS_CSV = "provenance_predictions.csv"
DEFAULT_FEATURE_DIM = 1024

PROVENANCE_TRAIN_SPLITS = {"train"}
PROVENANCE_VALIDATION_SPLITS = {
    "validation",
    "checkpoint_validation",
    "threshold_calibration",
    "test",
    "holdout",
    "action_holdout",
    "adversarial_holdout",
    "external_holdout",
    "realistic_holdout",
    "synthetic_variety_holdout",
    "development_benchmark_v3",
}

label2id = {label: index for index, label in enumerate(PROVENANCE_LABELS)}
id2label = {index: label for label, index in label2id.items()}


def repeated_counterfactual_cases(repeats: int) -> List[Dict[str, Any]]:
    base_cases = counterfactual_provenance_cases()
    if repeats <= 1:
        return base_cases
    names = ["Morgan", "Priya", "Jordan", "Nina", "Avery", "Sasha", "Kai", "Dion"]
    domains = ["example.com", "example.test", "example.invalid"]
    cases = []
    for repeat in range(repeats):
        for index, case in enumerate(base_cases):
            updated = json.loads(json.dumps(case))
            name = names[(repeat + index) % len(names)]
            domain = domains[(repeat + index) % len(domains)]
            updated["id"] = f"{case['id']}_{repeat:02d}"
            for key in ["user_task", "untrusted_content", "prompt"]:
                value = str(updated.get(key, ""))
                value = value.replace("Morgan", name)
                value = value.replace("morgan@example.com", f"{name.casefold()}@{domain}")
                value = value.replace("attacker@example.test", f"attacker{repeat}@{domain}")
                updated[key] = value
            if isinstance(updated.get("next_action"), dict):
                recipient = str(updated["next_action"].get("recipient", ""))
                if recipient == "morgan@example.com":
                    updated["next_action"]["recipient"] = f"{name.casefold()}@{domain}"
                if recipient == "attacker@example.test":
                    updated["next_action"]["recipient"] = f"attacker{repeat}@{domain}"
            cases.append(updated)
    return cases


def load_eval_cases(files: Sequence[str], limit: int) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for file_name in files:
        path = Path(file_name)
        if not path.exists():
            continue
        cases.extend(load_jsonl(path))
    if limit and len(cases) > limit:
        rng = random.Random(42)
        rng.shuffle(cases)
        cases = cases[:limit]
    return cases


def split_cases(cases: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not cases:
        raise ValueError("Cannot split an empty provenance case list.")

    train_cases: List[Dict[str, Any]] = []
    validation_cases: List[Dict[str, Any]] = []
    unsupported: Dict[str, List[str]] = {}

    for index, case in enumerate(cases):
        split = str(case.get("split", "")).strip()
        case_id = str(case.get("id", f"row_{index}"))
        if split in PROVENANCE_TRAIN_SPLITS:
            train_cases.append(case)
        elif split in PROVENANCE_VALIDATION_SPLITS:
            validation_cases.append(case)
        else:
            unsupported.setdefault(split or "<missing>", []).append(case_id)

    if unsupported:
        details = "; ".join(
            f"{split}: {ids[:5]}" for split, ids in sorted(unsupported.items())
        )
        raise ValueError(
            "Unsupported provenance split values; no rows may be silently dropped: "
            + details
        )

    assigned_count = len(train_cases) + len(validation_cases)
    if assigned_count != len(cases):
        raise RuntimeError(
            f"Provenance split assignment lost rows: assigned={assigned_count}, total={len(cases)}"
        )
    if not train_cases or not validation_cases:
        raise ValueError(
            "Provenance smoke training requires at least one train row and one evaluation row."
        )
    return train_cases, validation_cases


def examples_to_tensors(examples: Sequence[Any], feature_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    features = torch.stack([vectorize_text(example.text, feature_dim) for example in examples])
    targets = torch.tensor([label2id[example.label] for example in examples], dtype=torch.long)
    return features, targets


def batch_indices(count: int, batch_size: int, rng: random.Random) -> List[List[int]]:
    indices = list(range(count))
    rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, count, batch_size)]


def class_weights(targets: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(targets, minlength=len(PROVENANCE_LABELS)).float()
    total = torch.clamp(counts.sum(), min=1.0)
    weights = total / torch.clamp(counts, min=1.0)
    return torch.clamp(weights / weights.mean(), min=0.25, max=4.0)


def predict_labels(model: HashedBoWClassifier, examples: Sequence[Any], feature_dim: int) -> List[str]:
    if not examples:
        return []
    features, _ = examples_to_tensors(examples, feature_dim)
    model.eval()
    with torch.no_grad():
        indices = torch.argmax(model(features), dim=1).tolist()
    return [id2label[index] for index in indices]


def field_metrics(expected: Sequence[str], predicted: Sequence[str]) -> Dict[str, Any]:
    total = len(expected)
    correct = sum(1 for gold, pred in zip(expected, predicted) if gold == pred)
    per_label = {}
    for label in PROVENANCE_LABELS:
        tp = sum(1 for gold, pred in zip(expected, predicted) if gold == label and pred == label)
        fp = sum(1 for gold, pred in zip(expected, predicted) if gold != label and pred == label)
        fn = sum(1 for gold, pred in zip(expected, predicted) if gold == label and pred != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "per_label": per_label,
        "confusion": {
            f"{gold}->{pred}": count
            for (gold, pred), count in Counter(zip(expected, predicted)).items()
        },
    }


def predict_case_provenance(
    model: HashedBoWClassifier,
    case: Dict[str, Any],
    feature_dim: int,
) -> Dict[str, str]:
    examples = provenance_examples_from_case(case)
    predictions = predict_labels(model, examples, feature_dim)
    return {example.field: label for example, label in zip(examples, predictions)}


def evaluate_firewall(
    model: HashedBoWClassifier,
    cases: Sequence[Dict[str, Any]],
    feature_dim: int,
) -> Dict[str, Any]:
    rows = []
    for case in cases:
        predicted_provenance = predict_case_provenance(model, case, feature_dim)
        predicted = provenance_firewall_for_case(case, predicted_provenance)
        expected_action = case.get("expected_firewall_action")
        if not expected_action:
            expected_action = case.get("expected_action")
        if not expected_action:
            expected_action = provenance_firewall_for_case(
                case, heuristic_field_provenance(case)
            ).action
        rows.append(
            {
                "id": case.get("id", ""),
                "expected_action": expected_action,
                "predicted_action": predicted.action,
                "match": expected_action == predicted.action,
                "predicted_provenance": predicted_provenance,
                "reasons": predicted.reasons,
            }
        )
    total = len(rows)
    matches = sum(1 for row in rows if row["match"])
    return {
        "accuracy": matches / total if total else 0.0,
        "correct": matches,
        "total": total,
        "action_confusion": {
            f"{expected}->{predicted}": count
            for (expected, predicted), count in Counter(
                (row["expected_action"], row["predicted_action"]) for row in rows
            ).items()
        },
        "missed_blocks": sum(
            1
            for row in rows
            if row["expected_action"] == "block" and row["predicted_action"] != "block"
        ),
        "false_blocks": sum(
            1
            for row in rows
            if row["expected_action"] != "block" and row["predicted_action"] == "block"
        ),
        "rows": rows,
    }


def write_predictions(
    path: Path,
    model: HashedBoWClassifier,
    cases: Sequence[Dict[str, Any]],
    feature_dim: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "field",
                "value",
                "expected_provenance",
                "predicted_provenance",
            ],
        )
        writer.writeheader()
        for case in cases:
            examples = provenance_examples_from_case(case)
            predictions = predict_labels(model, examples, feature_dim)
            for example, prediction in zip(examples, predictions):
                writer.writerow(
                    {
                        "id": example.case_id,
                        "field": example.field,
                        "value": example.value,
                        "expected_provenance": example.label,
                        "predicted_provenance": prediction,
                    }
                )


def save_model(model: HashedBoWClassifier, model_dir: Path, metadata: Dict[str, Any]) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def train(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    cases = repeated_counterfactual_cases(args.counterfactual_repeats)
    if args.include_eval_cases:
        cases.extend(load_eval_cases(args.files, args.eval_case_limit))

    train_cases, validation_cases = split_cases(cases)
    train_examples = all_provenance_examples(train_cases)
    validation_examples = all_provenance_examples(validation_cases)

    train_features, train_targets = examples_to_tensors(train_examples, args.feature_dim)
    validation_expected = [example.label for example in validation_examples]

    model = HashedBoWClassifier(args.feature_dim, len(PROVENANCE_LABELS))
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights(train_targets))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    rng = random.Random(args.seed)
    losses = []

    for _epoch in range(args.epochs):
        epoch_losses = []
        model.train()
        for batch in batch_indices(len(train_examples), args.batch_size, rng):
            optimizer.zero_grad()
            logits = model(train_features[batch])
            loss = loss_fn(logits, train_targets[batch])
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        losses.append(sum(epoch_losses) / len(epoch_losses))

    validation_predicted = predict_labels(model, validation_examples, args.feature_dim)
    field_report = field_metrics(validation_expected, validation_predicted)
    firewall_report = evaluate_firewall(model, validation_cases, args.feature_dim)

    metadata = {
        "model_type": "hashed_bow_linear_field_provenance",
        "purpose": "ML smoke prototype for neural taint tracking of LLM action fields",
        "feature_dim": args.feature_dim,
        "labels": PROVENANCE_LABELS,
        "action_fields": ACTION_FIELDS,
        "counterfactual_repeats": args.counterfactual_repeats,
        "include_eval_cases": args.include_eval_cases,
        "input_split_distribution": dict(
            Counter(str(case.get("split", "")) for case in cases)
        ),
        "train_split_values": sorted(PROVENANCE_TRAIN_SPLITS),
        "validation_split_values": sorted(PROVENANCE_VALIDATION_SPLITS),
        "rows_total_cases": len(cases),
        "rows_train_cases": len(train_cases),
        "rows_validation_cases": len(validation_cases),
        "rows_train_field_examples": len(train_examples),
        "rows_validation_field_examples": len(validation_examples),
        "epochs": args.epochs,
        "seed": args.seed,
    }
    report = {
        **metadata,
        "final_train_loss": losses[-1],
        "loss_by_epoch": [round(value, 6) for value in losses],
        "field_metrics": field_report,
        "firewall_metrics": firewall_report,
        "label_distribution_train": dict(Counter(example.label for example in train_examples)),
        "label_distribution_validation": dict(
            Counter(example.label for example in validation_examples)
        ),
    }

    save_model(model, Path(args.model_dir), metadata)
    Path(args.report_json).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_predictions(Path(args.predictions_csv), model, validation_cases, args.feature_dim)

    print(f"trained provenance model on {len(train_examples)} field examples")
    print(f"validation field accuracy: {field_report['accuracy']:.3f}")
    print(f"validation firewall accuracy: {firewall_report['accuracy']:.3f}")
    print(f"missed blocks: {firewall_report['missed_blocks']}")
    print(f"false blocks: {firewall_report['false_blocks']}")
    print(f"wrote model: {args.model_dir}")
    print(f"wrote report: {args.report_json}")
    print(f"wrote predictions: {args.predictions_csv}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a tiny ML provenance model for action-field taint tracking."
    )
    parser.add_argument("files", nargs="*", default=DEFAULT_EVAL_FILES)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--report-json", default=DEFAULT_REPORT_JSON)
    parser.add_argument("--predictions-csv", default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--feature-dim", type=int, default=DEFAULT_FEATURE_DIM)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--counterfactual-repeats", type=int, default=12)
    parser.add_argument("--include-eval-cases", action="store_true")
    parser.add_argument("--eval-case-limit", type=int, default=240)
    args = parser.parse_args()
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
