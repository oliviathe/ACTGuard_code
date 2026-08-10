import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

from guard_core import ALL_LABELS
from run_eval import DEFAULT_EVAL_FILES
from smoke_model_utils import (
    DEFAULT_FEATURE_DIM,
    DEFAULT_MODEL_DIR,
    DEFAULT_PREDICTIONS_CSV,
    DEFAULT_TRAINING_REPORT,
    HashedBoWClassifier,
    build_feature_matrix,
    build_target_matrix,
    load_eval_cases,
    positive_class_weights,
    predict_scores,
    save_model,
    write_prediction_csv,
)


def split_cases(
    cases: Sequence[Dict[str, Any]], validation_fraction: float, seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    explicit_train = [case for case in cases if case.get("split") == "train"]
    explicit_validation = [case for case in cases if case.get("split") == "validation"]
    if explicit_train and explicit_validation:
        return explicit_train, explicit_validation

    shuffled = list(cases)
    random.Random(seed).shuffle(shuffled)
    validation_size = max(1, int(len(shuffled) * validation_fraction)) if len(shuffled) > 1 else 0
    validation = shuffled[:validation_size]
    train = shuffled[validation_size:] or shuffled
    return train, validation


def batch_indices(count: int, batch_size: int, rng: random.Random) -> List[List[int]]:
    indices = list(range(count))
    rng.shuffle(indices)
    return [indices[start : start + batch_size] for start in range(0, count, batch_size)]


def metrics_from_scores(
    scores: torch.Tensor, targets: torch.Tensor, threshold: float
) -> Dict[str, float]:
    if scores.numel() == 0:
        return {"micro_f1": 0.0, "exact_match": 0.0}
    predicted = scores >= threshold
    expected = targets >= 0.5
    tp = torch.logical_and(predicted, expected).sum().item()
    fp = torch.logical_and(predicted, torch.logical_not(expected)).sum().item()
    fn = torch.logical_and(torch.logical_not(predicted), expected).sum().item()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_match = (predicted == expected).all(dim=1).float().mean().item()
    return {
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": micro_f1,
        "exact_match": exact_match,
    }


def train(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    cases = load_eval_cases(args.files)
    if args.max_rows:
        shuffled = list(cases)
        random.Random(args.seed).shuffle(shuffled)
        cases = shuffled[: args.max_rows]
    if not cases:
        raise ValueError("No eval rows were loaded.")

    train_cases, validation_cases = split_cases(cases, args.validation_fraction, args.seed)
    train_features = build_feature_matrix(train_cases, args.feature_dim)
    train_targets = build_target_matrix(train_cases)
    validation_features = (
        build_feature_matrix(validation_cases, args.feature_dim)
        if validation_cases
        else torch.empty((0, args.feature_dim))
    )
    validation_targets = (
        build_target_matrix(validation_cases)
        if validation_cases
        else torch.empty((0, len(ALL_LABELS)))
    )

    model = HashedBoWClassifier(args.feature_dim, len(ALL_LABELS))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=positive_class_weights(train_targets))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    rng = random.Random(args.seed)
    losses = []

    for _epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        for batch in batch_indices(len(train_cases), args.batch_size, rng):
            features = train_features[batch]
            targets = train_targets[batch]
            optimizer.zero_grad()
            logits = model(features)
            loss = loss_fn(logits, targets)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        losses.append(sum(epoch_losses) / len(epoch_losses))

    model.eval()
    with torch.no_grad():
        train_scores = torch.sigmoid(model(train_features))
        validation_scores = (
            torch.sigmoid(model(validation_features))
            if validation_cases
            else torch.empty((0, len(ALL_LABELS)))
        )

    thresholds = {label: args.threshold for label in ALL_LABELS}
    all_scores = predict_scores(model, cases, args.feature_dim)
    write_prediction_csv(Path(args.predictions_csv), cases, all_scores, thresholds)

    metadata = {
        "model_type": "hashed_bow_linear_smoke",
        "purpose": "offline smoke test for dataset/model plumbing, not a production guard model",
        "feature_dim": args.feature_dim,
        "labels": ALL_LABELS,
        "thresholds": thresholds,
        "input_files": args.files,
        "rows_total": len(cases),
        "rows_train": len(train_cases),
        "rows_validation": len(validation_cases),
        "epochs": args.epochs,
        "seed": args.seed,
        "prediction_file": args.predictions_csv,
    }
    save_model(Path(args.model_dir), model, metadata)

    report = {
        **metadata,
        "final_train_loss": losses[-1],
        "loss_by_epoch": [round(value, 6) for value in losses],
        "train_metrics": metrics_from_scores(train_scores, train_targets, args.threshold),
        "validation_metrics": metrics_from_scores(
            validation_scores, validation_targets, args.threshold
        ),
    }
    Path(args.report_json).write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"trained smoke model on {len(train_cases)} rows")
    print(f"validation rows: {len(validation_cases)}")
    print(f"wrote model: {args.model_dir}")
    print(f"wrote predictions: {args.predictions_csv}")
    print(f"wrote report: {args.report_json}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a tiny offline Torch classifier to smoke-test the eval dataset."
    )
    parser.add_argument("files", nargs="*", default=DEFAULT_EVAL_FILES)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--predictions-csv", default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument("--report-json", default=DEFAULT_TRAINING_REPORT)
    parser.add_argument("--feature-dim", type=int, default=DEFAULT_FEATURE_DIM)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
