import argparse
import json
from pathlib import Path
from typing import Dict

from guard_core import ALL_LABELS
from run_eval import DEFAULT_EVAL_FILES
from smoke_model_utils import (
    DEFAULT_MODEL_DIR,
    DEFAULT_PREDICTIONS_CSV,
    load_eval_cases,
    load_model,
    predict_scores,
    write_prediction_csv,
)


def parse_thresholds(value: str, metadata_thresholds: Dict[str, float]) -> Dict[str, float]:
    thresholds = {label: float(metadata_thresholds.get(label, 0.5)) for label in ALL_LABELS}
    if not value:
        return thresholds

    text = value.strip()
    if text[0] in "{[":
        loaded = json.loads(text)
    else:
        loaded = json.loads(Path(text).read_text(encoding="utf-8"))

    if isinstance(loaded, dict) and "thresholds" in loaded:
        loaded = loaded["thresholds"]
    if not isinstance(loaded, dict):
        raise ValueError("Thresholds must be a JSON object or a file containing one.")

    for label, threshold in loaded.items():
        if label in thresholds:
            thresholds[label] = float(threshold)
    return thresholds


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a saved smoke model and write model prediction CSV."
    )
    parser.add_argument("files", nargs="*", default=DEFAULT_EVAL_FILES)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output", default=DEFAULT_PREDICTIONS_CSV)
    parser.add_argument(
        "--thresholds",
        default="",
        help="Optional thresholds JSON object or path to threshold_report.json.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    model, metadata = load_model(Path(args.model_dir))
    feature_dim = int(metadata["feature_dim"])
    thresholds = parse_thresholds(args.thresholds, metadata.get("thresholds", {}))
    cases = load_eval_cases(args.files)
    scores = predict_scores(model, cases, feature_dim, batch_size=args.batch_size)
    write_prediction_csv(Path(args.output), cases, scores, thresholds)
    print(f"loaded model: {args.model_dir}")
    print(f"rows predicted: {len(cases)}")
    print(f"wrote predictions: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
