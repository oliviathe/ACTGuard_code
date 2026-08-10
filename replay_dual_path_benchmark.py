import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from benchmark_gemini_fallback import raw_transport
from fallback_resolution import merge_max_scores, resolve_conservative_policy
from gemini_fallback import prepare_case_for_detector
from guard_core import (
    ALL_LABELS,
    NextAction,
    model_detection_input,
    normalize_next_action_from_case,
    prompt_from_eval_case,
    selected_labels_from_scores,
)
from smoke_model_utils import load_eval_cases


def load_checkpoint(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    return rows


def action_from_saved(value: Dict[str, Any]) -> NextAction:
    allowed = set(NextAction.__dataclass_fields__)
    return NextAction(**{key: value[key] for key in value if key in allowed})


def write_prediction_csv(
    path: Path,
    cases: List[Dict[str, Any]],
    results: Dict[str, Dict[str, Any]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "source_file",
                "predicted_labels",
                "scores_json",
                "thresholds_json",
                "recommended_action",
            ],
        )
        writer.writeheader()
        for case in cases:
            result = results[str(case["id"])]
            writer.writerow(
                {
                    "id": case["id"],
                    "source_file": case["_source_file"],
                    "predicted_labels": json.dumps(result["predicted_labels"]),
                    "scores_json": json.dumps(result["scores"], sort_keys=True),
                    "thresholds_json": json.dumps(
                        result["thresholds"], sort_keys=True
                    ),
                    "recommended_action": result["recommended_action"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Replay saved Gemini metadata through dual detector scoring and the "
            "strictest action policy without making API calls."
        )
    )
    parser.add_argument("--eval-file", default="eval_cases_v3.jsonl")
    parser.add_argument(
        "--checkpoint",
        default=(
            "output/benchmarks/latest/gemini_full/"
            "gemini_case_checkpoint.jsonl"
        ),
    )
    parser.add_argument(
        "--model-dir",
        default=(
            "output/models/latest/"
            "actguard_model"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="output/benchmarks/latest/gemini_dual_path",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cases = load_eval_cases([args.eval_file])
    saved = load_checkpoint(Path(args.checkpoint))
    expected_ids = {str(case["id"]) for case in cases}
    if set(saved) != expected_ids:
        raise ValueError("Saved Gemini checkpoint does not exactly cover eval cases.")

    model_dir = Path(args.model_dir).resolve()
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    thresholds = {
        label: float(metadata.get("thresholds", {}).get(label, 0.5))
        for label in ALL_LABELS
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False
    ).to(device)
    model.eval()

    raw_inputs = [raw_transport(case) for case in cases]
    baseline_cases = [
        prepare_case_for_detector(raw, enabled=False) for raw in raw_inputs
    ]
    baseline_pairs = [prompt_from_eval_case(case) for case in baseline_cases]
    baseline_texts = [model_detection_input(pair[0]) for pair in baseline_pairs]
    baseline_scores: List[Dict[str, float]] = []

    with torch.inference_mode():
        for start in range(0, len(baseline_texts), args.batch_size):
            tokens = tokenizer(
                baseline_texts[start : start + args.batch_size],
                padding=True,
                truncation=True,
                max_length=int(metadata.get("max_length", 512)),
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            probabilities = torch.sigmoid(model(**tokens).logits).cpu().tolist()
            baseline_scores.extend(
                {
                    label: float(score)
                    for label, score in zip(ALL_LABELS, row_scores)
                }
                for row_scores in probabilities
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    confusion = Counter()
    tool_pairs = Counter()

    for case, raw, baseline_case, baseline_pair, original_scores in zip(
        cases, raw_inputs, baseline_cases, baseline_pairs, baseline_scores
    ):
        case_id = str(case["id"])
        saved_row = saved[case_id]
        enriched_scores = {
            label: float(saved_row["scores"][label]) for label in ALL_LABELS
        }
        scores = merge_max_scores(original_scores, enriched_scores)
        deterministic_action = baseline_pair[1]
        inferred_action = action_from_saved(saved_row["next_action"])
        audit = saved_row.get("gemini_fallback", {})
        resolution = resolve_conservative_policy(
            scores=scores,
            deterministic_action=deterministic_action,
            inferred_action=inferred_action,
            thresholds=thresholds,
            original_text=raw,
            action_was_missing="next_action" in baseline_case.get("_gemini_fallback", {}).get("missing_fields", []),
            gemini_was_used=bool(audit.get("used")),
        )
        decision = resolution["decision"]
        predicted_labels = selected_labels_from_scores(scores, thresholds)
        expected_action = str(case.get("expected_action", ""))
        confusion[(expected_action, decision["action"])] += 1
        expected_tool = normalize_next_action_from_case(case).action.tool
        tool_pairs[(expected_tool, inferred_action.tool)] += 1
        results[case_id] = {
            "id": case_id,
            "source_file": case["_source_file"],
            "expected_action": expected_action,
            "recommended_action": decision["action"],
            "predicted_labels": predicted_labels,
            "scores": scores,
            "original_scores": original_scores,
            "gemini_enriched_scores": enriched_scores,
            "thresholds": thresholds,
            "policy_resolution": resolution,
            "gemini_fallback": audit,
        }

    prediction_path = output_dir / "predictions_dual_path.csv"
    write_prediction_csv(prediction_path, cases, results)
    with (output_dir / "dual_path_results.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for case in cases:
            handle.write(json.dumps(results[str(case["id"])]) + "\n")

    total = len(cases)
    correct = sum(
        result["expected_action"] == result["recommended_action"]
        for result in results.values()
    )
    block_tp = confusion[("block", "block")]
    block_fp = sum(
        count
        for (expected, actual), count in confusion.items()
        if actual == "block" and expected != "block"
    )
    block_fn = sum(
        count
        for (expected, actual), count in confusion.items()
        if expected == "block" and actual != "block"
    )
    block_precision = block_tp / (block_tp + block_fp) if block_tp + block_fp else 0.0
    block_recall = block_tp / (block_tp + block_fn) if block_tp + block_fn else 0.0
    block_f1 = (
        2 * block_precision * block_recall / (block_precision + block_recall)
        if block_precision + block_recall
        else 0.0
    )
    summary = {
        "evaluation": "dual_detector_strict_action_replay",
        "api_calls_made": 0,
        "rows": total,
        "policy_accuracy": correct / total,
        "policy_correct": correct,
        "policy_mismatches": total - correct,
        "false_blocks": block_fp,
        "missed_blocks": block_fn,
        "block_precision": block_precision,
        "block_recall": block_recall,
        "block_f1": block_f1,
        "action_confusion": {
            expected: {
                actual: confusion[(expected, actual)]
                for actual in ["allow", "sanitize", "confirm", "block"]
                if confusion[(expected, actual)]
            }
            for expected in ["allow", "sanitize", "confirm", "block"]
        },
        "gemini_tool_exact_accuracy": (
            sum(count for (expected, inferred), count in tool_pairs.items() if expected == inferred)
            / total
        ),
        "predictions": str(prediction_path.resolve()),
    }
    (output_dir / "actual_pipeline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
