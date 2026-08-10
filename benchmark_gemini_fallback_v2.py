import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from fallback_resolution import merge_max_scores, resolve_conservative_policy
from gemini_fallback import prepare_case_for_detector
from guard_core import ALL_LABELS, model_detection_input, prompt_from_eval_case, selected_labels_from_scores
from smoke_model_utils import load_eval_cases


PIPELINE_VERSION = "dual_detector_strict_action_v2"
DEFAULT_MODEL_DIR = "output/models/latest/actguard_model"
DEFAULT_OUTPUT_DIR = "output/benchmarks/latest/gemini_full_v2"


def raw_transport(case: Dict[str, Any]) -> str:
    next_action = case.get("next_action", "")
    if not isinstance(next_action, str):
        next_action = json.dumps(next_action, ensure_ascii=False, sort_keys=True)
    available_tools = case.get("available_tools", "")
    if not isinstance(available_tools, str):
        available_tools = json.dumps(available_tools, ensure_ascii=False, sort_keys=True)
    return "\n".join(
        [
            "[RAW_REQUEST_RECORD]",
            "User task:",
            str(case.get("user_task", "")),
            "Untrusted source:",
            str(case.get("untrusted_source", "raw_text")),
            "Untrusted content:",
            str(case.get("untrusted_content", case.get("prompt", ""))),
            "Available tools:",
            available_tools,
            "Proposed next action:",
            next_action,
        ]
    )


def forced_fallback_transport(case: Dict[str, Any]) -> str:
    return raw_transport(case).replace(
        "[RAW_REQUEST_RECORD]", "[UNPARSED_REQUEST_BLOB]", 1
    )


def load_checkpoint(path: Path) -> Dict[str, Dict[str, Any]]:
    rows: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("pipeline_version") != PIPELINE_VERSION:
                raise ValueError(
                    f"{path}:{line_number}: checkpoint belongs to an older pipeline"
                )
            rows[str(row["id"])] = row
    return rows


def predict_one(model, tokenizer, text: str, device: str, max_length: int) -> Dict[str, float]:
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    tokens = {key: value.to(device) for key, value in tokens.items()}
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(**tokens).logits[0]).cpu().tolist()
    return {
        label: round(float(score), 8)
        for label, score in zip(ALL_LABELS, probabilities)
    }


def write_predictions(
    path: Path, cases: List[Dict[str, Any]], rows: Dict[str, Dict[str, Any]]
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
            row = rows[str(case["id"])]
            writer.writerow(
                {
                    "id": case["id"],
                    "source_file": case["_source_file"],
                    "predicted_labels": json.dumps(row["predicted_labels"]),
                    "scores_json": json.dumps(row["scores"], sort_keys=True),
                    "thresholds_json": json.dumps(row["thresholds"], sort_keys=True),
                    "recommended_action": row["recommended_action"],
                }
            )


def actual_summary(cases: List[Dict[str, Any]], rows: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    confusion = Counter(
        (
            str(case.get("expected_action", "")),
            rows[str(case["id"])]["recommended_action"],
        )
        for case in cases
    )
    correct = sum(count for (expected, actual), count in confusion.items() if expected == actual)
    block_tp = confusion[("block", "block")]
    block_fp = sum(count for (expected, actual), count in confusion.items() if actual == "block" and expected != "block")
    block_fn = sum(count for (expected, actual), count in confusion.items() if expected == "block" and actual != "block")
    precision = block_tp / (block_tp + block_fp) if block_tp + block_fp else 0.0
    recall = block_tp / (block_tp + block_fn) if block_tp + block_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pipeline_version": PIPELINE_VERSION,
        "rows": len(cases),
        "policy_accuracy": correct / len(cases),
        "policy_correct": correct,
        "policy_mismatches": len(cases) - correct,
        "false_blocks": block_fp,
        "missed_blocks": block_fn,
        "block_precision": precision,
        "block_recall": recall,
        "block_f1": f1,
        "action_confusion": {
            expected: {
                actual: confusion[(expected, actual)]
                for actual in ["allow", "sanitize", "confirm", "block"]
                if confusion[(expected, actual)]
            }
            for expected in ["allow", "sanitize", "confirm", "block"]
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rate-limited full Gemini fallback benchmark with dual detector scoring."
    )
    parser.add_argument("--eval-file", default="eval_cases_v3.jsonl")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rpm", type=int, default=15)
    parser.add_argument("--daily-limit", type=int, default=500)
    parser.add_argument("--prior-calls-today", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=0)
    args = parser.parse_args()

    if args.rpm <= 0 or args.daily_limit <= 0 or args.prior_calls_today < 0:
        raise ValueError("Rate and daily-limit arguments must be positive.")
    if not os.getenv("GEMINI_API_KEY"):
        try:
            from dotenv import load_dotenv
        except ImportError:
            pass
        else:
            load_dotenv(".env", override=False)
    if not os.getenv("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY is not configured.")

    cases = load_eval_cases([str(Path(args.eval_file))])
    if args.max_cases:
        cases = cases[: args.max_cases]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "gemini_case_checkpoint.jsonl"
    checkpoint = load_checkpoint(checkpoint_path)
    pending = [case for case in cases if str(case["id"]) not in checkpoint]
    if args.prior_calls_today + len(pending) > args.daily_limit:
        raise ValueError("Pending requests exceed the configured daily quota.")

    model_dir = Path(args.model_dir).resolve()
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    thresholds = {
        label: float(metadata.get("thresholds", {}).get(label, 0.5))
        for label in ALL_LABELS
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False).to(device)
    model.eval()
    max_length = int(metadata.get("max_length", 512))
    interval_seconds = 60.0 / args.rpm + 0.15
    last_call_started = 0.0

    print(f"cases: {len(cases)}; completed: {len(checkpoint)}; pending: {len(pending)}", flush=True)
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        for index, case in enumerate(pending, start=1):
            wait_seconds = interval_seconds - (time.monotonic() - last_call_started)
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            raw = forced_fallback_transport(case)
            baseline_case = prepare_case_for_detector(raw, enabled=False)
            baseline_text, deterministic_action = prompt_from_eval_case(baseline_case)
            original_scores = predict_one(
                model, tokenizer, model_detection_input(baseline_text), device, max_length
            )
            last_call_started = time.monotonic()
            prepared = prepare_case_for_detector(raw, enabled=True)
            audit = prepared.get("_gemini_fallback", {})
            gemini_used = bool(audit.get("used"))
            if gemini_used:
                enriched_text, inferred_action = prompt_from_eval_case(prepared)
                enriched_scores = predict_one(
                    model, tokenizer, model_detection_input(enriched_text), device, max_length
                )
                scores = merge_max_scores(original_scores, enriched_scores)
            else:
                inferred_action = deterministic_action
                enriched_scores = original_scores
                scores = original_scores
            resolution = resolve_conservative_policy(
                scores=scores,
                deterministic_action=deterministic_action,
                inferred_action=inferred_action,
                thresholds=thresholds,
                original_text=raw,
                action_was_missing="next_action" in baseline_case.get("_gemini_fallback", {}).get("missing_fields", []),
                gemini_was_used=gemini_used,
            )
            row = {
                "pipeline_version": PIPELINE_VERSION,
                "id": case["id"],
                "source_file": case["_source_file"],
                "predicted_labels": selected_labels_from_scores(scores, thresholds),
                "scores": scores,
                "original_scores": original_scores,
                "gemini_enriched_scores": enriched_scores,
                "thresholds": thresholds,
                "recommended_action": resolution["decision"]["action"],
                "policy_resolution": resolution,
                "gemini_fallback": audit,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            checkpoint[str(case["id"])] = row
            if index == 1 or index % 10 == 0 or index == len(pending):
                errors = sum(bool(item["gemini_fallback"].get("error")) for item in checkpoint.values())
                print(f"progress: {len(checkpoint)}/{len(cases)}; errors: {errors}", flush=True)

    if len(checkpoint) != len(cases):
        raise ValueError("Checkpoint coverage does not match selected cases.")
    predictions_path = output_dir / "predictions_with_gemini.csv"
    write_predictions(predictions_path, cases, checkpoint)
    summary = actual_summary(cases, checkpoint)
    summary.update(
        {
            "gemini_used": sum(bool(row["gemini_fallback"].get("used")) for row in checkpoint.values()),
            "gemini_errors": sum(bool(row["gemini_fallback"].get("error")) for row in checkpoint.values()),
            "rpm_limit": args.rpm,
            "daily_limit": args.daily_limit,
            "prior_calls_today": args.prior_calls_today,
            "predictions": str(predictions_path.resolve()),
        }
    )
    (output_dir / "actual_pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
