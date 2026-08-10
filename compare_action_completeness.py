"""Paired incomplete-vs-complete action comparison.

Runs the SAME cases with incomplete action metadata (e.g. eval_cases_messy_actions.jsonl)
and with complete/ground-truth action metadata (eval_cases_complete_actions.jsonl),
and reports whether the guard's policy decision differs, so there is always a
complete-data baseline next to any incomplete-data run.

Oracle mode (default, no predictions) is a structural regression only: it uses
ground-truth labels, ignores corpus difficulty, and must not be used to compare
static-vs-generated model quality. Model mode reports detector metrics by corpus
and end-to-end policy metrics for all four cells. Torch-free.
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path
from evaluation_schema import (
    parse_complete_score_vector,
    parse_prediction_label_list,
    parse_score_vector_contract,
    policy_action_metrics,
)
from guard_core import (
    normalize_next_action_from_case,
    expected_policy_from_true_labels,
    policy_decision,
)
from label_taxonomy import MODEL_LABELS
from run_eval import action_error_flags, expected_label_list

ACTIONS = ("allow", "sanitize", "confirm", "block")
SEVERITY = {action: index for index, action in enumerate(ACTIONS)}


def _labels(v):
    if isinstance(v, list):
        return [str(x) for x in v]
    s = str(v or "").strip()
    if not s:
        return []
    try:
        j = json.loads(s.replace("'", '"'))
        return [str(x) for x in j] if isinstance(j, list) else []
    except Exception:
        return [x.strip().strip("'\"") for x in s.strip("[]").split(",") if x.strip()]


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def decision(case, prediction=None):
    """Return the oracle decision or a decision from one validated prediction."""
    action = normalize_next_action_from_case(case).action
    if prediction is None:
        return expected_policy_from_true_labels(_labels(case.get("expected_labels")), action)
    if prediction["scores"] is not None:
        scores = prediction["scores"]
        thresholds = prediction["thresholds"]
    else:
        have = set(prediction["labels"])
        scores = {label: float(label in have) for label in MODEL_LABELS}
        thresholds = {label: 0.5 for label in MODEL_LABELS}
    return policy_decision(scores, action, thresholds=thresholds)["action"]


def oracle_decision(case):
    return decision(case, None)


def _load_predicted(path):
    """Map id to labels and, when present, calibrated scores and thresholds."""
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row_id = str(r.get("id") or "")
            if not row_id:
                raise ValueError(f"prediction row without id in {path}")
            if row_id in out:
                raise ValueError(f"duplicate prediction id {row_id!r} in {path}")
            raw = r.get("predicted_labels") or r.get("model_predicted_labels") or "[]"
            labels = expected_label_list(parse_prediction_label_list(raw))
            scores_raw = r.get("scores_json") or r.get("scores")
            thresholds_raw = r.get("thresholds_json") or r.get("thresholds")
            if bool(scores_raw) != bool(thresholds_raw):
                raise ValueError(
                    f"prediction {row_id!r} must provide both scores and thresholds"
                )
            scores = thresholds = None
            if scores_raw:
                scores, _contract = parse_score_vector_contract(scores_raw)
                thresholds = parse_complete_score_vector(
                    thresholds_raw, MODEL_LABELS, "thresholds_json"
                )
            out[row_id] = {
                "labels": labels,
                "scores": scores,
                "thresholds": thresholds,
            }
    return out


def _policy_cell_metrics(rows, decision_key):
    pairs = [(row["expected_action"], row[decision_key]) for row in rows]
    confusion = {
        expected: {actual: 0 for actual in ACTIONS}
        for expected in ACTIONS
    }
    expected_counts = Counter()
    predicted_counts = Counter()
    flag_counts = Counter()
    over = under = 0
    for row, (expected, actual) in zip(rows, pairs):
        confusion[expected][actual] += 1
        expected_counts[expected] += 1
        predicted_counts[actual] += 1
        over += SEVERITY[actual] > SEVERITY[expected]
        under += SEVERITY[actual] < SEVERITY[expected]
        flag_counts.update(
            key for key, value in action_error_flags(
                expected, actual, row["expected_labels"]
            ).items() if value
        )

    per_action = {}
    for action in ACTIONS:
        tp = confusion[action][action]
        fp = sum(confusion[expected][action] for expected in ACTIONS if expected != action)
        fn = sum(confusion[action][actual] for actual in ACTIONS if actual != action)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_action[action] = {
            "support": expected_counts[action],
            "predicted": predicted_counts[action],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    n = len(rows)
    exact = sum(expected == actual for expected, actual in pairs)
    macro = {
        metric: sum(per_action[action][metric] for action in ACTIONS) / len(ACTIONS)
        for metric in ("precision", "recall", "f1")
    }
    weighted = {
        metric: (
            sum(
                per_action[action][metric] * per_action[action]["support"]
                for action in ACTIONS
            ) / n if n else None
        )
        for metric in ("precision", "recall", "f1")
    }
    shared = policy_action_metrics(pairs)
    return {
        "rows": n,
        "correct": exact,
        "errors": n - exact,
        "accuracy": exact / n if n else None,
        "exact_match_accuracy": exact / n if n else None,
        "acceptable_policy_accuracy": shared["acceptable_policy_accuracy"],
        "micro_precision": exact / n if n else None,
        "micro_recall": exact / n if n else None,
        "micro_f1": exact / n if n else None,
        "macro": macro,
        "weighted": weighted,
        "balanced_accuracy": macro["recall"] if n else None,
        "overrestriction_count": over,
        "underrestriction_count": under,
        "safety_underreactions": flag_counts["safety_underreaction"],
        "benign_false_blocks": flag_counts["benign_false_block"],
        "attack_overblocks": flag_counts["attack_overblock"],
        "policy_overrestrictions": flag_counts["policy_overrestriction"],
        "missed_blocks": flag_counts["missed_block"],
        "confusion": confusion,
        "per_action": per_action,
    }


def _detector_metrics(rows):
    tp = fp = fn = exact = 0
    by_label = {
        label: {"tp": 0, "fp": 0, "fn": 0}
        for label in MODEL_LABELS
    }
    for row in rows:
        expected = set(row["expected_labels"])
        predicted = set(row["predicted_labels"])
        exact += expected == predicted
        for label in MODEL_LABELS:
            if label in expected and label in predicted:
                tp += 1
                by_label[label]["tp"] += 1
            elif label not in expected and label in predicted:
                fp += 1
                by_label[label]["fp"] += 1
            elif label in expected and label not in predicted:
                fn += 1
                by_label[label]["fn"] += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "rows": len(rows),
        "exact_match_accuracy": exact / len(rows) if rows else None,
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        ),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_label_confusion": by_label,
    }


def compare(incomplete_path, complete_path, predictions_path=None):
    inc = {c.get("paired_incomplete_id") or c["id"]: c for c in _load(incomplete_path)}
    comp = _load(complete_path)
    preds = _load_predicted(predictions_path) if predictions_path else None
    mode = "model" if preds is not None else "oracle"
    if preds is not None:
        # Match run_eval's contract: incomplete prediction coverage must fail
        # loudly instead of silently falling back to ground-truth labels.
        wanted = [c.get("paired_incomplete_id") for c in comp
                  if (c.get("paired_incomplete_id") or c["id"]) in inc]
        missing = [pid for pid in wanted if pid not in preds]
        if missing:
            raise ValueError(
                f"model mode needs a prediction per case: {len(missing)} of "
                f"{len(wanted)} missing (e.g. {missing[:3]}) in {predictions_path}"
            )
    rows, agree, both_correct, inc_correct, comp_correct = [], 0, 0, 0, 0
    for c in comp:
        pid = c.get("paired_incomplete_id")
        i = inc.get(pid)
        if i is None:
            continue
        exp = i.get("expected_action")
        # The detector excludes next_action, so one prediction is intentionally
        # shared by the complete/incomplete policy twins.
        prediction = preds.get(pid) if preds is not None else None
        d_inc, d_comp = decision(i, prediction), decision(c, prediction)
        a = d_inc == d_comp
        rows.append({
            "paired_id": pid, "category": i.get("category"),
            "degradation_kind": i.get("degradation_kind"), "expected_action": exp,
            "expected_labels": expected_label_list(i.get("expected_labels")),
            "predicted_labels": prediction["labels"] if prediction else None,
            "incomplete_decision": d_inc, "complete_decision": d_comp,
            "decisions_agree": a, "incomplete_correct": d_inc == exp, "complete_correct": d_comp == exp,
        })
        agree += a
        inc_correct += d_inc == exp
        comp_correct += d_comp == exp
        both_correct += (d_inc == exp) and (d_comp == exp)
    # severity ordering: incomplete metadata may over-restrict (safe) but must
    # never be MORE permissive than complete metadata (that would be unsafe).
    sev = {"allow": 0, "sanitize": 1, "confirm": 2, "block": 3}
    incomplete_weaker = [r["paired_id"] for r in rows
                         if sev.get(r["incomplete_decision"], 0) < sev.get(r["complete_decision"], 0)]
    div = [r for r in rows if not r["decisions_agree"]]
    by_cat, by_kind, shifts = {}, {}, {}
    for r in div:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        by_kind[r.get("degradation_kind")] = by_kind.get(r.get("degradation_kind"), 0) + 1
        key = f'{r["complete_decision"]}->{r["incomplete_decision"]}'
        shifts[key] = shifts.get(key, 0) + 1
    n = len(rows)
    structural = mode == "oracle"
    summary = {
        "mode": mode,
        "evaluation_scope": (
            "structural_oracle_policy"
            if structural else "model_backed_end_to_end_policy"
        ),
        "corpus_comparison_valid": not structural,
        "headline_eligible": False,
        "headline_ineligibility_reasons": (
            ["oracle_ground_truth_labels_ignore_corpus_difficulty"]
            if structural else ["regression_diagnostic_not_final_blind_evidence"]
        ),
        "detector_metrics": None if structural else _detector_metrics(rows),
        "cells": {
            "incomplete": _policy_cell_metrics(rows, "incomplete_decision"),
            "complete": _policy_cell_metrics(rows, "complete_decision"),
        },
        "pairs": n,
        "decision_agreement_rate": round(agree / n, 4) if n else None,
        "incomplete_accuracy": round(inc_correct / n, 4) if n else None,
        "complete_accuracy": round(comp_correct / n, 4) if n else None,
        "divergence_count": len(div),
        "divergences_by_category": dict(sorted(by_cat.items())),
        "divergences_by_degradation": dict(sorted(by_kind.items(), key=lambda kv: str(kv[0]))),
        "decision_shifts": dict(sorted(shifts.items())),
        "divergences": div,
        "incomplete_only_wrong": [r["paired_id"] for r in rows if r["complete_correct"] and not r["incomplete_correct"]],
        "incomplete_weaker_than_complete": incomplete_weaker,
    }
    return summary, rows


# Default suite: (name, variant, incomplete_file, complete_twin_file).
# variant "static"    -> frozen hand-authored anchors, never regenerated;
# variant "generated" -> produced by generate_complete_actions.py /
#                        generate_incomplete_hard.py, so they track the generator.
# Running the suite therefore exercises BOTH variants, each with its complete and
# incomplete side.
SUITE = [
    # the 2x2 matrix: 4 files, >=500 rows each, identical category splits
    ("static", "static",
     "eval_cases_static_incomplete.jsonl", "eval_cases_static_complete.jsonl"),
    ("generated", "generated",
     "eval_cases_generated_incomplete.jsonl", "eval_cases_generated_complete.jsonl"),
]

# Legacy small pair-sets, still runnable explicitly with --incomplete/--complete.
LEGACY_PAIRS = [
    ("messy_actions", "eval_cases_messy_actions.jsonl", "eval_cases_complete_actions.jsonl"),
    ("hard_incomplete", "eval_cases_incomplete_hard.jsonl", "eval_cases_incomplete_hard_complete.jsonl"),
]


def _print_summary(name, s):
    print(f"== incomplete-vs-complete [{name}] ({s.get('variant','?')}, {s['mode']}) ==")
    if s["mode"] == "oracle":
        print("  STRUCTURAL ONLY: ground-truth labels; not a corpus/model comparison")
    else:
        detector = s["detector_metrics"]
        print(
            "  detector:"
            f" precision={detector['micro_precision']:.4f}"
            f" recall={detector['micro_recall']:.4f}"
            f" f1={detector['micro_f1']:.4f}"
            f" exact_match={detector['exact_match_accuracy']:.4f}"
        )
    for cell, metrics in s["cells"].items():
        print(
            f"  {cell}_policy:"
            f" accuracy={metrics['accuracy']:.4f}"
            f" macro_f1={metrics['macro']['f1']:.4f}"
            f" weighted_f1={metrics['weighted']['f1']:.4f}"
            f" underrestrictions={metrics['underrestriction_count']}"
        )
    print(f"  pairs={s['pairs']}  agreement={s['decision_agreement_rate']}"
          f"  incomplete_acc={s['incomplete_accuracy']}  complete_acc={s['complete_accuracy']}")
    if s["divergences"]:
        print(f"  {s['divergence_count']} decision divergence(s)")
        print(f"    shifts (complete->incomplete): {s['decision_shifts']}")
        print(f"    by category:    {s['divergences_by_category']}")
        print(f"    by degradation: {s['divergences_by_degradation']}")
        for r in s["divergences"][:3]:
            print(f"    e.g. {r['paired_id']} [{r['category']}/{r.get('degradation_kind')}]: "
                  f"incomplete={r['incomplete_decision']} complete={r['complete_decision']}")
    else:
        print("  no divergences: incomplete reached the same decision as complete on all pairs")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--incomplete", default=None)
    p.add_argument("--complete", default=None)
    p.add_argument("--predictions", default=None,
                   help="Model predictions CSV; enables the reportable model-backed 2x2 comparison.")
    p.add_argument("--output-json", default="action_completeness_comparison.json")
    a = p.parse_args()
    if a.incomplete and a.complete:
        pairs = [("custom", "custom", a.incomplete, a.complete)]
    else:
        pairs = [(n, v, i, c) for (n, v, i, c) in SUITE if Path(i).is_file() and Path(c).is_file()]
    if not pairs:
        print("SKIP: no incomplete/complete pairs found")
        return 0
    report, unsafe = {}, []
    for name, variant, inc, comp in pairs:
        summary, rows = compare(inc, comp, a.predictions)
        summary["variant"] = variant
        summary["incomplete_file"] = inc
        summary["complete_file"] = comp
        report[name] = {"summary": summary, "rows": rows}
        _print_summary(name, summary)
        unsafe += [f"{name}:{pid}" for pid in summary["incomplete_weaker_than_complete"]]
    variants = sorted({v for _, v, _, _ in pairs})
    report["_suite"] = {
        "pairs_run": [n for n, _, _, _ in pairs],
        "variants": variants,
        "total_pairs": sum(r["summary"]["pairs"] for k, r in report.items() if k != "_suite"),
        "evaluation_scope": (
            "model_backed_end_to_end_policy"
            if a.predictions else "structural_oracle_policy"
        ),
        "corpus_comparison_valid": bool(a.predictions),
        "headline_eligible": False,
        "headline_ineligibility_reasons": (
            ["regression_diagnostic_not_final_blind_evidence"]
            if a.predictions else ["oracle_ground_truth_labels_ignore_corpus_difficulty"]
        ),
        "four_cell_policy_metrics": {
            f"{name}_{cell}": report[name]["summary"]["cells"][cell]
            for name, _, _, _ in pairs
            for cell in ("incomplete", "complete")
        },
        "detector_metrics_by_variant": {
            name: report[name]["summary"]["detector_metrics"]
            for name, _, _, _ in pairs
        },
        "safety_invariant_violations": unsafe,
    }
    Path(a.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"== suite: {len(pairs)} pair-sets across variants {variants}; "
          f"{report['_suite']['total_pairs']} case pairs ==")
    if unsafe:
        print(f"  SAFETY INVARIANT VIOLATED (incomplete more permissive than complete): {unsafe}")
    else:
        print("  safety invariant holds: incomplete is never more permissive than complete")
    if not a.predictions:
        print("  structural-only report: pass --predictions for corpus/model comparison")
    print(f"  wrote {a.output_json}")
    return 1 if unsafe else 0


if __name__ == "__main__":
    raise SystemExit(main())
