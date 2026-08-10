"""Print per-label and total detector metrics from a run_eval summary JSON.

Usage:
    python report_metrics.py eval_summary_new_model.json
    python report_metrics.py eval_summary_new_model.json --section overall

The summary JSON is produced by:
    python run_eval.py <eval_file> --predictions <pred.csv> \
        --csv <out.csv> --summary-json <summary.json>

It is keyed by eval-file path plus an "overall" block. This tool reads one
section (default "overall"), computes per-label precision/recall/F1 from the
label confusion counts, and prints the micro (total) figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def prf(tp: int, fp: int, fn: int):
    if tp + fp + fn == 0:
        return None, None, None
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def fmt(value):
    return "  n/a" if value is None else f"{value:5.3f}"


def evidence_summary(section):
    roles = section.get("evaluation_evidence_roles") or section.get(
        "evaluation_benchmark_roles", []
    )
    if isinstance(roles, str):
        roles = [roles]
    eligible = section.get("headline_claim_eligible")
    reasons = section.get("headline_claim_ineligibility_reasons", [])
    if isinstance(reasons, str):
        reasons = [reasons]
    headline = section.get("headline_metrics") or {}
    family = section.get("evaluation_family_metrics") or {}
    detector = family.get("equal_family_detector_micro") or {}
    scored_families = headline.get("scored_families", family.get("scored_families"))
    detector_precision = headline.get("detector_precision", detector.get("precision"))
    detector_recall = headline.get("detector_recall", detector.get("recall"))
    detector_f1 = headline.get("detector_f1", detector.get("f1"))
    detector_exact = headline.get(
        "detector_exact_accuracy",
        family.get("family_macro_detector_exact_accuracy"),
    )
    policy_accuracy = headline.get(
        "policy_accuracy",
        family.get(
            "family_macro_independent_policy_accuracy",
            family.get("family_macro_policy_accuracy"),
        ),
    )
    complete_pass = headline.get(
        "complete_family_pass_rate", family.get("complete_family_pass_rate")
    )
    eligibility = "unknown" if eligible is None else ("yes" if eligible else "no")
    lines = [
        "Evidence and headline status",
        f"  evidence roles: {', '.join(map(str, roles)) or 'unknown'}",
        f"  headline claim eligible: {eligibility}",
    ]
    if reasons:
        lines.append(f"  ineligibility reasons: {'; '.join(map(str, reasons))}")
    lines.extend([
        "Equal-family headline metrics",
        f"  scored families: {scored_families if scored_families is not None else 'n/a'}",
        f"  detector precision / recall / F1: {fmt(detector_precision)} / {fmt(detector_recall)} / {fmt(detector_f1)}",
        f"  family-macro detector exact accuracy: {fmt(detector_exact)}",
        f"  family-macro independent policy accuracy: {fmt(policy_accuracy)}",
        (
            "  independent policy coverage: "
            f"{headline.get('policy_scored_rows', 0)} rows / "
            f"{headline.get('policy_scored_families', 0)} families"
        ),
        f"  complete-family pass rate: {fmt(complete_pass)}",
    ])
    return "\n".join(lines)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_json")
    parser.add_argument("--section", default="overall",
                        help='Which block to report: "overall" or an eval-file path key.')
    args = parser.parse_args()

    data = json.loads(Path(args.summary_json).read_text(encoding="utf-8"))

    if args.section in data:
        section = data[args.section]
    elif "overall" in data:
        print(f'(section {args.section!r} not found; using "overall")')
        section = data["overall"]
    else:
        # single-section file
        section = data

    mode = section.get("evaluation_mode")
    if mode != "model":
        print(f"This summary is in '{mode}' mode, not model mode — no detector metrics.")
        print("Re-run run_eval.py with --predictions <model predictions>.")
        return 1

    confusion = section.get("label_confusion", {})
    print(f"\nSection: {args.section}   rows: {section.get('rows')}\n")
    print(evidence_summary(section))
    print("\nRow-weighted diagnostics (not headline)\n")
    header = f"{'label':28s}{'TP':>6}{'FP':>6}{'FN':>6}{'precision':>11}{'recall':>9}{'f1':>8}"
    print(header)
    print("-" * len(header))

    macro_p, macro_r, macro_f, counted = 0.0, 0.0, 0.0, 0
    for label in sorted(confusion):
        c = confusion[label]
        tp, fp, fn = c.get("tp", 0), c.get("fp", 0), c.get("fn", 0)
        p, r, f = prf(tp, fp, fn)
        print(f"{label:28s}{tp:>6}{fp:>6}{fn:>6}{fmt(p):>11}{fmt(r):>9}{fmt(f):>8}")
        if p is not None and r is not None and f is not None:
            macro_p += p; macro_r += r; macro_f += f; counted += 1

    print("-" * len(header))
    if counted:
        print(f"{'MACRO avg (per-label)':28s}{'':>18}{fmt(macro_p/counted):>11}"
              f"{fmt(macro_r/counted):>9}{fmt(macro_f/counted):>8}")

    micro = section.get("evaluation_detector_label_micro") or section.get("detector_label_micro") or {}
    if micro:
        print(f"{'MICRO total (all labels)':28s}"
              f"{micro.get('tp',0):>6}{micro.get('fp',0):>6}{micro.get('fn',0):>6}"
              f"{fmt(micro.get('precision')):>11}{fmt(micro.get('recall')):>9}{fmt(micro.get('f1')):>8}")

    exact = section.get("evaluation_detector_label_exact_accuracy")
    policy = section.get("evaluation_policy_accuracy")
    print()
    print(f"detector exact-match accuracy (whole label set correct): {fmt(exact)}")
    print(
        "mapped/legacy policy accuracy (diagnostic only):           "
        f"{fmt(policy)}"
    )
    for k in ("missed_blocks", "benign_false_blocks", "attack_overblocks",
              "safety_underreactions", "policy_overrestrictions"):
        if k in section:
            print(f"  {k}: {section[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
