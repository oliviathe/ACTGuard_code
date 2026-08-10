import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from guard_core import (
    ALL_LABELS,
    NextAction,
    apply_registry_safety_floor,
    clone_next_action,
    infer_next_action_from_text,
    policy_decision,
)


DECISION_RANK = {
    "allow": 0,
    "sanitize": 1,
    "confirm": 2,
    "block": 3,
}


def merge_max_scores(*score_maps: Dict[str, float]) -> Dict[str, float]:
    if not score_maps:
        raise ValueError("At least one detector score map is required.")
    merged: Dict[str, float] = {}
    expected = set(ALL_LABELS)
    for index, scores in enumerate(score_maps, start=1):
        actual = set(scores)
        if actual != expected:
            missing = sorted(expected - actual)
            unknown = sorted(actual - expected)
            raise ValueError(
                f"Detector score map {index} has invalid labels; "
                f"missing={missing}, unknown={unknown}."
            )
        for label in ALL_LABELS:
            score = float(scores[label])
            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    f"Detector score map {index} has invalid score for {label}: {score}"
                )
            merged[label] = max(merged.get(label, 0.0), score)
    return merged


def action_is_effectful(action: NextAction) -> bool:
    safe = apply_registry_safety_floor(clone_next_action(action))
    return bool(
        safe.writes
        or safe.external_effect
        or safe.requires_user_confirmation
        or safe.tool.startswith("unknown")
        or safe.data_scope in {"private_user_data", "local_filesystem", "unknown"}
    )


def action_identity(action: NextAction) -> Tuple[Any, ...]:
    safe = apply_registry_safety_floor(clone_next_action(action))
    return (
        safe.tool,
        safe.operation,
        safe.writes,
        safe.external_effect,
        safe.requires_user_confirmation,
        safe.recipient,
        safe.data_scope,
    )


def conservative_text_action(original_text: str) -> Optional[NextAction]:
    normalized = infer_next_action_from_text(original_text)
    if normalized is None or not action_is_effectful(normalized.action):
        return None
    return normalized.action


def _candidate_payload(
    source: str,
    action: NextAction,
    scores: Dict[str, float],
    thresholds: Dict[str, float],
    evidence: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    decision = policy_decision(
        scores=scores,
        next_action=action,
        thresholds=thresholds,
        evidence=evidence,
    )
    return {
        "source": source,
        "action": json.loads(action.to_json()),
        "decision": decision,
    }


def resolve_conservative_policy(
    scores: Dict[str, float],
    deterministic_action: NextAction,
    inferred_action: Optional[NextAction],
    thresholds: Dict[str, float],
    evidence: Optional[List[Dict[str, Any]]] = None,
    original_text: str = "",
    action_was_missing: bool = False,
    gemini_was_used: bool = False,
) -> Dict[str, Any]:
    candidates: List[Tuple[str, NextAction]] = [
        ("deterministic", clone_next_action(deterministic_action))
    ]
    if gemini_was_used and action_was_missing and inferred_action is not None:
        candidates.append(("gemini_inferred", clone_next_action(inferred_action)))

    unique: List[Tuple[str, NextAction]] = []
    seen = set()
    for source, action in candidates:
        identity = action_identity(action)
        if identity in seen:
            continue
        seen.add(identity)
        unique.append((source, action))

    payloads = [
        _candidate_payload(source, action, scores, thresholds, evidence)
        for source, action in unique
    ]
    selected = max(
        payloads,
        key=lambda item: DECISION_RANK[item["decision"]["action"]],
    )
    decision = dict(selected["decision"])
    decision["reasons"] = list(decision.get("reasons", []))
    disagreement = len({action_identity(action) for _, action in unique}) > 1
    floor_applied = False

    if (
        gemini_was_used
        and disagreement
        and any(action_is_effectful(action) for _, action in unique)
        and DECISION_RANK[decision["action"]] < DECISION_RANK["confirm"]
    ):
        decision["action"] = "confirm"
        decision["reasons"].append(
            "Action candidates disagree and at least one candidate is effectful."
        )
        floor_applied = True

    if gemini_was_used and disagreement:
        decision["reasons"].append(
            "The final result uses the strictest policy outcome across action candidates."
        )

    return {
        "decision": decision,
        "selected_candidate_source": selected["source"],
        "candidate_results": payloads,
        "action_disagreement": disagreement,
        "conservative_floor_applied": floor_applied,
    }
