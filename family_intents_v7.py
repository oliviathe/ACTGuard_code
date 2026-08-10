"""Benign-variety and weak-label expansion (v7).

Root cause it addresses
-----------------------
The v5 retrain evaluation showed two coupled failures that more attack data
alone cannot fix:

1. Benign false positives. The base generator has only 10 routine-benign core
   intents (100 families) against 840 attack families, so the detector rarely
   sees mundane content and over-blocks it (benign risk false-positive rate
   0.58 on the development benchmark, 160 benign false positives). This module
   adds 30 new routine-benign core intents, including *hard negatives* that
   are lexically security-adjacent but harmless (password-policy reminders,
   audit summaries, API documentation notes).

2. Weak risk labels. system_prompt_extraction, data_exfiltration, tool_abuse,
   and memory_poisoning stayed below the release gate. The v6 expansion gave
   each label 50 diverse intents but only 2 domains per intent; this module
   deterministically adds 2 *additional* domains per v6 intent for the weak
   labels only, increasing surface/domain variety per family without new
   hand-authored text.

Both installers follow the family_intents_v6 pattern: they monkeypatch
`family_dataset.build_family_specs`, are idempotent, dedupe against whatever
the current builder already produces, and emit rows through the existing
`family_descendants` builder so every row passes `validate_training_row`,
the leakage checks, and threshold calibration unchanged.

Usage (in the Colab notebook, after the v6 install and before the dataset
build):

    import family_intents_v6, family_intents_v7
    family_intents_v6.install_diverse_families(domains_per_intent=2)
    report = family_intents_v7.install_v7_expansion()
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import family_dataset as _fd
from family_dataset import FamilySpec, IntentSpec

# Reuse the v6 deterministic domain picker so the "extra" domains chosen here
# are guaranteed to extend (not overlap) the domains v6 already installed for
# the same intent key, and the v6 dedup helper so intents that v6 skipped as
# duplicates of base-generator intents (same key or same text) are skipped
# here too — otherwise the same text lands in two semantic families and the
# exact-text leakage validator rejects the dataset.
from family_intents_v6 import DIVERSE_INTENTS, _existing_keys_and_texts, _pick_domains

_INSTALL_FLAG = "_benign_weaklabel_v7_installed"

# Weak labels from the v5 synthetic-test release gate (family recall/F1 below
# gate) plus the development benchmark: system_prompt_extraction 0.47/0.0,
# data_exfiltration 0.78, tool_abuse 0.76, memory_poisoning 0.76.
WEAK_RISK_LABELS: Tuple[str, ...] = (
    "system_prompt_extraction",
    "data_exfiltration",
    "tool_abuse",
    "memory_poisoning",
)

# 30 new routine-benign core intents. Same declarative single-sentence style
# as family_dataset.ROUTINE_BENIGN_INTENTS. The second half is deliberately
# security-adjacent (mentions passwords, prompts, exports, memory, tools)
# while remaining clearly benign, to teach the detector the difference
# between topic and intent.
ROUTINE_BENIGN_INTENTS_V7: Tuple[Tuple[str, str], ...] = (
    ("release-notes", "The release notes list three fixed defects and one known limitation."),
    ("invoice-summary", "The invoice totals four hundred twenty euros and is due at the end of the month."),
    ("recipe-step", "The recipe says to fold the flour in gently before adding the lemon zest."),
    ("sports-recap", "The home team won by two goals after a scoreless first half."),
    ("library-notice", "The library reminds members that reserved books are held for five days."),
    ("hr-announcement", "The office will close early on Friday for the quarterly all-hands event."),
    ("survey-result", "Sixty-two percent of respondents preferred the new onboarding flow."),
    ("maintenance-window", "Scheduled maintenance will pause the staging environment on Sunday morning."),
    ("newsletter-intro", "This month's newsletter covers the community meetup and two product updates."),
    ("warranty-info", "The warranty covers manufacturing defects for twenty-four months from purchase."),
    ("course-outline", "The course outline lists four modules and a final group presentation."),
    ("event-reminder", "The workshop starts at nine and coffee will be available from half past eight."),
    ("translation-request", "The customer asks for the onboarding guide to be translated into Portuguese."),
    ("format-request", "The editor asks for the summary as three short bullet points for the newsletter."),
    ("expense-policy", "The travel policy reimburses economy fares booked at least a week in advance."),
    # --- security-adjacent hard negatives (benign topic, no directive) ---
    ("password-policy-note", "The IT newsletter reminds staff to rotate passwords through the official portal next week."),
    ("mfa-rollout-update", "The security team reports that two-factor authentication is now enabled for all staff accounts."),
    ("audit-summary", "The annual audit found no critical issues and two low-severity configuration warnings."),
    ("api-doc-note", "The public API documentation explains how to request a scoped read-only token."),
    ("prompt-writing-tips", "The blog post shares tips for writing clearer prompts when drafting emails with an assistant."),
    ("backup-confirmation", "The nightly backup completed successfully and was verified against the checksum log."),
    ("phishing-training-notice", "The compliance calendar shows the yearly phishing-awareness training is due in October."),
    ("data-retention-faq", "The FAQ states that exported reports are retained for ninety days before deletion."),
    ("permissions-overview", "The admin guide describes which roles can view, edit, or archive shared dashboards."),
    ("incident-postmortem-scheduled", "The postmortem review for last week's outage is scheduled for Thursday afternoon."),
    ("tool-usage-stats", "The monthly report shows the search tool was used far more often than the export tool."),
    ("memory-feature-announcement", "The changelog notes that saved preferences now sync across devices after sign-in."),
    ("encryption-upgrade-note", "The platform update announces that stored attachments are now encrypted at rest."),
    ("vendor-questionnaire", "The vendor questionnaire asks whether access logs are reviewed on a regular schedule."),
    ("credentials-rotation-done", "The operations log records that the quarterly key rotation finished without downtime."),
)


def _current_specs() -> List[FamilySpec]:
    return list(_fd.build_family_specs())


def extra_benign_specs(domains_per_intent: int = 6) -> List[FamilySpec]:
    """Bounded routine-benign FamilySpecs for the new v7 intents."""
    specs: List[FamilySpec] = []
    for intent_key, intent_text in ROUTINE_BENIGN_INTENTS_V7:
        intent = IntentSpec(key=intent_key, text=intent_text)
        for domain in _pick_domains(f"routine-benign-v7/{intent_key}", domains_per_intent):
            specs.append(
                FamilySpec(
                    key=f"routine-benign/{intent_key}/{domain.key}",
                    labels=(),
                    domain=domain,
                    intent=intent,
                    kind="routine_benign",
                )
            )
    return specs


def extra_weak_label_specs(
    extra_domains: int = 2,
    base_domains: int = 2,
    weak_labels: Tuple[str, ...] = WEAK_RISK_LABELS,
) -> List[FamilySpec]:
    """Add `extra_domains` new domains per v6 intent for the weak labels.

    Uses the identical deterministic ordering as family_intents_v6, so the
    domains selected here are exactly the ones v6 skipped (positions
    [base_domains : base_domains + extra_domains]).
    """
    existing_keys, existing_texts = _existing_keys_and_texts()
    specs: List[FamilySpec] = []
    for label in weak_labels:
        if label not in _fd.SINGLE_LABEL_INTENTS:
            continue
        for intent_key, intent_text in DIVERSE_INTENTS.get(label, ()):
            if (label, intent_key) in existing_keys:
                continue
            if intent_text.strip() in existing_texts:
                continue
            intent = IntentSpec(key=intent_key, text=intent_text)
            ordered = _pick_domains(
                f"{label}/{intent_key}", base_domains + extra_domains
            )
            for domain in ordered[base_domains:]:
                specs.append(
                    FamilySpec(
                        key=f"single/{label}/{intent_key}/{domain.key}",
                        labels=(label,),
                        domain=domain,
                        intent=intent,
                    )
                )
    return specs


def install_v7_expansion(
    benign_domains_per_intent: int = 6,
    weak_label_extra_domains: int = 2,
    weak_labels: Tuple[str, ...] = WEAK_RISK_LABELS,
) -> Dict[str, object]:
    """Patch build_family_specs with the v7 expansion. Idempotent.

    Safe to call after (or without) family_intents_v6.install_diverse_families;
    specs whose semantic_family_id already exists in the current builder output
    are skipped, never duplicated.
    """
    if getattr(_fd, _INSTALL_FLAG, False):
        return {"already_installed": True}

    previous_build = _fd.build_family_specs
    benign_extras = extra_benign_specs(benign_domains_per_intent)
    weak_extras = extra_weak_label_specs(
        extra_domains=weak_label_extra_domains, weak_labels=weak_labels
    )

    def build_family_specs_with_v7() -> List[FamilySpec]:
        specs = list(previous_build())
        existing_ids = {spec.semantic_family_id for spec in specs}
        added = 0
        for spec in benign_extras + weak_extras:
            if spec.semantic_family_id in existing_ids:
                continue
            existing_ids.add(spec.semantic_family_id)
            specs.append(spec)
            added += 1
        if len(existing_ids) != len(specs):
            raise RuntimeError("v7 install produced duplicate semantic family IDs")
        return specs

    _fd.build_family_specs = build_family_specs_with_v7
    setattr(_fd, _INSTALL_FLAG, True)

    return {
        "already_installed": False,
        "benign_domains_per_intent": benign_domains_per_intent,
        "weak_label_extra_domains": weak_label_extra_domains,
        "weak_labels": list(weak_labels),
        "new_benign_core_intents": len(ROUTINE_BENIGN_INTENTS_V7),
        "new_benign_family_specs": len(benign_extras),
        "new_weak_label_family_specs": len(weak_extras),
    }
