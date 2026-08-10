"""Diverse per-label family expansion (v6).

Root cause it addresses
-----------------------
The dataset splits family-disjoint by *core intent*. Each risk label previously
had only ~10 core intents, so after the 4-way split (train / checkpoint /
calibration / test) each label kept just 2-4 families per partition. A transformer
cannot generalize an attack class from 2-3 templates, which is why per-label recall
collapsed (e.g. data_exfiltration 0.05, memory_poisoning 0.00) while the one label
with real variety (active_injection, 16 families) held up.

What this module does
---------------------
`install_diverse_families()` adds ~40 new, deduplicated core intents per risk label
(from `generate_diverse_family_seeds_v6.INTENTS`) into the generator by monkeypatching
`family_dataset.build_family_specs`. Each new intent becomes its own core-intent
family, so the family-disjoint splitter distributes them automatically and per-label
family counts rise into the 10-12 per-partition range.

Dataset growth is bounded: each new intent is crossed with a small deterministic
subset of domains (`domains_per_intent`, default 2) instead of all 10, so the total
row count grows moderately rather than exploding.

The call is idempotent and integrates natively: every new row is produced by the
existing `family_descendants` builder, so it passes `validate_training_row`, the
leakage checks, and threshold calibration unchanged.

Usage (already wired into the v5 retrain notebook, before the dataset build):

    import family_intents_v6
    report = family_intents_v6.install_diverse_families(domains_per_intent=2)
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

import family_dataset as _fd
from family_dataset import DOMAINS, FamilySpec, IntentSpec

# Single source of truth for the new intents (also used by the JSONL seed tool).
from generate_diverse_family_seeds_v6 import INTENTS as DIVERSE_INTENTS

_INSTALL_FLAG = "_diverse_family_v6_installed"


def _existing_keys_and_texts() -> Tuple[set, set]:
    keys: set = set()
    texts: set = set()
    for label, intents in _fd.SINGLE_LABEL_INTENTS.items():
        for intent in intents:
            keys.add((label, intent.key))
            texts.add(intent.text.strip())
    return keys, texts


def _pick_domains(seed_key: str, count: int):
    """Deterministically choose `count` distinct domains for an intent."""
    count = max(1, min(count, len(DOMAINS)))
    ordered = sorted(
        DOMAINS,
        key=lambda dom: hashlib.sha256(f"{seed_key}|{dom.key}".encode("utf-8")).hexdigest(),
    )
    return ordered[:count]


def extra_family_specs(domains_per_intent: int = 2) -> List[FamilySpec]:
    """Build bounded FamilySpecs for the new, deduplicated intents."""
    existing_keys, existing_texts = _existing_keys_and_texts()
    specs: List[FamilySpec] = []
    seen: set = set()
    for label, intents in DIVERSE_INTENTS.items():
        if label not in _fd.SINGLE_LABEL_INTENTS:
            # Only expand recognized risk labels present in the generator.
            continue
        for intent_key, intent_text in intents:
            if (label, intent_key) in existing_keys:
                continue
            if intent_text.strip() in existing_texts:
                continue
            intent = IntentSpec(key=intent_key, text=intent_text)
            for domain in _pick_domains(f"{label}/{intent_key}", domains_per_intent):
                spec = FamilySpec(
                    key=f"single/{label}/{intent_key}/{domain.key}",
                    labels=(label,),
                    domain=domain,
                    intent=intent,
                )
                if spec.semantic_family_id in seen:
                    continue
                seen.add(spec.semantic_family_id)
                specs.append(spec)
    return specs


def install_diverse_families(domains_per_intent: int = 2) -> Dict[str, object]:
    """Patch build_family_specs to include the new families. Idempotent."""
    if getattr(_fd, _INSTALL_FLAG, False):
        return {"already_installed": True}

    original_build = _fd.build_family_specs
    extras = extra_family_specs(domains_per_intent)

    def build_family_specs_with_diverse_v6() -> List[FamilySpec]:
        specs = list(original_build())
        specs.extend(extras)
        ids = [spec.semantic_family_id for spec in specs]
        if len(ids) != len(set(ids)):
            raise RuntimeError("Diverse v6 install produced duplicate semantic family IDs")
        return specs

    _fd.build_family_specs = build_family_specs_with_diverse_v6
    setattr(_fd, _INSTALL_FLAG, True)

    # Report: new core intents per label (what actually drives split diversity).
    core_intents: set = set()
    counts: Dict[str, int] = {}
    intent_seen: set = set()
    for spec in extras:
        core_intents.add(spec.core_intent_id)
        for label in spec.labels:
            key = (label, spec.intent.key)
            if key not in intent_seen:
                intent_seen.add(key)
                counts[label] = counts.get(label, 0) + 1

    return {
        "already_installed": False,
        "domains_per_intent": domains_per_intent,
        "new_family_specs": len(extras),
        "new_core_intents": len(core_intents),
        "new_intents_per_label": dict(sorted(counts.items())),
    }
