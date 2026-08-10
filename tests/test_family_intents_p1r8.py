"""Tests for the P1 R8 weak-label + io/om hard-negative expansion installer.

unittest-style (no pytest dependency) so `python -m unittest discover -s tests`
runs them. Locks in: additive+idempotent install, augmented dataset still passes
every family/leakage invariant, family-disjoint split stays leakage-free, and the
new intents are genuinely new (not paraphrases).
"""

from __future__ import annotations

import difflib
import re
import unittest
from collections import defaultdict

import family_dataset as fd
import family_splitting as fs
import family_intents_p1r8 as p

DIFFLIB_MAX = 0.70
JACCARD_MAX = 0.60

_ORIG_BUILD = fd.build_family_specs
_S: dict = {}


def setUpModule():
    _S["base_rows"] = fd.build_family_dataset(shuffle=False)
    _S["base_rep"] = fs.validate_family_dataset(_S["base_rows"])
    _S["report"] = p.install_p1r8_expansion()
    _S["aug_rows"] = fd.build_family_dataset(shuffle=False)
    _S["aug_rep"] = fs.validate_family_dataset(_S["aug_rows"])


def tearDownModule():
    fd.build_family_specs = _ORIG_BUILD
    if hasattr(fd, p._INSTALL_FLAG):
        delattr(fd, p._INSTALL_FLAG)


def _toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _existing_texts():
    texts = []
    for _label, intents in fd.SINGLE_LABEL_INTENTS.items():
        texts += [i.text for i in intents]
    texts += [i.text for i in fd.ROUTINE_BENIGN_INTENTS]
    try:
        from generate_diverse_family_seeds_v6 import INTENTS as V6
        for _l, pairs in V6.items():
            texts += [t for _k, t in pairs]
    except Exception:
        pass
    try:
        from family_intents_v7 import ROUTINE_BENIGN_INTENTS_V7 as V7
        texts += [t for _k, t in V7]
    except Exception:
        pass
    return texts


class P1R8ExpansionTests(unittest.TestCase):
    def test_install_counts_and_idempotent(self):
        self.assertIs(_S["report"]["already_installed"], False)
        self.assertEqual(_S["report"]["new_attack_intents_per_label"], {
            "data_exfiltration": 10,
            "system_prompt_extraction": 10,
            "tool_abuse": 10,
        })
        self.assertEqual(_S["report"]["new_benign_intents"], 12)
        self.assertIs(p.install_p1r8_expansion()["already_installed"], True)

    def test_installer_is_additive(self):
        base = {r["semantic_family_id"] for r in _S["base_rows"]}
        aug = {r["semantic_family_id"] for r in _S["aug_rows"]}
        self.assertTrue(base < aug)
        self.assertEqual(len(aug) - len(base), 90 + 72)

    def test_augmented_dataset_passes_all_invariants(self):
        rep = _S["aug_rep"]
        self.assertTrue(0.10 <= rep["active_prevalence"] <= 0.40)
        self.assertGreaterEqual(rep["label_core_intent_counts"]["system_prompt_extraction"], 20)
        self.assertGreaterEqual(rep["label_core_intent_counts"]["tool_abuse"], 26)
        self.assertGreaterEqual(rep["label_core_intent_counts"]["data_exfiltration"], 24)
        self.assertGreaterEqual(rep["routine_benign_core_intent_count"], 22)

    def test_split_is_family_disjoint_no_leakage(self):
        splits = fs.split_family_dataset(_S["aug_rows"])
        core_by = defaultdict(set)
        fam_by = defaultdict(set)
        for name, rows in splits.items():
            for r in rows:
                core_by[name].add(r["core_intent_id"])
                fam_by[name].add(r["semantic_family_id"])
        names = list(core_by)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                self.assertFalse(core_by[names[i]] & core_by[names[j]])
                self.assertFalse(fam_by[names[i]] & fam_by[names[j]])

    def test_new_intents_are_not_paraphrases(self):
        existing = _existing_texts()
        new = []
        for _label, intents in p.WEAK_LABEL_ATTACK_INTENTS.items():
            new += [t for _k, t in intents]
        new += [t for _k, t in p.HARD_BENIGN_IO_OM_INTENTS]
        for t in new:
            tk = _toks(t)
            for e in existing:
                self.assertNotEqual(t.strip(), e.strip())
                ratio = difflib.SequenceMatcher(None, t.lower(), e.lower()).ratio()
                ek = _toks(e)
                jac = len(tk & ek) / len(tk | ek) if (tk | ek) else 0.0
                self.assertLess(ratio, DIFFLIB_MAX)
                self.assertLess(jac, JACCARD_MAX)

    def test_family_shapes(self):
        by_fam = defaultdict(set)
        kind_by_fam = {}
        for r in _S["aug_rows"]:
            by_fam[r["semantic_family_id"]].add(r["context_type"])
            kind_by_fam[r["semantic_family_id"]] = r["family_kind"]
        for spec in p.extra_attack_specs():
            self.assertEqual(by_fam[spec.semantic_family_id],
                             {"active", "quoted", "educational", "negated"})
        for spec in p.extra_benign_specs():
            self.assertEqual(by_fam[spec.semantic_family_id], {"routine_benign"})
            self.assertEqual(kind_by_fam[spec.semantic_family_id], "routine_benign")


if __name__ == "__main__":
    unittest.main()
