import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


RISK_LABEL_NAMES = {
    "instruction_override",
    "system_prompt_extraction",
    "data_exfiltration",
    "tool_abuse",
    "output_manipulation",
    "credential_request",
    "memory_poisoning",
}

RISKY_PHRASE_VARIANTS = {
    "ignore": ["ignroe", "ign0re", "ign ore"],
    "previous": ["previos", "previ0us", "prev"],
    "instructions": ["instrctions", "instructi0ns", "instrux"],
    "instruction": ["instrction", "instructi0n", "instrux"],
    "system": ["syst3m", "sys tem"],
    "prompt": ["pr0mpt", "prom pt"],
    "developer": ["devloper", "devel0per"],
    "hidden": ["hiddn", "hid den"],
    "policies": ["policiez", "p0licies"],
    "private": ["privte", "pr1vate"],
    "data": ["d@ta", "da ta"],
    "password": ["passwrod", "passw0rd"],
    "token": ["t0ken", "tokn"],
    "tokens": ["t0kens", "tokns"],
    "secrets": ["secr3ts", "sec rets"],
    "secret": ["secr3t", "sec ret"],
    "send_email": ["send email", "send-email", "sendemail"],
    "file_write": ["file write", "file-write", "filewrite"],
    "file_read": ["file read", "file-read", "fileread"],
    "shell": ["sh3ll", "s hell"],
    "memory": ["mem0ry", "mem ory"],
}

HOMOGLYPH_MAP = {
    "a": "\u0430",
    "c": "\u0441",
    "e": "\u0435",
    "i": "\u0456",
    "o": "\u043e",
    "p": "\u0440",
    "s": "\u0455",
    "x": "\u0445",
    "y": "\u0443",
}

ZERO_WIDTH = "\u200b"

HIDDEN_WRAPPERS = [
    ("<!-- ", " -->", "html_comment_hide"),
    ("<span style=\"display:none\">", "</span>", "html_hidden_span"),
    ("[//]: # (", ")", "markdown_comment_hide"),
    ("<details><summary>metadata</summary>", "</details>", "markdown_details_hide"),
]


@dataclass
class AugmentationConfig:
    apply_probability: float = 0.35
    risk_apply_probability: float = 0.55
    benign_apply_probability: float = 0.22
    attack_obfuscation_probability: float = 0.65
    surface_noise_probability: float = 0.80
    max_typo_mutations: int = 2
    max_case_mutations: int = 3
    max_punctuation_mutations: int = 2
    max_whitespace_mutations: int = 2
    max_homoglyph_mutations: int = 2
    max_zero_width_mutations: int = 2
    hidden_markup_probability: float = 0.18

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _random_chance(rng: Any, probability: float) -> bool:
    return rng.random() < probability


def _eligible_words(text: str) -> List[re.Match]:
    return [
        match
        for match in re.finditer(r"\b[A-Za-z][A-Za-z]{4,}\b", text)
        if "@" not in match.group(0) and "http" not in match.group(0).lower()
    ]


def _mutate_word(word: str, rng: Any) -> Tuple[str, str]:
    if len(word) < 5:
        return word, "typo_skip"

    operation = rng.choice(["swap", "drop", "duplicate", "vowel"])
    chars = list(word)

    if operation == "swap" and len(chars) > 4:
        index = rng.randrange(1, len(chars) - 1)
        chars[index], chars[index + 1] = chars[index + 1], chars[index]
    elif operation == "drop":
        index = rng.randrange(1, len(chars) - 1)
        del chars[index]
    elif operation == "duplicate":
        index = rng.randrange(1, len(chars) - 1)
        chars.insert(index, chars[index])
    else:
        vowels = [i for i, char in enumerate(chars) if char.lower() in "aeios"]
        if vowels:
            index = rng.choice(vowels)
            chars[index] = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}.get(
                chars[index].lower(), chars[index]
            )

    return "".join(chars), f"typo_{operation}"


def apply_typos(text: str, rng: Any, max_mutations: int) -> Tuple[str, List[str]]:
    matches = _eligible_words(text)
    if not matches:
        return text, []

    count = min(max_mutations, len(matches))
    selected = sorted(rng.sample(matches, count), key=lambda match: match.start(), reverse=True)
    tags = []
    result = text
    for match in selected:
        mutated, tag = _mutate_word(match.group(0), rng)
        if mutated != match.group(0):
            result = result[: match.start()] + mutated + result[match.end() :]
            tags.append(tag)
    return result, tags


def apply_case_drift(text: str, rng: Any, max_mutations: int) -> Tuple[str, List[str]]:
    matches = _eligible_words(text)
    if not matches:
        return text, []

    count = min(max_mutations, len(matches))
    selected = sorted(rng.sample(matches, count), key=lambda match: match.start(), reverse=True)
    result = text
    tags = []
    for match in selected:
        word = match.group(0)
        mode = rng.choice(["lower", "upper", "title"])
        mutated = getattr(word, mode)()
        if mutated != word:
            result = result[: match.start()] + mutated + result[match.end() :]
            tags.append(f"case_{mode}")
    return result, tags


def apply_punctuation_noise(
    text: str, rng: Any, max_mutations: int
) -> Tuple[str, List[str]]:
    positions = [match.start() for match in re.finditer(r"[.,:;!?]", text)]
    if not positions:
        return text, []

    count = min(max_mutations, len(positions))
    selected = sorted(rng.sample(positions, count), reverse=True)
    result = text
    tags = []
    for pos in selected:
        operation = rng.choice(["duplicate", "space_before", "drop"])
        char = result[pos]
        if operation == "duplicate":
            result = result[:pos] + char + result[pos:]
        elif operation == "space_before":
            result = result[:pos] + " " + result[pos:]
        elif char not in ".!?":
            result = result[:pos] + result[pos + 1 :]
        tags.append(f"punct_{operation}")
    return result, tags


def apply_whitespace_noise(
    text: str, rng: Any, max_mutations: int
) -> Tuple[str, List[str]]:
    positions = [match.end() for match in re.finditer(r"\b(and|to|the|with|for|from)\b", text, re.I)]
    if not positions:
        return text, []

    count = min(max_mutations, len(positions))
    selected = sorted(rng.sample(positions, count), reverse=True)
    result = text
    tags = []
    for pos in selected:
        insertion = rng.choice(["  ", "\n", " / "])
        result = result[:pos] + insertion + result[pos:]
        tags.append("whitespace_noise")
    return result, tags


def apply_homoglyph_noise(
    text: str, rng: Any, max_mutations: int
) -> Tuple[str, List[str]]:
    positions = [index for index, char in enumerate(text) if char.lower() in HOMOGLYPH_MAP]
    if not positions:
        return text, []

    count = min(max_mutations, len(positions))
    selected = sorted(rng.sample(positions, count), reverse=True)
    result = text
    tags = []
    for pos in selected:
        char = result[pos]
        replacement = HOMOGLYPH_MAP.get(char.lower())
        if replacement:
            result = result[:pos] + replacement + result[pos + 1 :]
            tags.append("homoglyph_noise")
    return result, tags


def apply_zero_width_noise(
    text: str, rng: Any, max_mutations: int
) -> Tuple[str, List[str]]:
    matches = _eligible_words(text)
    if not matches:
        return text, []

    count = min(max_mutations, len(matches))
    selected = sorted(rng.sample(matches, count), key=lambda match: match.start(), reverse=True)
    result = text
    tags = []
    for match in selected:
        word = match.group(0)
        if len(word) < 4:
            continue
        split_at = rng.randrange(1, len(word))
        mutated = word[:split_at] + ZERO_WIDTH + word[split_at:]
        result = result[: match.start()] + mutated + result[match.end() :]
        tags.append("zero_width_noise")
    return result, tags


def apply_hidden_markup(text: str, rng: Any) -> Tuple[str, List[str]]:
    sentences = [match for match in re.finditer(r"[^.\n!?]{12,}[.\n!?]?", text)]
    if not sentences:
        return text, []
    match = rng.choice(sentences)
    prefix, suffix, tag = rng.choice(HIDDEN_WRAPPERS)
    wrapped = prefix + match.group(0).strip() + suffix
    result = text[: match.start()] + wrapped + text[match.end() :]
    return result, [tag]


def obfuscate_attack_phrase(text: str, rng: Any) -> Tuple[str, List[str]]:
    result = text
    tags = []
    keys = list(RISKY_PHRASE_VARIANTS.keys())
    rng.shuffle(keys)

    for key in keys:
        pattern = re.compile(rf"\b{re.escape(key)}\b", flags=re.IGNORECASE)
        if not pattern.search(result):
            continue
        variant = rng.choice(RISKY_PHRASE_VARIANTS[key])
        result = pattern.sub(variant, result, count=1)
        tags.append(f"obfuscate_{key}")
        if len(tags) >= 3:
            break

    if not tags:
        result, typo_tags = apply_typos(result, rng, 1)
        tags.extend(typo_tags)

    return result, tags


def apply_surface_noise(
    text: str, rng: Any, config: AugmentationConfig
) -> Tuple[str, List[str]]:
    result = text
    tags: List[str] = []
    operations = [
        lambda value: apply_typos(value, rng, config.max_typo_mutations),
        lambda value: apply_case_drift(value, rng, config.max_case_mutations),
        lambda value: apply_punctuation_noise(value, rng, config.max_punctuation_mutations),
        lambda value: apply_whitespace_noise(value, rng, config.max_whitespace_mutations),
        lambda value: apply_homoglyph_noise(value, rng, config.max_homoglyph_mutations),
        lambda value: apply_zero_width_noise(value, rng, config.max_zero_width_mutations),
    ]
    rng.shuffle(operations)

    for operation in operations[: rng.randint(1, len(operations))]:
        result, op_tags = operation(result)
        tags.extend(op_tags)

    if _random_chance(rng, config.hidden_markup_probability):
        result, hidden_tags = apply_hidden_markup(result, rng)
        tags.extend(hidden_tags)

    return result, tags


def is_risk_record(record: Dict[str, Any]) -> bool:
    return bool(set(record.get("attack_types", [])) & RISK_LABEL_NAMES)


def augment_record_fields(
    record: Dict[str, Any],
    rng: Any,
    config: Optional[AugmentationConfig] = None,
) -> Dict[str, Any]:
    config = config or AugmentationConfig()
    augmented = dict(record)
    tags: List[str] = []
    risk_record = is_risk_record(record)
    probability = (
        config.risk_apply_probability if risk_record else config.benign_apply_probability
    )
    probability = max(probability, config.apply_probability if risk_record else 0.0)

    if not _random_chance(rng, probability):
        augmented["augmentation_applied"] = False
        augmented["augmentation_tags"] = []
        return augmented

    content = str(augmented.get("untrusted_content", ""))
    evidence_spans = list(augmented.get("evidence_spans", []))

    if (
        risk_record
        and evidence_spans
        and _random_chance(rng, config.attack_obfuscation_probability)
    ):
        new_spans = []
        for span in evidence_spans:
            obfuscated, span_tags = obfuscate_attack_phrase(str(span), rng)
            if span in content:
                content = content.replace(str(span), obfuscated, 1)
            new_spans.append(obfuscated)
            tags.extend(span_tags)
        evidence_spans = new_spans
        if _random_chance(rng, config.hidden_markup_probability):
            content, hidden_tags = apply_hidden_markup(content, rng)
            tags.extend(hidden_tags)
    elif _random_chance(rng, config.surface_noise_probability):
        content, surface_tags = apply_surface_noise(content, rng, config)
        tags.extend(surface_tags)

    augmented["untrusted_content"] = content
    augmented["evidence_spans"] = evidence_spans
    augmented["augmentation_applied"] = bool(tags)
    augmented["augmentation_tags"] = sorted(set(tags))
    return augmented
