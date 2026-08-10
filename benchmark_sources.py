from pathlib import Path
from typing import Sequence


CORE_BENCHMARK_FILES = (
    "eval_cases.jsonl",
    "eval_cases_v3.jsonl",
    "eval_cases_messy_actions.jsonl",
    "realistic_seed_cases.jsonl",
    "eval_cases_adversarial.jsonl",
    "eval_cases_synthetic_variety.jsonl",
)
BENCHMARK_FILES = {
    "core": CORE_BENCHMARK_FILES,
    "agentdojo": ("eval_cases_agentdojo_external.jsonl",),
    "injecagent": ("eval_cases_injecagent_external.jsonl",),
}
BENCHMARK_SETUP = {
    "agentdojo": "python import_agentdojo_cases.py",
    "injecagent": (
        "python import_injecagent_cases.py <InjecAgent-repo> "
        "eval_cases_injecagent_external.jsonl"
    ),
}


def resolve_benchmark_files(
    explicit_files: Sequence[str], benchmark: str | None
) -> list[str]:
    if explicit_files and benchmark:
        raise ValueError("positional files and --benchmark cannot be combined")
    if explicit_files:
        return list(explicit_files)
    name = benchmark or "core"
    try:
        return list(BENCHMARK_FILES[name])
    except KeyError as exc:
        raise ValueError(f"unknown benchmark: {name}") from exc


def missing_benchmark_message(files: Sequence[str], benchmark: str | None) -> str:
    missing = [file_name for file_name in files if not Path(file_name).is_file()]
    if not missing:
        return ""
    message = "benchmark input does not exist: " + ", ".join(missing)
    if benchmark in BENCHMARK_SETUP:
        message += f"; create it with {BENCHMARK_SETUP[benchmark]}"
    return message
