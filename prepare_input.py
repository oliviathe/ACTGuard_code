import argparse
import json
from pathlib import Path
import sys
from typing import Any

from gemini_fallback import prepare_detection_input


MAX_RAW_INPUT_BYTES = 8 * 1024 * 1024
MAX_RAW_INPUT_CHARS = 8 * 1024 * 1024


def load_value(path: str) -> Any:
    if path == "-":
        text = sys.stdin.read(MAX_RAW_INPUT_CHARS + 1)
    else:
        input_path = Path(path)
        if input_path.stat().st_size > MAX_RAW_INPUT_BYTES:
            raise ValueError(f"input exceeds {MAX_RAW_INPUT_BYTES} bytes")
        text = input_path.read_text(encoding="utf-8")
    if len(text) > MAX_RAW_INPUT_CHARS:
        raise ValueError(f"input exceeds {MAX_RAW_INPUT_CHARS} characters")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare raw, malformed, or incomplete input for the final detector. "
            "Gemini is only used when enabled and semantic fields are missing."
        )
    )
    parser.add_argument("--input", required=True, help="Input file, or '-' for stdin.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    toggle = parser.add_mutually_exclusive_group()
    toggle.add_argument(
        "--gemini-fallback",
        dest="gemini_fallback",
        action="store_true",
        help="Enable Gemini fallback regardless of .env.",
    )
    toggle.add_argument(
        "--no-gemini-fallback",
        dest="gemini_fallback",
        action="store_false",
        help="Disable Gemini fallback and use the current deterministic path.",
    )
    parser.set_defaults(gemini_fallback=None)
    args = parser.parse_args()

    prepared = prepare_detection_input(
        load_value(args.input), enabled=args.gemini_fallback
    )
    text = json.dumps(prepared, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
