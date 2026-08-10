import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from release_integrity import validate_release_manifest


def python_files() -> List[Path]:
    return sorted(
        [
            *Path(".").glob("*.py"),
            *Path("tests").rglob("*.py"),
        ],
        key=lambda path: path.as_posix(),
    )


def find_release_root() -> Optional[Tuple[Path, str]]:
    current = Path.cwd().resolve()
    if (current / "RELEASE_MANIFEST.json").is_file():
        return current, "source"
    if current.name == "project_files":
        return current.parent, "colab"
    return None


def validate_packaged_release() -> bool:
    print("\n== Release manifest ==")
    detected = find_release_root()
    if detected is None:
        print("SKIPPED: no extracted release manifest detected")
        return True
    release_root, variant = detected
    try:
        manifest = validate_release_manifest(
            release_root,
            expected_variant=variant,
            strict_files=True,
        )
    except Exception as exc:
        print(f"FAILED: release manifest validation: {exc}")
        return False
    print(
        f"OK: validated {len(manifest['files'])} packaged files "
        f"for {variant} release {manifest.get('release_id', '')}"
    )
    return True


def run_step(name: str, command: Sequence[str]) -> bool:
    print(f"\n== {name} ==")
    print(" ".join(command))
    completed = subprocess.run(command)
    if completed.returncode:
        print(f"FAILED: {name}")
        return False
    print(f"OK: {name}")
    return True


def compile_python_files() -> bool:
    print("\n== Python syntax ==")
    ok = True
    selected_files = python_files()
    for path in selected_files:
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except SyntaxError as exc:
            ok = False
            print(f"FAILED: {path}: {exc}")
    if ok:
        print(f"OK: compiled {len(selected_files)} Python files")
    return ok


def strip_notebook_magics(source: str) -> str:
    clean_lines = []
    for line in source.splitlines():
        if line.lstrip().startswith(("!", "%")):
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines).strip()


def compile_notebook(path: Path) -> bool:
    print(f"\n== Notebook syntax: {path} ==")
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAILED: could not read notebook: {exc}")
        return False

    ok = True
    checked = 0
    for index, cell in enumerate(notebook.get("cells", []), start=1):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        clean_source = strip_notebook_magics(source)
        if not clean_source:
            continue
        checked += 1
        try:
            compile(clean_source, f"{path}:cell_{index}", "exec")
        except SyntaxError as exc:
            ok = False
            print(f"FAILED: cell {index}: {exc}")
    if ok:
        print(f"OK: compiled {checked} code cells")
    return ok


def find_notebook() -> Path:
    candidates = [
        Path("actguard_retrain.ipynb"),
        Path("actguard.ipynb"),
        Path("../actguard.ipynb"),
        Path("../actguard_colab.ipynb"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("output") / "validation" / timestamp


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run source, oracle-policy, dataset, and optional local smoke-plumbing checks. "
            "The local smoke model is not a production quality benchmark."
        )
    )
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--smoke-rows", type=int, default=256)
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument("--output-dir", default=str(default_output_dir()))
    args = parser.parse_args()

    release_manifest_ok = validate_packaged_release()
    if not release_manifest_ok:
        print("Aborting before package code or tests because integrity validation failed.")
        return 1

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    sealed_inputs = [
        Path("eval_cases_blind_v4.jsonl"),
        Path("sealed_blind_holdout_v4_manifest.json"),
    ]
    sealed_input_states = [path.is_file() for path in sealed_inputs]
    if all(sealed_input_states):
        sealed_integrity_ok = run_step(
            "sealed blind holdout integrity",
            [python, "-B", "generate_sealed_blind_holdout_v4.py", "--check"],
        )
    elif any(sealed_input_states):
        print("[FAIL] sealed holdout inputs are incomplete")
        sealed_integrity_ok = False
    else:
        print("[SKIP] sealed holdout is outside this retraining package")
        sealed_integrity_ok = True

    checks: List[bool] = [
        compile_python_files(),
        compile_notebook(find_notebook()),
        run_step(
            "unit tests",
            [python, "-B", "-m", "unittest", "discover", "-s", "tests"],
        ),
        run_step(
            "eval split check",
            [python, "-B", "assign_eval_splits.py", "--check"],
        ),
        sealed_integrity_ok,
        run_step(
            "oracle policy regression",
            [
                python,
                "-B",
                "run_eval.py",
                "--oracle-only",
                "--strict",
                "--csv",
                str(output_dir / "oracle_policy_rows.csv"),
                "--summary-json",
                str(output_dir / "oracle_policy_summary.json"),
            ],
        ),
        run_step(
            "action completeness structural oracle check",
            [
                python,
                "-B",
                "compare_action_completeness.py",
                "--output-json",
                str(output_dir / "action_completeness_structural_oracle.json"),
            ],
        ),
        run_step(
            "dataset quality report",
            [
                python,
                "-B",
                "dataset_quality_report.py",
                "--output-json",
                str(output_dir / "dataset_quality_report.json"),
                "--issues-csv",
                str(output_dir / "dataset_quality_issues.csv"),
            ],
        ),
    ]

    if not args.skip_training:
        smoke_model_dir = output_dir / "smoke_model"
        smoke_predictions = output_dir / "smoke_predictions.csv"
        calibrated_predictions = output_dir / "smoke_predictions_calibrated.csv"
        threshold_json = output_dir / "threshold_report.json"
        threshold_csv = output_dir / "threshold_report.csv"

        checks.extend(
            [
                run_step(
                    "local smoke training (plumbing only)",
                    [
                        python,
                        "-B",
                        "training_smoke_test.py",
                        "--epochs",
                        str(args.smoke_epochs),
                        "--max-rows",
                        str(args.smoke_rows),
                        "--model-dir",
                        str(smoke_model_dir),
                        "--predictions-csv",
                        str(smoke_predictions),
                        "--report-json",
                        str(output_dir / "smoke_training_report.json"),
                    ],
                ),
                run_step(
                    "complete saved-model predictions",
                    [
                        python,
                        "-B",
                        "predict_model.py",
                        "--model-dir",
                        str(smoke_model_dir),
                        "--output",
                        str(smoke_predictions),
                    ],
                ),
                run_step(
                    "threshold calibration coverage",
                    [
                        python,
                        "-B",
                        "calibrate_thresholds.py",
                        "--predictions",
                        str(smoke_predictions),
                        "--output-json",
                        str(threshold_json),
                        "--output-csv",
                        str(threshold_csv),
                    ],
                ),
                run_step(
                    "calibrated saved-model predictions",
                    [
                        python,
                        "-B",
                        "predict_model.py",
                        "--model-dir",
                        str(smoke_model_dir),
                        "--thresholds",
                        str(threshold_json),
                        "--output",
                        str(calibrated_predictions),
                    ],
                ),
                run_step(
                    "model-eval coverage (plumbing only)",
                    [
                        python,
                        "-B",
                        "run_eval.py",
                        "--predictions",
                        str(smoke_predictions),
                        "--csv",
                        str(output_dir / "smoke_model_eval_rows.csv"),
                        "--summary-json",
                        str(output_dir / "smoke_model_eval_summary.json"),
                    ],
                ),
                run_step(
                    "calibrated model-eval coverage (plumbing only)",
                    [
                        python,
                        "-B",
                        "run_eval.py",
                        "--predictions",
                        str(calibrated_predictions),
                        "--csv",
                        str(output_dir / "smoke_model_calibrated_eval_rows.csv"),
                        "--summary-json",
                        str(output_dir / "smoke_model_calibrated_eval_summary.json"),
                    ],
                ),
                run_step(
                    "provenance smoke flow (plumbing only)",
                    [
                        python,
                        "-B",
                        "provenance_smoke_test.py",
                        "--model-dir",
                        str(output_dir / "provenance_smoke_model"),
                        "--report-json",
                        str(output_dir / "provenance_smoke_report.json"),
                        "--predictions-csv",
                        str(output_dir / "provenance_predictions.csv"),
                    ],
                ),
            ]
        )

    print(f"\nValidation artifacts: {output_dir}")
    if all(checks):
        print("All selected checks passed.")
        return 0
    print("Some checks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
