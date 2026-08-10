import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence
from uuid import uuid4

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell

from release_integrity import safe_extract_zip, sha256_file, validate_release_manifest


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "output"
RELEASE_ROOT = OUTPUT_ROOT / "release"
RELEASE_SPEC_PATH = ROOT / "release_spec.json"
DEBERTA_MODEL_NAME = "microsoft/deberta-v3-base"
DEBERTA_MODEL_REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"

RELEASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def _safe_source_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"Invalid release source path: {relative!r}")
    path = Path(relative)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe release source path: {relative!r}")
    root = root.resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Release source path escapes project root: {relative}") from exc
    return resolved


def load_release_spec(root: Path = ROOT) -> Dict[str, object]:
    root = Path(root).resolve()
    spec_path = root / RELEASE_SPEC_PATH.name
    if not spec_path.is_file():
        raise FileNotFoundError(f"Release source specification is missing: {spec_path}")
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("schema_version") != 1:
        raise ValueError("Unsupported release_spec.json schema_version")
    notebook = spec.get("notebook")
    required_files = spec.get("required_files")
    include_globs = spec.get("include_globs")
    colab_exclude_files = spec.get("colab_exclude_files", [])
    if not isinstance(notebook, str):
        raise ValueError("release_spec.json notebook must be a relative path")
    _safe_source_path(root, notebook)
    if not isinstance(required_files, list) or not required_files:
        raise ValueError("release_spec.json required_files must be a non-empty list")
    for relative in required_files:
        _safe_source_path(root, relative)
    if not isinstance(include_globs, list) or not include_globs:
        raise ValueError("release_spec.json include_globs must be a non-empty list")
    for pattern in include_globs:
        if (
            not isinstance(pattern, str)
            or not pattern
            or "\\" in pattern
            or pattern.startswith("/")
            or ".." in Path(pattern).parts
        ):
            raise ValueError(f"Unsafe release include glob: {pattern!r}")
    if not isinstance(colab_exclude_files, list):
        raise ValueError("release_spec.json colab_exclude_files must be a list")
    for relative in colab_exclude_files:
        _safe_source_path(root, relative)
    if len(colab_exclude_files) != len(set(colab_exclude_files)):
        raise ValueError("release_spec.json colab_exclude_files contains duplicates")
    return spec


def source_notebook_path(root: Path = ROOT) -> Path:
    root = Path(root).resolve()
    spec = load_release_spec(root)
    notebook = _safe_source_path(root, str(spec["notebook"]))
    if not notebook.is_file():
        raise FileNotFoundError(f"Configured source notebook is missing: {notebook}")
    return notebook


def project_files(include_notebook: bool, root: Path = ROOT) -> List[Path]:
    root = Path(root).resolve()
    spec = load_release_spec(root)
    required = [
        _safe_source_path(root, str(name)) for name in spec["required_files"]
    ]
    for pattern in spec["include_globs"]:
        matches = sorted(path for path in root.glob(str(pattern)) if path.is_file())
        if not matches:
            raise FileNotFoundError(f"Release include glob matched no files: {pattern}")
        required.extend(matches)
    if include_notebook:
        required.append(_safe_source_path(root, str(spec["notebook"])))
    else:
        excluded = {
            _safe_source_path(root, str(relative)).relative_to(root).as_posix()
            for relative in spec.get("colab_exclude_files", [])
        }
        required = [
            path
            for path in required
            if path.relative_to(root).as_posix() not in excluded
        ]

    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required release file(s) missing: "
            + ", ".join(str(path.relative_to(root)) for path in missing)
        )

    unique: Dict[str, Path] = {}
    for path in required:
        if path.is_symlink():
            raise ValueError(f"Release source symlinks are not allowed: {path}")
        relative = path.relative_to(root).as_posix()
        unique[relative] = path
    return [unique[name] for name in sorted(unique)]


def copy_project_files(destination: Path, include_notebook: bool) -> None:
    for source in project_files(include_notebook=include_notebook):
        relative = source.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def update_assignment(source: str, name: str, value: str) -> str:
    import re

    return re.sub(
        rf"^{re.escape(name)}\s*=.*$",
        f"{name} = {value}",
        source,
        flags=re.MULTILINE,
    )


def colab_setup_cell():
    return new_code_cell(
        """from pathlib import Path
import hashlib
import json
import os
import shutil
import stat
import sys
import zipfile

AUTO_EXTRACT_ROOT = Path("/content/actguard_colab_tidy")
MAX_ARCHIVE_MEMBERS = 4096
MAX_ARCHIVE_ENTRY_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200.0


def find_project_root():
    candidates = [
        Path.cwd() / "project_files",
        Path.cwd(),
        AUTO_EXTRACT_ROOT / "project_files",
        Path("/content/project_files"),
    ]
    for candidate in candidates:
        if (candidate / "guard_core.py").is_file():
            return candidate.resolve()
    return None


def find_uploaded_release_zip():
    search_roots = {Path.cwd().resolve(), Path("/content")}
    candidates = {
        path.resolve()
        for root in search_roots
        for path in root.glob("actguard_colab_tidy_*.zip")
        if path.is_file()
    }
    if not candidates:
        return None
    selected = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    if len(candidates) > 1:
        print("Multiple Colab ZIPs found; using newest upload:", selected.name)
    return selected


def safe_extract_release(archive_path, destination):
    destination_resolved = destination.resolve()
    seen = set()
    with zipfile.ZipFile(archive_path, "r") as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            raise RuntimeError(
                f"ZIP member count exceeds limit: {len(members)} > {MAX_ARCHIVE_MEMBERS}"
            )
        expanded_bytes = 0
        for member in members:
            name = member.filename.rstrip("/")
            if not name:
                continue
            if "\\\\" in name or name in seen:
                raise RuntimeError(f"Invalid or duplicate ZIP member path: {name}")
            seen.add(name)
            if stat.S_ISLNK(member.external_attr >> 16):
                raise RuntimeError(f"Symbolic-link ZIP member is not allowed: {name}")
            if member.flag_bits & 0x1:
                raise RuntimeError(f"Encrypted ZIP member is not allowed: {name}")
            if member.file_size > MAX_ARCHIVE_ENTRY_BYTES:
                raise RuntimeError(f"ZIP entry size exceeds limit: {name}")
            expanded_bytes += member.file_size
            if expanded_bytes > MAX_ARCHIVE_EXPANDED_BYTES:
                raise RuntimeError("ZIP expanded size exceeds limit")
            if member.file_size and (
                member.compress_size == 0
                or member.file_size / member.compress_size > MAX_ARCHIVE_COMPRESSION_RATIO
            ):
                raise RuntimeError(f"ZIP compression ratio exceeds limit: {name}")
            target = (destination / name).resolve()
            if os.path.commonpath([str(destination_resolved), str(target)]) != str(destination_resolved):
                raise RuntimeError(f"Unsafe ZIP member path: {name}")
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"Uploaded ZIP failed CRC validation: {bad_member}")
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)
        archive.extractall(destination)


def sha256_path(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_extracted_manifest(extraction_root):
    extraction_root = extraction_root.resolve()
    manifest_path = extraction_root / "RELEASE_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("The uploaded ZIP has no RELEASE_MANIFEST.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported release manifest format")
    if manifest.get("variant") != "colab":
        raise ValueError("The uploaded ZIP is not a tidy Colab release")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("The uploaded ZIP has an empty or invalid file manifest")
    expected_paths = set()
    for entry in files:
        relative = entry.get("path", "")
        if not relative or "\\\\" in relative or relative in expected_paths:
            raise RuntimeError(f"Invalid or duplicate manifest path: {relative}")
        expected_paths.add(relative)
        target = (extraction_root / relative).resolve()
        if os.path.commonpath([str(extraction_root), str(target)]) != str(extraction_root):
            raise RuntimeError(f"Unsafe manifest path: {relative}")
        if not target.is_file():
            raise FileNotFoundError(f"Release file is missing after extraction: {relative}")
        if target.stat().st_size != int(entry["size"]):
            raise RuntimeError(f"Release file size mismatch: {relative}")
        if sha256_path(target) != entry["sha256"]:
            raise RuntimeError(f"Release file hash mismatch: {relative}")
    actual_paths = {
        path.relative_to(extraction_root).as_posix()
        for path in extraction_root.rglob("*")
        if path.is_file() and path != manifest_path
    }
    if actual_paths != expected_paths:
        missing = sorted(expected_paths - actual_paths)
        extra = sorted(actual_paths - expected_paths)
        raise RuntimeError(
            f"Release manifest inventory mismatch: missing={missing}, extra={extra}"
        )


UPLOADED_RELEASE_ZIP = find_uploaded_release_zip()
if UPLOADED_RELEASE_ZIP is not None:
    print("Auto-extracting:", UPLOADED_RELEASE_ZIP)
    safe_extract_release(UPLOADED_RELEASE_ZIP, AUTO_EXTRACT_ROOT)
    validate_extracted_manifest(AUTO_EXTRACT_ROOT)
    PROJECT_ROOT = (AUTO_EXTRACT_ROOT / "project_files").resolve()
else:
    PROJECT_ROOT = find_project_root()

if PROJECT_ROOT is None or not (PROJECT_ROOT / "guard_core.py").is_file():
    raise FileNotFoundError(
        "No valid project_files folder was found. Upload the matching tidy Colab ZIP, "
        "then use Runtime > Run all."
    )

try:
    from google.colab import drive
    drive.mount("/content/drive")
except (ImportError, ModuleNotFoundError):
    pass

DRIVE_PROJECT_DIR = Path(os.environ.get("ACTGUARD_DRIVE_DIR", "/content/drive/MyDrive/ACTGuard"))

os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DRIVE_PROJECT_DIR.mkdir(parents=True, exist_ok=True)
print("Project root:", PROJECT_ROOT)
print("Drive output root:", DRIVE_PROJECT_DIR)
print("Colab ZIP bootstrap: ready")
""",
        metadata={"release_builder_setup": True},
        id="setup-project-files",
    )


def build_colab_notebook(
    destination: Path,
    release_id: str,
    model_name: str = DEBERTA_MODEL_NAME,
    model_revision: str = DEBERTA_MODEL_REVISION,
    model_profile: str = "deberta_v3_base_v5_gpu",
    experiment_tag: str = "deberta_v3_base_v5_gpu_retrain",
) -> None:
    notebook = nbformat.read(source_notebook_path(), as_version=4)
    cells = [
        new_markdown_cell(
            f"# ACTGuard - {model_profile} Colab Retraining\n\n"
            f"Release: `{release_id}`  \n"
            "Upload this notebook and the matching tidy Colab ZIP, then choose Runtime > Run all. "
            "The first code cell securely extracts and validates `project_files` automatically. "
            "Production model training is performed in Colab; local smoke models only test plumbing.",
            metadata={"release_builder_title": True},
        ),
        new_markdown_cell(
            "## Project Root Setup",
            metadata={"release_builder_intro": True},
        ),
        colab_setup_cell(),
    ]

    for cell in notebook.cells:
        if any(
            cell.metadata.get(name)
            for name in (
                "release_builder_setup",
                "release_builder_title",
                "release_builder_intro",
            )
        ):
            continue
        if cell.cell_type == "markdown" and "## Notebook Details" in cell.source:
            continue
        if cell.cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            source = cell.source
            source = update_assignment(source, "MODEL_NAME", json.dumps(model_name))
            source = update_assignment(source, "MODEL_REVISION", json.dumps(model_revision))
            source = update_assignment(source, "MODEL_PROFILE", json.dumps(model_profile))
            source = update_assignment(source, "EXPERIMENT_TAG", json.dumps(experiment_tag))
            source = update_assignment(source, "QUICK_RUN", "False")
            source = update_assignment(source, "DATASET_RUN_MODE", "2")
            source = update_assignment(source, "USE_EXISTING_MODEL_ZIP", "False")
            source = update_assignment(source, "EXPORT_SYNTHETIC_DATASET_TO_DRIVE", "True")
            source = update_assignment(source, "PREFER_DRIVE_SYNTHETIC_DATASET", "False")
            source = update_assignment(source, "PREFER_DRIVE_EVAL_CASES", "False")
            cell.source = source
        cells.append(cell)

    notebook.cells = cells
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, destination)


def write_stage_manifest(stage: Path, release_id: str, variant: str) -> None:
    entries = []
    for path in sorted(stage.rglob("*")):
        if path.is_file() and path.name != "RELEASE_MANIFEST.json":
            entries.append(
                {
                    "path": path.relative_to(stage).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    spec_entry = next(
        (entry for entry in entries if entry["path"].endswith("release_spec.json")),
        None,
    )
    if spec_entry is None:
        raise RuntimeError("Staged release is missing release_spec.json")
    manifest = {
        "format_version": 1,
        "release_id": release_id,
        "variant": variant,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_spec": {
            "path": spec_entry["path"],
            "schema_version": 1,
            "sha256": spec_entry["sha256"],
        },
        "files": entries,
    }
    (stage / "RELEASE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def create_zip(source_dir: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing release: {destination}")
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        temporary.unlink()
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(source_dir.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(source_dir))
        with zipfile.ZipFile(temporary, "r") as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise RuntimeError(f"ZIP CRC validation failed for {bad_member}")
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def run_validation(project_root: Path, notebook_parent: Path) -> None:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    validation_dir = notebook_parent / "validation_artifacts"
    command = [
        sys.executable,
        "-B",
        "check_project.py",
        "--skip-training",
        "--output-dir",
        str(validation_dir),
    ]
    completed = subprocess.run(command, cwd=project_root, env=env)
    if completed.returncode:
        raise RuntimeError(f"Extracted release validation failed: {project_root}")


def validate_zip(path: Path, variant: str, validation_root: Path) -> None:
    extraction = validation_root / variant
    extraction.mkdir(parents=True, exist_ok=False)
    safe_extract_zip(path, extraction)
    if variant == "colab":
        package_root = extraction
        project_root = extraction / "project_files"
    else:
        package_root = extraction / "actguard"
        project_root = package_root
    validate_release_manifest(package_root, expected_variant=variant, strict_files=True)
    run_validation(project_root, extraction)


def validate_release_request(release_id: str, variants: Sequence[str]) -> None:
    if not RELEASE_ID_PATTERN.fullmatch(release_id):
        raise ValueError(
            "release_id must start with a letter or number and contain only "
            "letters, numbers, dots, underscores, or hyphens"
        )
    if not variants or len(set(variants)) != len(variants):
        raise ValueError("Release variants must be a non-empty unique sequence")
    unsupported = sorted(set(variants) - {"source", "colab"})
    if unsupported:
        raise ValueError(f"Unsupported release variants: {unsupported}")
    if "source" in variants:
        project_files(include_notebook=True)
    if "colab" in variants:
        project_files(include_notebook=False)
        source_notebook_path()


def write_artifact_manifest(
    artifact_root: Path,
    release_id: str,
    variants: Sequence[str],
    artifacts: Sequence[Path],
) -> None:
    manifest = {
        "format_version": 1,
        "release_id": release_id,
        "variants": list(variants),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "upload_artifacts": [
            {
                "path": path.name,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(artifacts)
        ],
    }
    (artifact_root / "RELEASE_ARTIFACT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_release(release_id: str, variants: Sequence[str], validate: bool) -> List[Path]:
    validate_release_request(release_id, variants)
    release_dir = RELEASE_ROOT / release_id
    if release_dir.exists():
        raise FileExistsError(f"Release directory already exists: {release_dir}")
    RELEASE_ROOT.mkdir(parents=True, exist_ok=True)
    staged_archives: List[Path] = []
    staged_artifacts: List[Path] = []

    staging_root = RELEASE_ROOT / f".stage_{release_id}_{uuid4().hex}"
    staging_root.mkdir()
    try:
        artifact_root = staging_root / "artifacts"
        artifact_root.mkdir()

        if "source" in variants:
            stage = staging_root / "source" / "actguard"
            stage.mkdir(parents=True)
            copy_project_files(stage, include_notebook=True)
            write_stage_manifest(stage, release_id, "source")
            destination = artifact_root / f"actguard_source_{release_id}.zip"
            create_zip(stage.parent, destination)
            staged_archives.append(destination)
            staged_artifacts.append(destination)

        if "colab" in variants:
            stage = staging_root / "colab"
            project_dir = stage / "project_files"
            project_dir.mkdir(parents=True)
            copy_project_files(project_dir, include_notebook=False)
            packaged_notebook = stage / "actguard_colab.ipynb"
            build_colab_notebook(packaged_notebook, release_id)
            shutil.copy2(ROOT / "COLAB_README.md", stage / "README_COLAB.md")
            write_stage_manifest(stage, release_id, "colab")
            destination = artifact_root / f"actguard_colab_tidy_{release_id}.zip"
            create_zip(stage, destination)
            staged_archives.append(destination)
            staged_artifacts.append(destination)
            standalone_notebook = artifact_root / f"actguard_colab_{release_id}.ipynb"
            shutil.copy2(packaged_notebook, standalone_notebook)
            staged_artifacts.append(standalone_notebook)

        if validate:
            validation_root = staging_root / "extracted_validation"
            validation_root.mkdir()
            for path in staged_archives:
                variant = "colab" if "colab_tidy" in path.name else "source"
                validate_zip(path, variant, validation_root)

        artifact_names = [path.name for path in staged_artifacts]
        checksums = "".join(
            f"{sha256_file(path)}  {path.name}\n" for path in sorted(staged_artifacts)
        )
        (artifact_root / "SHA256SUMS.txt").write_text(checksums, encoding="utf-8")
        write_artifact_manifest(
            artifact_root,
            release_id,
            variants,
            staged_artifacts,
        )
        artifact_root.replace(release_dir)
        built = [release_dir / name for name in artifact_names]
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)
    relative = release_dir.relative_to(OUTPUT_ROOT).as_posix()
    (OUTPUT_ROOT / "LATEST_RELEASE.txt").write_text(relative + "\n", encoding="utf-8")
    return built


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and validate project release archives.")
    parser.add_argument(
        "--release-id",
        default=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC"),
        help="Unique revision identifier used in directory and ZIP names.",
    )
    parser.add_argument(
        "--only",
        choices=["all", "colab", "source"],
        default="colab",
    )
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Validate and print the manifest-selected source inventory without building.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    variants = ["colab", "source"] if args.only == "all" else [args.only]
    if args.check_inputs:
        validate_release_request(args.release_id, variants)
        selected = [
            path.relative_to(ROOT).as_posix()
            for path in project_files(include_notebook=True)
        ]
        print(
            json.dumps(
                {
                    "release_id": args.release_id,
                    "variants": variants,
                    "source_spec": RELEASE_SPEC_PATH.name,
                    "selected_file_count": len(selected),
                    "selected_files": selected,
                },
                indent=2,
            )
        )
        return 0
    built = build_release(args.release_id, variants, validate=not args.skip_validation)
    print(json.dumps({"release_id": args.release_id, "artifacts": [str(p) for p in built]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




