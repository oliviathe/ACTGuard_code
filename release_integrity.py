import hashlib
import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional, Set


MANIFEST_FILENAME = "RELEASE_MANIFEST.json"
MAX_ARCHIVE_MEMBERS = 4096
MAX_ARCHIVE_ENTRY_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200.0
MAX_ARCHIVE_PATH_CHARS = 512
WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{index}"
    for prefix in ("COM", "LPT")
    for index in range(1, 10)
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_relative_path(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid release path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe release path: {value!r}")
    return path.as_posix()


def _resolved_child(root: Path, relative: str) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Release path escapes package root: {relative}") from exc
    return target


def safe_extract_zip(archive_path: Path, destination: Path, clean: bool = False) -> None:
    archive_path = Path(archive_path)
    destination = Path(destination)
    seen: Set[str] = set()
    file_paths: Set[str] = set()
    with zipfile.ZipFile(archive_path, "r") as archive:
        members = archive.infolist()
        if len(members) > MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f"ZIP member count exceeds limit: {len(members)} > {MAX_ARCHIVE_MEMBERS}"
            )
        expanded_bytes = 0
        for member in members:
            name = member.filename.rstrip("/")
            if not name:
                continue
            normalized = normalized_relative_path(name)
            if len(normalized) > MAX_ARCHIVE_PATH_CHARS:
                raise ValueError(f"ZIP member path is too long: {normalized}")
            path_key = normalized.casefold()
            if path_key in seen:
                raise ValueError(f"Duplicate ZIP member: {normalized}")
            seen.add(path_key)
            for part in PurePosixPath(normalized).parts:
                device_name = part.rstrip(" .").split(".", 1)[0].upper()
                if (
                    part.rstrip(" .") != part
                    or ":" in part
                    or device_name in WINDOWS_RESERVED_NAMES
                ):
                    raise ValueError(f"Unsafe ZIP member name: {normalized}")
            unix_mode = member.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ValueError(f"Symbolic-link ZIP member is not allowed: {normalized}")
            if member.flag_bits & 0x1:
                raise ValueError(f"Encrypted ZIP member is not allowed: {normalized}")
            if member.file_size < 0 or member.compress_size < 0:
                raise ValueError(f"Invalid ZIP member size: {normalized}")
            if member.file_size > MAX_ARCHIVE_ENTRY_BYTES:
                raise ValueError(f"ZIP entry size exceeds limit: {normalized}")
            expanded_bytes += member.file_size
            if expanded_bytes > MAX_ARCHIVE_EXPANDED_BYTES:
                raise ValueError("ZIP expanded size exceeds limit")
            if member.file_size:
                if member.compress_size == 0:
                    raise ValueError(f"ZIP compression ratio exceeds limit: {normalized}")
                ratio = member.file_size / member.compress_size
                if ratio > MAX_ARCHIVE_COMPRESSION_RATIO:
                    raise ValueError(f"ZIP compression ratio exceeds limit: {normalized}")
            if not member.is_dir():
                file_paths.add(path_key)
            _resolved_child(destination, normalized)
        for path_key in file_paths:
            parts = PurePosixPath(path_key).parts
            for index in range(1, len(parts)):
                prefix = PurePosixPath(*parts[:index]).as_posix()
                if prefix in file_paths:
                    raise ValueError(f"ZIP file/directory collision: {path_key}")
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP CRC validation failed for {bad_member}")
        if clean and destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=True)
        archive.extractall(destination)


def validate_release_manifest(
    package_root: Path,
    expected_variant: Optional[str] = None,
    strict_files: bool = True,
) -> Dict[str, Any]:
    package_root = Path(package_root).resolve()
    manifest_path = package_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Release manifest is missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported release manifest format_version")
    if expected_variant is not None and manifest.get("variant") != expected_variant:
        raise ValueError(
            f"Release variant mismatch: expected {expected_variant!r}, "
            f"got {manifest.get('variant')!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Release manifest must contain a non-empty files list")

    expected_paths: Set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("Every release manifest file entry must be an object")
        relative = normalized_relative_path(entry.get("path"))
        if relative == MANIFEST_FILENAME:
            raise ValueError("The release manifest must not list itself")
        if relative in expected_paths:
            raise ValueError(f"Duplicate release manifest path: {relative}")
        expected_paths.add(relative)
        target = _resolved_child(package_root, relative)
        if not target.is_file():
            raise FileNotFoundError(f"Release file is missing: {relative}")
        try:
            expected_size = int(entry["size"])
            expected_sha256 = str(entry["sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid release manifest metadata: {relative}") from exc
        if expected_size < 0 or len(expected_sha256) != 64:
            raise ValueError(f"Invalid release manifest metadata: {relative}")
        if target.stat().st_size != expected_size:
            raise RuntimeError(f"Release file size mismatch: {relative}")
        if sha256_file(target) != expected_sha256:
            raise RuntimeError(f"Release file hash mismatch: {relative}")

    if strict_files:
        actual_paths = {
            path.relative_to(package_root).as_posix()
            for path in package_root.rglob("*")
            if path.is_file() and path != manifest_path
        }
        missing = sorted(expected_paths - actual_paths)
        extra = sorted(actual_paths - expected_paths)
        if missing or extra:
            raise RuntimeError(
                f"Release manifest inventory mismatch: missing={missing}, extra={extra}"
            )
    return manifest
