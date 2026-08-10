import json
import sys
import shutil
import uuid
from contextlib import contextmanager
import unittest
import zipfile
from unittest import mock
from pathlib import Path

import build_release
import release_integrity
from release_integrity import safe_extract_zip, validate_release_manifest


ROOT = Path(__file__).resolve().parents[1]
TEST_SCRATCH_ROOT = ROOT / "test_scratch"
EXTRACTED_RELEASE_ROOT = (
    ROOT.parent
    if (ROOT.parent / "RELEASE_MANIFEST.json").is_file()
    else None
)


@contextmanager
def writable_temp_directory():
    TEST_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    path = TEST_SCRATCH_ROOT / f"release_test_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield str(path)
    finally:
        if path.exists():
            shutil.rmtree(path)

SEALED_COLAB_EXCLUSIONS = {
    "eval_cases_blind_v4.jsonl",
    "sealed_blind_holdout_v4_manifest.json",
    "generate_sealed_blind_holdout_v4.py",
    "tests/test_sealed_blind_holdout.py",
}


class ReleaseSourceSelectionTests(unittest.TestCase):
    def test_real_spec_includes_every_nonsealed_root_module_and_test(self):
        selected = {
            path.relative_to(ROOT).as_posix()
            for path in build_release.project_files(False)
        }
        root_modules = {
            path.relative_to(ROOT).as_posix() for path in ROOT.glob("*.py")
        }
        tests = {
            path.relative_to(ROOT).as_posix()
            for path in (ROOT / "tests").rglob("*.py")
        }
        expected = (root_modules | tests) - SEALED_COLAB_EXCLUSIONS
        self.assertTrue(expected <= selected)
        self.assertTrue(SEALED_COLAB_EXCLUSIONS.isdisjoint(selected))
        self.assertIn("release_spec.json", selected)
        self.assertNotIn("actguard.ipynb", selected)
        self.assertNotIn("actguard_retrain.ipynb", selected)
        if EXTRACTED_RELEASE_ROOT is not None:
            manifest = json.loads(
                (EXTRACTED_RELEASE_ROOT / "RELEASE_MANIFEST.json").read_text(
                    encoding="utf-8"
                )
            )
            packaged_paths = {entry["path"] for entry in manifest["files"]}
            self.assertIn("actguard_colab.ipynb", packaged_paths)
            for forbidden in SEALED_COLAB_EXCLUSIONS:
                self.assertFalse(
                    any(
                        item == forbidden or item.endswith("/" + forbidden)
                        for item in packaged_paths
                    ),
                    forbidden,
                )
        else:
            source_selected = {
                path.relative_to(ROOT).as_posix()
                for path in build_release.project_files(True)
            }
            self.assertIn("actguard_retrain.ipynb", source_selected)
            self.assertIn("generate_sealed_blind_holdout_v4.py", source_selected)
            self.assertIn("tests/test_sealed_blind_holdout.py", source_selected)

    def test_retraining_zip_and_notebook_exclude_all_sealed_v4_material(self):
        spec = build_release.load_release_spec()
        self.assertTrue(
            {"eval_cases_blind_v4.jsonl", "sealed_blind_holdout_v4_manifest.json"}
            .isdisjoint(spec["required_files"])
        )
        self.assertEqual(
            set(spec["colab_exclude_files"]),
            {
                "generate_sealed_blind_holdout_v4.py",
                "tests/test_sealed_blind_holdout.py",
            },
        )
        if EXTRACTED_RELEASE_ROOT is not None:
            packaged_text = (
                EXTRACTED_RELEASE_ROOT / "actguard_colab.ipynb"
            ).read_text(encoding="utf-8")
            manifest = json.loads(
                (EXTRACTED_RELEASE_ROOT / "RELEASE_MANIFEST.json").read_text(
                    encoding="utf-8"
                )
            )
            member_names = {entry["path"] for entry in manifest["files"]}
        else:
            source_notebook = build_release.source_notebook_path().read_text(
                encoding="utf-8"
            )
            for forbidden in SEALED_COLAB_EXCLUSIONS:
                self.assertNotIn(forbidden, source_notebook)

            with writable_temp_directory() as temporary:
                root = Path(temporary)
                stage = root / "colab"
                project_dir = stage / "project_files"
                project_dir.mkdir(parents=True)
                build_release.copy_project_files(project_dir, include_notebook=False)
                packaged_notebook = stage / "actguard_colab.ipynb"
                build_release.build_colab_notebook(
                    packaged_notebook,
                    "sealed_exclusion_test",
                )
                build_release.write_stage_manifest(
                    stage,
                    "sealed_exclusion_test",
                    "colab",
                )
                archive_path = root / "colab.zip"
                build_release.create_zip(stage, archive_path)
                with zipfile.ZipFile(archive_path, "r") as archive:
                    member_names = set(archive.namelist())
                    packaged_text = archive.read(
                        "actguard_colab.ipynb"
                    ).decode("utf-8")

        for forbidden in SEALED_COLAB_EXCLUSIONS:
            self.assertFalse(
                any(
                    name == forbidden or name.endswith("/" + forbidden)
                    for name in member_names
                ),
                forbidden,
            )
            self.assertNotIn(forbidden, packaged_text)

    def test_globs_automatically_pick_up_new_root_modules_and_tests(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            spec = {
                "schema_version": 1,
                "notebook": "actguard.ipynb",
                "required_files": ["release_spec.json", "README.md"],
                "include_globs": ["*.py", "tests/**/*.py"],
            }
            (root / "release_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            (root / "README.md").write_text("release", encoding="utf-8")
            (root / "actguard.ipynb").write_text("{}", encoding="utf-8")
            (root / "new_module.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_new_module.py").write_text(
                "import unittest\n", encoding="utf-8"
            )
            selected = {
                path.relative_to(root).as_posix()
                for path in build_release.project_files(False, root=root)
            }
            self.assertIn("new_module.py", selected)
            self.assertIn("tests/test_new_module.py", selected)

    def test_missing_required_file_fails_preflight(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            spec = {
                "schema_version": 1,
                "notebook": "actguard.ipynb",
                "required_files": ["release_spec.json", "missing.md"],
                "include_globs": ["*.py", "tests/**/*.py"],
            }
            (root / "release_spec.json").write_text(json.dumps(spec), encoding="utf-8")
            (root / "actguard.ipynb").write_text("{}", encoding="utf-8")
            (root / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "tests").mkdir()
            (root / "tests" / "test_module.py").write_text(
                "import unittest\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(FileNotFoundError, "missing.md"):
                build_release.project_files(False, root=root)

    def test_release_request_rejects_unsafe_revision_and_variant(self):
        with self.assertRaisesRegex(ValueError, "release_id"):
            build_release.validate_release_request("../overwrite", ["colab"])
        with self.assertRaisesRegex(ValueError, "Unsupported release variants"):
            build_release.validate_release_request("testrelease_r1", ["unknown"])


    def test_generated_colab_bootstrap_is_valid_and_closed_world(self):
        setup_cell = build_release.colab_setup_cell()
        source = setup_cell.source
        compile(source, "generated-colab-bootstrap", "exec")
        self.assertEqual(setup_cell.id, "setup-project-files")
        self.assertIn("shutil.rmtree(destination)", source)
        self.assertIn("MAX_ARCHIVE_MEMBERS", source)
        self.assertIn("ZIP entry size exceeds limit", source)
        self.assertIn("ZIP expanded size exceeds limit", source)
        self.assertIn("ZIP compression ratio exceeds limit", source)
        self.assertLess(source.index("ZIP member count exceeds limit"), source.index("shutil.rmtree(destination)"))
        self.assertIn("Symbolic-link ZIP member is not allowed", source)
        self.assertIn("actual_paths != expected_paths", source)
        self.assertIn("Release manifest inventory mismatch", source)

    def test_local_requirements_include_the_build_dependency(self):
        local_requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        build_requirements = (ROOT / "requirements-build.txt").read_text(
            encoding="utf-8"
        )
        self.assertIn("-r requirements-build.txt", local_requirements.splitlines())
        self.assertIn("nbformat==5.10.4", build_requirements.splitlines())
        self.assertNotIn("nbclient", build_requirements)

    def test_default_release_is_one_notebook_and_one_tidy_zip(self):
        with mock.patch.object(sys, "argv", ["build_release.py"]):
            args = build_release.parse_args()
        self.assertEqual(args.only, "colab")
        builder_source = (ROOT / "build_release.py").read_text(encoding="utf-8")
        self.assertNotIn("distilbert_baseline", builder_source)


class ReleaseIntegrityTests(unittest.TestCase):
    def test_release_directory_manifest_lists_only_upload_artifacts(self):
        with writable_temp_directory() as temporary:
            artifact_root = Path(temporary)
            notebook = artifact_root / "actguard_colab_testrelease_r1.ipynb"
            archive = artifact_root / "actguard_colab_tidy_testrelease_r1.zip"
            notebook.write_text("{}", encoding="utf-8")
            archive.write_bytes(b"zip-placeholder")
            build_release.write_artifact_manifest(
                artifact_root,
                "testrelease_r1",
                ["colab"],
                [notebook, archive],
            )
            manifest = json.loads(
                (artifact_root / "RELEASE_ARTIFACT_MANIFEST.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["variants"], ["colab"])
            self.assertEqual(
                {entry["path"] for entry in manifest["upload_artifacts"]},
                {notebook.name, archive.name},
            )

    def make_stage(self, root: Path) -> Path:
        stage = root / "stage"
        stage.mkdir()
        (stage / "release_spec.json").write_text(
            '{"schema_version": 1}\n', encoding="utf-8"
        )
        (stage / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
        build_release.write_stage_manifest(stage, "testrelease_r1", "colab")
        return stage

    def test_manifest_is_closed_world_and_hash_checked(self):
        with writable_temp_directory() as temporary:
            stage = self.make_stage(Path(temporary))
            manifest = validate_release_manifest(stage, "colab", strict_files=True)
            self.assertEqual(manifest["format_version"], 1)
            self.assertEqual(manifest["source_spec"]["path"], "release_spec.json")
            extra = stage / "unlisted.py"
            extra.write_text("UNLISTED = True\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "extra=.*unlisted.py"):
                validate_release_manifest(stage, "colab", strict_files=True)
            extra.unlink()
            (stage / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                validate_release_manifest(stage, "colab", strict_files=True)

    def test_safe_extract_rejects_parent_path(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            archive_path = root / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../escape.py", "bad")
            with self.assertRaisesRegex(ValueError, "Unsafe release path"):
                safe_extract_zip(archive_path, root / "extract")

    def test_safe_extract_bounds_member_count(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            archive_path = root / "many.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("one.txt", "1")
                archive.writestr("two.txt", "2")
            with mock.patch.object(release_integrity, "MAX_ARCHIVE_MEMBERS", 1):
                with self.assertRaisesRegex(ValueError, "member count"):
                    safe_extract_zip(archive_path, root / "extract")

    def test_safe_extract_bounds_entry_and_total_expanded_bytes(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            archive_path = root / "large.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("one.txt", "1234")
                archive.writestr("two.txt", "5678")
            with mock.patch.object(release_integrity, "MAX_ARCHIVE_ENTRY_BYTES", 3):
                with self.assertRaisesRegex(ValueError, "entry size"):
                    safe_extract_zip(archive_path, root / "entry")
            with mock.patch.object(
                release_integrity, "MAX_ARCHIVE_EXPANDED_BYTES", 7
            ):
                with self.assertRaisesRegex(ValueError, "expanded size"):
                    safe_extract_zip(archive_path, root / "total")

    def test_safe_extract_bounds_compression_ratio_before_cleaning(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            archive_path = root / "compressed.zip"
            with zipfile.ZipFile(
                archive_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.writestr("repeated.txt", "A" * 4096)
            destination = root / "extract"
            destination.mkdir()
            marker = destination / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            with mock.patch.object(
                release_integrity, "MAX_ARCHIVE_COMPRESSION_RATIO", 2.0
            ):
                with self.assertRaisesRegex(ValueError, "compression ratio"):
                    safe_extract_zip(archive_path, destination, clean=True)
            self.assertTrue(marker.is_file())

    def test_revisioned_zip_is_never_overwritten(self):
        with writable_temp_directory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "file.txt").write_text("content", encoding="utf-8")
            destination = root / "actguard_colab_tidy_testrelease_r1.zip"
            build_release.create_zip(source, destination)
            with self.assertRaises(FileExistsError):
                build_release.create_zip(source, destination)


if __name__ == "__main__":
    unittest.main()
