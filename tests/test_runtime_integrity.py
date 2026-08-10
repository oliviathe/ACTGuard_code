import io
import sys
import unittest
from pathlib import Path
from unittest import mock

import check_project
import guard
import prepare_input


class RuntimeInputTests(unittest.TestCase):
    def test_guard_reads_multiline_json_from_stdin(self):
        source = io.StringIO('{\n  "id": "multiline"\n}\n')
        with mock.patch.object(sys, "stdin", source):
            self.assertEqual(guard.load_input("-")["id"], "multiline")

    def test_prepare_input_reads_multiline_text_from_stdin(self):
        source = io.StringIO("first line\nsecond line\n")
        with mock.patch.object(sys, "stdin", source):
            self.assertEqual(
                prepare_input.load_value("-"), "first line\nsecond line\n"
            )

    def test_guard_rejects_oversized_stdin(self):
        with mock.patch.object(guard, "MAX_RAW_INPUT_CHARS", 8), mock.patch.object(
            sys, "stdin", io.StringIO("x" * 9)
        ):
            with self.assertRaisesRegex(ValueError, "input exceeds"):
                guard.load_input("-")

    def test_prepare_input_rejects_oversized_file(self):
        input_path = mock.Mock()
        input_path.stat.return_value.st_size = 9
        with mock.patch.object(prepare_input, "MAX_RAW_INPUT_BYTES", 8), mock.patch.object(
            prepare_input, "Path", return_value=input_path
        ):
            with self.assertRaisesRegex(ValueError, "input exceeds"):
                prepare_input.load_value("large.txt")


class CheckProjectIntegrityTests(unittest.TestCase):
    def test_colab_project_directory_requires_manifest_even_when_missing(self):
        project_dir = Path("bundle") / "project_files"
        with mock.patch.object(Path, "cwd", return_value=project_dir):
            detected = check_project.find_release_root()
        self.assertIsNotNone(detected)
        release_root, variant = detected
        self.assertEqual(release_root.name, "bundle")
        self.assertEqual(variant, "colab")

    def test_packaged_validation_uses_closed_world_manifest(self):
        release_root = Path("release-root")
        with mock.patch.object(
            check_project, "find_release_root", return_value=(release_root, "colab")
        ), mock.patch.object(
            check_project,
            "validate_release_manifest",
            return_value={"files": [], "release_id": "test"},
        ) as validate:
            self.assertTrue(check_project.validate_packaged_release())
        validate.assert_called_once_with(
            release_root, expected_variant="colab", strict_files=True
        )

    def test_manifest_failure_stops_before_package_code_or_tests(self):
        with mock.patch.object(
            sys,
            "argv",
            [
                "check_project.py",
                "--skip-training",
                "--output-dir",
                "unused-output",
            ],
        ), mock.patch.object(
            check_project, "validate_packaged_release", return_value=False
        ), mock.patch.object(
            check_project, "compile_python_files", return_value=True
        ) as compile_python, mock.patch.object(
            check_project, "compile_notebook", return_value=True
        ) as compile_notebook, mock.patch.object(
            check_project, "run_step", return_value=True
        ) as run_step, mock.patch.object(
            Path, "mkdir"
        ) as mkdir:
            self.assertEqual(check_project.main(), 1)
        mkdir.assert_not_called()
        compile_python.assert_not_called()
        compile_notebook.assert_not_called()
        run_step.assert_not_called()


if __name__ == "__main__":
    unittest.main()
