import inspect
import json
import re
import unittest
from pathlib import Path

import nbformat
from transformers import Trainer, TrainingArguments


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_CANDIDATES = (
    ROOT / "actguard_retrain.ipynb",
    ROOT.parent / "actguard_colab.ipynb",
)
NOTEBOOK_PATH = next(
    (candidate for candidate in NOTEBOOK_CANDIDATES if candidate.is_file()),
    NOTEBOOK_CANDIDATES[0],
)
BUILDER_PATH = ROOT / "tmp" / "notebooks" / "create_v5_colab_notebook.py"


def cell_source(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


class ColabNotebookV5IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
        cls.cells = list(cls.notebook.cells)
        cls.code_cells = [cell for cell in cls.cells if cell.cell_type == "code"]
        cls.code = "\n\n".join(cell_source(cell) for cell in cls.code_cells)
        cls.ids = [cell.id for cell in cls.cells]
        cls.index = {cell.id: index for index, cell in enumerate(cls.cells)}

    def test_notebook_and_builder_exist_and_cells_are_clean(self):
        self.assertTrue(NOTEBOOK_PATH.is_file())
        if NOTEBOOK_PATH.parent == ROOT:
            self.assertTrue((ROOT / "build_release.py").is_file())
        else:
            self.assertTrue((ROOT.parent / "RELEASE_MANIFEST.json").is_file())
        self.assertTrue(all(self.ids))
        self.assertEqual(len(self.ids), len(set(self.ids)))
        for cell in self.code_cells:
            self.assertIsNone(cell.execution_count)
            self.assertEqual(cell.outputs, [])

    def test_code_cells_compile_except_colab_magics(self):
        for cell in self.code_cells:
            source = cell_source(cell)
            sanitized = "".join(
                "pass\n" if line.lstrip().startswith(("%", "!")) else line
                for line in source.splitlines(keepends=True)
            )
            compile(sanitized, f"{NOTEBOOK_PATH.name}:{cell.id}", "exec")

    def test_secure_two_file_bootstrap_is_first_code_cell(self):
        if NOTEBOOK_PATH.parent == ROOT:
            self.skipTest("secure bootstrap is injected by build_release.py")
        first = self.code_cells[0]
        self.assertEqual(first.id, "setup-project-files")
        source = cell_source(first)
        for marker in (
            "actguard_colab_tidy_*.zip",
            "archive.testzip()",
            "safe_extract_release",
            "validate_extracted_manifest",
            "RELEASE_MANIFEST.json",
            "MAX_ARCHIVE_MEMBERS",
            "MAX_ARCHIVE_ENTRY_BYTES",
            "MAX_ARCHIVE_EXPANDED_BYTES",
            "MAX_ARCHIVE_COMPRESSION_RATIO",
            "member.file_size",
            "member.compress_size",
            "Colab ZIP bootstrap: ready",
        ):
            self.assertIn(marker, source)
        all_cell_text = "\n".join(cell_source(cell) for cell in self.cells)
        self.assertIn("Upload this notebook and the matching tidy Colab ZIP", all_cell_text)
        self.assertNotIn("upload project_files", self.code.casefold())

    def test_bounded_dependencies_gpu_runtime_and_public_model_download(self):
        install = cell_source(self.cells[self.index["install-dependencies"]])
        self.assertIn("%pip install -q -r {requirements_colab_path}", install)
        self.assertIn("%pip check", install)
        self.assertNotIn("%pip install -q -U", install)
        requirements = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
        for pin in (
            "transformers==5.13.0",
            "huggingface-hub==1.22.0",
            "datasets==5.0.0",
            "accelerate==1.14.0",
            "sentencepiece==0.2.1",
        ):
            self.assertIn(pin, requirements)
        self.assertIn("torch.cuda.is_available()", install)
        self.assertIn("torch.cuda.device_count() != 1", install)
        self.assertIn('cuda_smoke = torch.ones(1, device="cuda")', install)
        self.assertIn("CUDA GPU smoke test: passed", install)
        self.assertNotRegex(self.code, r"torch_xla|PJRT_|TPU_")

        login = cell_source(self.cells[self.index["hugging-face-login"]])
        self.assertIn("login: not required", login)
        self.assertNotIn("huggingface_login", login)
        self.assertNotIn("token=", login)
    def test_all_preflights_run_before_login_and_download(self):
        login_index = self.index["hugging-face-login"]
        model_index = self.index["load-base-model"]
        for preflight_id in (
            "configure-run",
            "validate-data-contract",
            "validate-development-benchmark",
            "persist-preflight",
        ):
            self.assertLess(self.index[preflight_id], login_index)
        self.assertLess(login_index, model_index)
        preflight = cell_source(self.cells[self.index["validate-data-contract"]])
        self.assertIn("build_family_dataset", preflight)
        self.assertIn("validate_dataset_splits", preflight)
        self.assertIn('SPLIT_REPORT["family_overlap_count"] != 0', preflight)
        self.assertIn('SPLIT_REPORT["core_intent_overlap_count"] != 0', preflight)
        self.assertIn('SPLIT_REPORT["exact_text_overlap_count"] != 0', preflight)

    def test_pinned_deberta_and_adaptive_cuda_contract(self):
        configure = cell_source(self.cells[self.index["configure-run"]])
        model = cell_source(self.cells[self.index["load-base-model"]])
        trainer = cell_source(self.cells[self.index["construct-trainer"]])
        self.assertEqual(self.notebook.metadata.get("accelerator"), "GPU")
        self.assertIn('MODEL_NAME = "microsoft/deberta-v3-base"', configure)
        self.assertRegex(configure, r'MODEL_REVISION = "[0-9a-f]{40}"')
        self.assertIn('MODEL_PROFILE = "deberta_v3_base_v5_gpu"', configure)
        self.assertIn('EXPERIMENT_TAG = "deberta_v3_base_v5_gpu_retrain"', configure)
        self.assertIn("TRAIN_BATCH_SIZE = 8", configure)
        self.assertIn("GRADIENT_ACCUMULATION_STEPS = 2", configure)
        self.assertIn("EVAL_BATCH_SIZE = 16", configure)
        self.assertIn("USE_BF16 = bool(torch.cuda.is_bf16_supported())", configure)
        self.assertIn("USE_FP16 = bool(not USE_BF16)", configure)
        self.assertIn("ALLOW_TF32", configure)
        self.assertIn("DATALOADER_WORKERS = 2", configure)
        self.assertIn("DATALOADER_PIN_MEMORY = True", configure)
        self.assertIn("revision=MODEL_REVISION", model)
        self.assertIn("MODEL.float()", model)
        self.assertIn("trainable_dtypes != {torch.float32}", model)
        self.assertIn("fp16=USE_FP16", trainer)
        self.assertIn("bf16=USE_BF16", trainer)
        self.assertIn("tf32=ALLOW_TF32", trainer)
        self.assertIn("torch_empty_cache_steps=EMPTY_CACHE_STEPS", trainer)
        self.assertIn("dataloader_num_workers=DATALOADER_WORKERS", trainer)
        self.assertIn("dataloader_pin_memory=DATALOADER_PIN_MEMORY", trainer)
        self.assertIn('TRAINER.args.device.type != "cuda"', trainer)
        self.assertIn('device.type != "cuda"', trainer)
        signature = inspect.signature(TrainingArguments)
        for parameter in (
            "eval_strategy",
            "save_strategy",
            "label_names",
            "tf32",
            "torch_empty_cache_steps",
        ):
            self.assertIn(parameter, signature.parameters)
        trainer_signature = inspect.signature(Trainer)
        self.assertIn("compute_loss_func", trainer_signature.parameters)
        self.assertIn("processing_class", trainer_signature.parameters)
    def test_training_and_every_evaluation_path_use_multiview_detector_inputs(self):
        tokenization = cell_source(self.cells[self.index["tokenize-family-datasets"]])
        trainer = cell_source(self.cells[self.index["construct-trainer"]])
        prediction = trainer
        calibration = trainer
        self.assertIn('views = model_detection_views(row["detector_text"])', tokenization)
        self.assertIn('"semantic_family_id": row["semantic_family_id"]', tokenization)
        self.assertIn('"core_intent_id": row["core_intent_id"]', tokenization)
        self.assertIn("return_overflowing_tokens=True", tokenization)
        self.assertIn("overflow_to_sample_mapping", tokenization)
        self.assertIn("stride=WINDOW_STRIDE", tokenization)
        self.assertIn('padding="max_length"', tokenization)
        self.assertIn("aggregate_checkpoint_case_predictions", trainer)
        self.assertIn("aggregate_view_logits", tokenization)
        self.assertIn("CHECKPOINT_WINDOW_VIEW_NAMES", trainer)
        self.assertIn("predict_case_views", prediction)
        self.assertIn('score_type="logit"', prediction)
        self.assertIn('padding="max_length"', prediction)
        self.assertIn("return_overflowing_tokens=True", prediction)
        self.assertIn("overflow_to_sample_mapping", prediction)
        self.assertIn("window_scores", prediction)
        self.assertIn("for window_start in range(0, len(owners), batch_size)", prediction)
        self.assertIn("window_batch", prediction)
        self.assertIn("np.concatenate(logit_chunks", prediction)
        self.assertIn("CALIBRATION_RAW_LOGITS = predict_rows_multiview", calibration)
        self.assertIn('input_contract"] != "detector_text_multiview_v1"', calibration)
        self.assertIn('view_aggregation"] != "max_logit_per_label"', calibration)

    def test_family_balancing_weighted_loss_and_threshold_free_selection(self):
        tokenization = cell_source(self.cells[self.index["tokenize-family-datasets"]])
        trainer = cell_source(self.cells[self.index["construct-trainer"]])
        self.assertIn("family_sample_weights", tokenization)
        self.assertIn("family_positive_weights", tokenization)
        self.assertIn("FamilyBalancedTrainer", trainer)
        self.assertIn("make_weighted_bce_loss", trainer)
        self.assertIn("make_family_metric_fn", trainer)
        self.assertIn(
            'metric_for_best_model="eval_checkpoint_composite_average_precision"',
            trainer,
        )
        self.assertIn('row["core_intent_id"]', trainer)
        self.assertIn("Thresholds are not used for checkpoint selection", trainer)
        self.assertNotIn("macro_f1", trainer.casefold())

    def test_splits_have_separate_jobs_and_test_is_not_used_for_selection(self):
        source = self.code
        synthetic_gate = cell_source(self.cells[self.index["construct-trainer"]])
        self.assertIn('FAMILY_SPLITS["train"]', source)
        self.assertIn('FAMILY_SPLITS["checkpoint_validation"]', source)
        self.assertIn('FAMILY_SPLITS["threshold_calibration"]', source)
        self.assertIn('FAMILY_SPLITS["test"]', source)
        self.assertIn('"used_for": "threshold_free_checkpoint_selection_only"', source)
        self.assertIn('"used_for"] = "post_calibration_synthetic_test_diagnostic_only"', source)
        self.assertIn('"missed_block": "missed_blocks"', synthetic_gate)
        self.assertIn("policy_outcomes=TEST_POLICY_OUTCOMES", synthetic_gate)
        trainer_prefix = source[: source.index("TRAIN_RESULT = TRAINER.train()")]
        self.assertNotIn('FAMILY_SPLITS["test"]', trainer_prefix)

    def test_v3_is_isolated_diagnostic_and_hash_locked(self):
        preflight = cell_source(self.cells[self.index["validate-development-benchmark"]])
        development = cell_source(self.cells[self.index["construct-trainer"]])
        self.assertIn("EXPECTED_DEVELOPMENT_V3_COUNT = 334", preflight)
        self.assertIn(
            'EXPECTED_DEVELOPMENT_V3_SHA256 = "b6e01d18f0890672534b5e02b4a2bc257ab7f3bcd271d76ab9a0ff69dd792888"',
            preflight,
        )
        self.assertIn("cross_dataset_family_overlap", preflight)
        self.assertIn("cross_dataset_text_overlap", preflight)
        for required_field in ("desired_action", "desired_action_source", "semantic_family_id"):
            self.assertIn(f'"{required_field}"', preflight)
        self.assertIn('policy_outcomes=DEVELOPMENT_SUMMARY["overall"]', development)
        self.assertIn("development_diagnostics_not_final_blind_evidence", development)

    def test_sealed_holdout_is_physically_absent_from_retraining_notebook(self):
        for forbidden in (
            "eval_cases_blind_v4.jsonl",
            "sealed_blind_holdout_v4_manifest.json",
            "generate_sealed_blind_holdout_v4.py",
            "tests/test_sealed_blind_holdout.py",
        ):
            self.assertNotIn(forbidden, self.code)
        self.assertIn("Fresh custodian-held final evaluation data: outside this package", self.code)

    def test_export_helpers_are_defined_before_use_and_drive_export_is_complete(self):
        self.assertLess(self.index["export-helpers"], self.index["construct-trainer"])
        persistence = cell_source(self.cells[self.index["persist-preflight"]])
        self.assertIn("default=json_default", persistence)
        helpers = cell_source(self.cells[self.index["export-helpers"]])
        export = cell_source(self.cells[self.index["construct-trainer"]])
        self.assertIn("def save_model_artifact", helpers)
        self.assertIn("trainer.save_model", helpers)
        self.assertIn("def export_completed_run", helpers)
        self.assertIn("artifact_manifest.json", helpers)
        self.assertIn("shutil.copytree", helpers)
        self.assertIn("shutil.make_archive", helpers)
        self.assertIn("fresh_custodian_evaluation_performed", export)
        self.assertIn("fresh_custodian_evaluation_required", export)
        self.assertIn("Run all complete", export)

    def test_gpu_uses_validated_single_device_and_main_only_writes(self):
        worker = cell_source(self.cells[self.index["construct-trainer"]])
        launch = cell_source(self.cells[self.index["launch-gpu-training"]])
        install = cell_source(self.cells[self.index["install-dependencies"]])
        self.assertIn("def gpu_training_worker():", worker)
        self.assertIn("if is_main_process:", worker)
        self.assertIn("TRAINER.accelerator.wait_for_everyone()", worker)
        self.assertIn("torch.cuda.device_count() != 1", install)
        self.assertIn('TRAINER.args.device.type != "cuda"', worker)
        self.assertIn("gpu_training_worker()", launch)
        self.assertNotIn("notebook_launcher", launch)
        self.assertNotIn("xmp.spawn", launch)
    def test_runtime_metadata_contract_and_full_prediction_provenance_are_used(self):
        save = cell_source(self.cells[self.index["construct-trainer"]])
        development = save
        self.assertIn("validate_transformer_metadata", save)
        self.assertIn("validate_transformer_config", save)
        self.assertIn("save_model_artifact", save)
        self.assertIn("predict_cases", development)
        self.assertIn("write_predictions", development)
        self.assertIn("run_eval.py", development)


if __name__ == "__main__":
    unittest.main()
