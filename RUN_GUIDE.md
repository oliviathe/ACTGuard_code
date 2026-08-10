# ACTGuard - Run Guide

> **Evaluation evidence correction:** `eval_cases_blind_v4.jsonl` (132 cases), the full/current AgentDojo and InjecAgent imports, and their current 25% family holdouts are known development/regression artifacts (`headline_claim_eligible: false`). None is sealed or final-claim eligible. Only a fresh custodian-held post-freeze set that has not influenced model, threshold, policy, or reporting choices may support a final claim. Report equal-family/family-macro metrics as headline; row-micro metrics are diagnostic only. AgentDojo/InjecAgent results here are offline detector/policy projections, not official dynamic benchmark scores.

This package contains the source, tests, evaluation inputs, and Colab training workflow. It excludes old models, checkpoints, caches, and generated benchmark reports.

## Local validation

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python check_project.py --skip-training
```

This checks source and notebook syntax, unit tests, split rules, evaluation-artifact isolation, oracle policy regression, and dataset quality. It does not train the real model.

## Colab

Use the matching standalone notebook and tidy ZIP from the newest release directory. Upload both to Colab, disconnect and delete any previously used runtime, reconnect to a fresh single-GPU runtime, and choose **Runtime > Run all**; do not unzip the ZIP manually. Hugging Face login is not required for the pinned public model. Google Drive may request permission when mounted.

- `actguard_colab_<release-id>.ipynb`: primary DeBERTa-v3-base CUDA GPU Run-all notebook.
- `actguard_colab_tidy_<release-id>.zip`: matching project modules, tests, requirements, and data.

The v5 Run-all workflow creates four fixed, domain-free core-intent-disjoint partitions: training, threshold-free checkpoint selection, threshold calibration, and synthetic testing. It does not use K-fold to choose the production model. It expands every case into runtime-matching detector views and overlapping token windows, balances row mass by semantic family, selects checkpoints with composite active/risk average precision, and gates subtype precision plus policy safety outcomes. It promotes model parameters to FP32, validates one CUDA GPU with a real tensor operation before model download, uses BF16 or FP16 CUDA AMP according to hardware support, preserves an effective global batch of 16, and retains two checkpoints. Invalid coverage, isolation, API signatures, benchmark identity, package integrity, or CUDA execution stops before fitting.
`eval_cases_v3.jsonl`, reused v4, and current/full/25% AgentDojo/InjecAgent artifacts are development-only. Physical absence from this retraining package does not restore blindness. Final claims require a fresh, independently collected and annotated custodian-held set first revealed after model, threshold, policy, and report choices are frozen.

The retraining notebook makes no Gemini API calls and default installs omit Gemini packages. For the optional post-training metadata-parser experiment only, install `requirements-gemini.txt`; the trained model remains the final detector.
Outputs are written under:

```text
/content/drive/MyDrive/ACTGuard/runs/<timestamp>
```

## Integrity

Preflight the source inventory without creating a release:

```powershell
python build_release.py --check-inputs
```

`release_spec.json` includes required project files plus every root Python module and Python test. Every release uses a unique revision in its filenames, includes a closed-world `RELEASE_MANIFEST.json`, and publishes `SHA256SUMS.txt` plus `RELEASE_ARTIFACT_MANIFEST.json`. Archive member count, entry size, expanded size, and compression ratio are bounded. Extracted `check_project.py` requires a strict closed-world manifest before executing package code or tests. Verify the ZIP hash before sharing it.
