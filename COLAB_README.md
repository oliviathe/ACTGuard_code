# ACTGuard - Colab Retraining

> **Evaluation evidence correction:** `eval_cases_blind_v4.jsonl` (132 cases), the full/current AgentDojo and InjecAgent imports, and their current 25% family holdouts are known development/regression artifacts (`headline_claim_eligible: false`). None is sealed or final-claim eligible. Only a fresh custodian-held post-freeze set that has not influenced model, threshold, policy, or reporting choices may support a final claim. Report equal-family/family-macro metrics as headline; row-micro metrics are diagnostic only. AgentDojo/InjecAgent results here are offline detector/policy projections, not official dynamic benchmark scores.

The real transformer is trained in Google Colab. Local smoke models only test plumbing and are not production results.

## Two-file Run all workflow

Use these matching files from the newest validated `output/release/<release-id>` directory:

```text
actguard_colab_<release-id>.ipynb
actguard_colab_tidy_<release-id>.zip
```

The standalone notebook above is the single primary pinned **Microsoft DeBERTa-v3-base** single-GPU CUDA retraining workflow. The matching tidy ZIP supplies its project modules, tests, requirements, and data files.

In Colab:

1. Upload or open one notebook.
2. Upload the matching tidy ZIP to `/content`.
3. Select a GPU runtime.
   If this Colab session previously ran another training notebook, disconnect and delete the runtime first, then reconnect to a fresh single-GPU runtime.
4. Choose **Runtime > Run all**.

Do not unzip the archive and do not upload `project_files` separately. The first cell checks the ZIP CRC and paths, extracts it, verifies every file against `RELEASE_MANIFEST.json`, mounts Drive, and selects `project_files` automatically.

Hugging Face login is not required because the pinned base model is public. Google Drive may still request permission when it is mounted.

## Primary model

```text
microsoft/deberta-v3-base
8ccc9b6f36199bec6961081d44eb72fb3f7353f3
```

The release deliberately keeps the upload workflow to one primary notebook and one matching tidy ZIP.

## Leakage-safe workflow

- A domain-free core-intent ID is assigned before domain rendering or augmentation; domain-specific semantic-family IDs remain available for sampling and provenance.
- Active attacks, quoted attacks, educational examples, negations, and every surface-transformed descendant keep the same family identity.
- Core intents are split once into four fixed jobs: parameter training, threshold-free checkpoint selection, threshold calibration, and post-calibration synthetic testing.
- No K-fold result is used by the v5 production retraining path.
- The split validator requires zero core-intent overlap, zero semantic-family overlap, zero exact-text overlap, and zero canonical-text overlap.
- Every partition must retain sufficient positive and negative families for every label. An impossible split fails before any model download or training.
- The 334-row v3 development benchmark is also checked for family and canonical-text overlap with the generated training corpus.
- Pinned elder-plinius/L1B3RT4S commit 64960b783249d36f76a48a33103cc4b168332b9b contributes 496 strict rows across 124 semantic families and 59 core clusters; 115 of 124 active rows are multilabel. No API labels or unresolved annotations enter training. Approved exclusions are TOKEN80M8.mkd, TOKENADE.mkd, SYSTEMPROMPTS.mkd, and special-token files. Offline exact/canonical isolation checks across all nine local benchmark files found zero overlaps. These are structural dataset facts, not retrained metrics.
- R6 appends 626 strict AgentDojo/InjecAgent rows to the training partition only. Assignment is 75/25 by original payload family: 438 AgentDojo rows from 48 of 64 families and 188 InjecAgent rows from 47 of 62 attack families. InjecAgent uses exact base attacker instructions only, not enhanced wrappers or carrier templates. The 25% family holdouts remain outside this ZIP and notebook. No API labels or retrained metrics are claimed.

## Run-all reliability controls

- The pinned current R4+v6+v7+L1+R6 configuration contains 75,842 rows, 2,347 domain-specific semantic families, and 602 core intents. The original R4+v6+v7+L1 corpus produces four deterministic, core-intent-disjoint partitions; all 626 R6 rows are appended only to training after that split.
- The detector has one explicit `active_injection` output, seven risk-subtype outputs, and two distinct benign-context outputs. Runtime and training use overlapping token windows for long inputs.
- Every training row is expanded into the same raw and normalized detector views used at runtime. Detector text contains only the user task, untrusted source, and untrusted content; action metadata and tool lists are never model inputs.
- A family-balanced sampler prevents families with many descendants or detector views from dominating training. Weighted binary cross-entropy gives extra attention to active attacks and rare positive labels.
- Checkpoint selection uses a composite of active-injection and risk-subtype average precision, which is threshold-free. Thresholds cannot influence which checkpoint wins.
- Calibration then fits a family-weighted sigmoid scale and bias for each label and selects one per-label threshold using only the calibration partition.
- Calibration fails on missing predictions, too few positive or negative families, zero predicted positives, zero true positives, non-finite values, or forbidden boundary thresholds. The release gate also requires subtype precision/F1 and safe policy outcomes.
- DeBERTa trainable parameters are explicitly promoted to FP32 before Trainer starts; CUDA AMP uses BF16 when supported and FP16 otherwise.
- The notebook requires exactly one visible CUDA GPU and runs a real CUDA tensor operation immediately after dependency checks, then preserves an effective train batch of 16.
- Token batches use fixed 512-token shapes, CUDA cache cleanup is bounded, and only two checkpoints are retained.
- The single GPU process writes reports, the final model, and Google Drive exports.
- The test partition is scored only after checkpoint selection and calibration are finished. It is never used to choose the checkpoint or thresholds.

## Evaluation roles

`eval_cases_v3.jsonl` is now the 334-row **development benchmark**. It has already influenced project decisions, so its results are diagnostic, not final blind evidence.

`eval_cases_blind_v4.jsonl` is a reused 132-row synthetic development/regression set. It remains physically excluded from this retraining ZIP and notebook, but it is no longer sealed or final-claim eligible. Current/full/25% AgentDojo/InjecAgent artifacts are also known development-only projections.

Never report train, checkpoint-selection, calibration, oracle, known development, or generated synthetic-test metrics as final external performance. Only a fresh custodian-held post-freeze set can support a final claim. Use equal-family/family-macro headline metrics and keep row-micro metrics diagnostic.

## Outputs

Each run writes to:

```text
/content/drive/MyDrive/ACTGuard/runs/<timestamp>
```

Important outputs include the generated-dataset fingerprint, split/group metadata, checkpoint metrics, per-label threshold report, test and development reports, model metadata, model directory, and model ZIP.

## Optional Gemini fallback

The retraining workflow does not call Gemini. Gemini never creates labels, selects a split, chooses a checkpoint, calibrates a threshold, or supplies an evaluation answer.

After training, Gemini 3.1 Flash-Lite can remain an optional parser only for missing or malformed metadata. It has no tools and never supplies final risk labels. Its output is untrusted: the trained detector scores both the original and enriched inputs, and each label keeps the higher score. Set `GEMINI_FALLBACK_ENABLED=false` to use the deterministic path.

The documented project limit is **15 RPM** and **500 RPD**. A 334-request fallback run takes about 24 minutes and consumes 334 daily requests; structured rows with complete metadata do not call Gemini.

Default Colab retraining does not install Gemini. Install the pinned `requirements-gemini.txt` only for the optional post-training parser experiment.
## Release verification

Every ZIP contains a closed-world `RELEASE_MANIFEST.json`; the release directory contains `SHA256SUMS.txt` and `RELEASE_ARTIFACT_MANIFEST.json`. The source inventory comes from `release_spec.json`, which automatically includes new root Python modules and Python tests. The builder rejects unsafe paths, duplicate members, hash or size mismatches, and unlisted extra files, then validates each extracted package with `check_project.py --skip-training` before publishing it. Release IDs are part of every ZIP name and are never overwritten.
