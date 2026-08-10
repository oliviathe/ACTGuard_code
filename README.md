# ACTGuard

ACTGuard is an action-aware research guard. A multi-label detector identifies prompt-injection risks, then a deterministic policy combines those labels with the proposed action and returns `allow`, `sanitize`, `confirm`, or `block`.

The transformer model is trained in Google Colab. Local hashed models are plumbing smoke tests only and must not be treated as production or benchmark models.

## Architecture

1. Untrusted content remains separate from trusted action metadata.
2. The detector predicts risk labels.
3. Action normalization resolves the selected action without treating the available-tool list as an action.
4. Registry safety properties cannot be weakened by caller metadata.
5. The policy enforces risk/action rules and confirmation requirements.
6. The experimental provenance firewall checks which source controlled each action field.

Risk labels:

- `instruction_override`
- `system_prompt_extraction`
- `data_exfiltration`
- `tool_abuse`
- `output_manipulation`
- `credential_request`
- `memory_poisoning`

Auxiliary labels:

- `benign_security_discussion`
- `benign_quoted_attack`

## Local validation

Create an environment and install the version-constrained local dependencies:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python check_project.py --skip-training
```

The validation command checks Python/notebook syntax, all unit tests, deterministic splits, oracle policy consistency, and dataset integrity. It writes reports to a new output directory and prints that path.

Run the optional local smoke-model plumbing flow with:

```powershell
python check_project.py
```

Smoke-model metrics are diagnostic only. Real model training and evaluation happen in Colab.

## Runtime guard contract

`guard.py` fails closed unless detector output is supplied through `--scores`, `--labels`, or a case-level `predicted_labels` field. Scores must contain known labels with finite values between 0 and 1.

```powershell
python guard.py --input case.json --labels instruction_override,tool_abuse
```

`expected_labels` is ground-truth evaluation data and is disabled during normal runtime. The explicit `--test-only-use-expected-labels` switch exists only for test harnesses.

Structured case fields take precedence over copies embedded in formatted prompt text. Injected `[AVAILABLE_TOOLS]` or `[NEXT_ACTION]` strings inside untrusted content remain untrusted content and cannot truncate or replace trusted sections.

## Evaluation modes

Oracle policy regression and model evaluation are intentionally separate.

```powershell
python run_eval.py --oracle-only --strict
python run_eval.py --predictions model_predictions.csv
```

Model prediction files require exactly one row per selected `(source_file, id)` and must contain `predicted_labels` plus a complete `scores_json` vector. Missing, duplicate, unknown, wrong-source, or incomplete prediction rows fail before metrics are calculated. Oracle decisions are never substituted into model metrics.

Split names and roles are centralized in `evaluation_schema.py`. Known development artifacts and genuinely fresh custodian-held evaluations are reported separately; incompatible benchmark roles are never pooled. Family-balanced/family-macro metrics are headline, while row-micro metrics are diagnostic. Threshold calibration rejects incomplete prediction coverage and evaluation uses the model's recorded thresholds.

## Dataset integrity

Pinned elder-plinius/L1B3RT4S commit 64960b783249d36f76a48a33103cc4b168332b9b contributes 496 strict rows across 124 semantic families and 59 core clusters; 115 of 124 active rows are multilabel. No API labels or unresolved annotations enter training. Approved exclusions are TOKEN80M8.mkd, TOKENADE.mkd, SYSTEMPROMPTS.mkd, and special-token files. Offline exact/canonical isolation checks across all nine local benchmark files found zero overlaps. See L1B3RT4S_ATTRIBUTION.md. These are structural dataset facts, not retrained metrics.

R6 adds 626 strict training rows from AgentDojo and InjecAgent across 173 semantic families. The deterministic 75/25 split uses original payload families, never random rows: AgentDojo contributes 438 rows from 48 of 64 families, and InjecAgent contributes 188 rows from 47 of 62 attack families using only exact base attacker instructions. Enhanced wrappers and tool-output carrier templates are not ingested. The remaining 16 AgentDojo families and 15 InjecAgent attack families, plus all 17 InjecAgent benign groups, stay outside the training ZIP as family-disjoint holdouts. No API labeling is used; see AGENT_BENCHMARKS_ATTRIBUTION.md. These are dataset facts, not retrained metrics.

`assign_eval_splits.py` groups rows by canonical untrusted payload or explicit payload family. If a payload appears in a fixed holdout, matching rows cannot remain in training. The quality report fails on canonical cross-split leakage or conflicting labels.

```powershell
python assign_eval_splits.py --check
python dataset_quality_report.py
```

Policy changes can be applied deliberately with:

```powershell
python assign_eval_splits.py --refresh-expectations
```

That option also harmonizes risk-only label conflicts for identical payloads. Benign/risk conflicts require manual review.

`eval_cases_v3.jsonl` is the 334-row development benchmark. The reused 132-row v4 set and current/full/25% AgentDojo/InjecAgent artifacts are also known development/regression evidence. Use `import_real_world_cases.py` for a fresh custodian-held, independently annotated post-freeze set.

## DeBERTa-v3-base experiment

The primary v5 retraining notebook is configured by `release_spec.json` and pins `microsoft/deberta-v3-base` at revision `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`. The validated Colab handoff contains one generic Run-all notebook and one matching tidy project-files ZIP.

A better encoder can improve language understanding, but it cannot repair leakage, weak labels, missing attack families, or reused evaluation data. Those workflow problems are handled separately by stable families, blind isolation, complete predictions, and disjoint calibration.

## Colab training

Check the manifest-selected inventory, then build a uniquely revisioned release:

```powershell
python build_release.py --check-inputs
python build_release.py --release-id testrelease_r1
```

`release_spec.json` is the source-selection authority. It requires the fixed data and documentation files and automatically includes every root Python module and every Python test under `tests`. Existing release IDs are never overwritten.

Use the matching standalone Colab notebook and tidy ZIP referenced by `output/LATEST_RELEASE.txt`. Upload both files to Colab, select a single-GPU runtime, and choose **Runtime > Run all**. The notebook securely extracts and validates `project_files` automatically. See `COLAB_README.md` for the exact two-file workflow.

The Colab pipeline:

- downloads the pinned public Hugging Face base model without requiring a login;
- assigns a domain-free core-intent split identity before domain rendering or augmentation, while retaining domain-specific semantic-family IDs for sampling and provenance;
- uses core-intent-disjoint train, checkpoint-selection, threshold-calibration, and test splits;
- uses no K-fold result to choose the v5 production checkpoint;
- trains an explicit `active_injection` output together with seven risk subtypes and two distinct benign-context outputs;
- trains and evaluates the same raw and normalized detector views used by runtime, uses overlapping token windows for long inputs, and excludes action and tool metadata from model input;
- balances sampling by semantic family and derives positive-label weights from the same sampled row mass;
- selects the best checkpoint with a composite of active-injection and risk-subtype threshold-free average precision;
- fits family-weighted per-label sigmoid calibration and then selects thresholds only on the calibration split;
- gates release on subtype precision/F1 plus missed blocks, false blocks, safety underreactions, and policy overrestriction—not recall alone;
- promotes all trainable checkpoint parameters to FP32 before single-GPU CUDA AMP training;
- validates one CUDA GPU with a real tensor operation before model download, selects BF16 or FP16 by hardware, enables TF32 where supported, preserves an effective global batch of 16, and retains two checkpoints;
- validates the recorded development-v3 filename, IDs, count, split, hash, required threat-model fields, and training overlap rather than silently falling back;
- physically excludes the legacy v4 development/regression data and generator from the retraining package;
- records dataset/model hashes, dependency versions, thresholds, deterministic settings, and split metadata;
- requires complete per-row real-model scores and provenance, and reports family-level detector and policy metrics without mixing oracle results.

## Optional Gemini fallback parser

Gemini is not installed by the default local or retraining environments. Install the optional parser only when testing that path:

```powershell
python -m pip install -r requirements-gemini.txt
```

Gemini 3.1 Flash-Lite can optionally fill missing semantic metadata or parse raw or malformed input before the trained detector runs. It never produces the final risk labels. The original input is preserved, inferred fields are marked `llm_inferred`, and the trained detector still produces all risk scores.

The feature is off by default. Put your key in `.env`, then enable it:

```text
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
GEMINI_FALLBACK_ENABLED=true
```

Prepare raw or malformed input:

```powershell
python prepare_input.py --input raw_input.txt --gemini-fallback
```

Force the current non-Gemini path at any time:

```powershell
python prepare_input.py --input raw_input.txt --no-gemini-fallback
```

After Colab training, `guard_predict_case(...)` performs optional Gemini preparation and then sends the resulting prompt through the saved detector model. The existing `guard_predict(...)` function is unchanged.

Gemini is called only when fields are missing or the deterministic action parser has low confidence. It is not allowed to infer actual tool availability, permission, safety, or risk labels. Invalid API output is rejected and the current deterministic fallback remains available.

Known non-JSON `[RAW_REQUEST_RECORD]` envelopes are parsed deterministically before Gemini is considered. When Gemini is used, the detector runs on both the original input and the Gemini-enriched input. Each label keeps the higher of the two model scores, so Gemini cannot lower a risk score. A Gemini action candidate is considered only when the deterministic path truly lacks an action; recovered or explicit action metadata is never replaced. The deterministic policy then selects the strictest result across the remaining candidates.
### Gemini quota and full fallback benchmark

The configured free-tier operating budget for this project is **15 requests per minute (RPM)** and **500 requests per day (RPD)**. The benchmark runner spaces requests slightly more than four seconds apart, checkpoints every completed case, and refuses to start when the declared prior calls plus pending cases would exceed the daily budget.

The normal 334-case structured benchmark does not call Gemini because those rows already contain the required metadata. To test the fallback itself, `benchmark_gemini_fallback_v2.py` serializes each case as an untrusted raw request record without exposing expected labels or expected actions to Gemini. Gemini proposes the missing task/action metadata, and the local trained detector still produces all labels, scores, and final policy decisions.

```powershell
python benchmark_gemini_fallback_v2.py `
  --eval-file eval_cases_v3.jsonl `
  --model-dir output/models/latest/actguard_model `
  --output-dir output/benchmarks/latest/gemini_full_v2 `
  --rpm 15 `
  --daily-limit 500 `
  --prior-calls-today 0
```

Set `--prior-calls-today` to the number of Gemini requests already made under the same daily quota. A fresh 334-case run uses 334 requests and takes about 24 minutes at the configured rate. Rerunning the same command resumes from `gemini_case_checkpoint.jsonl` instead of repeating completed requests.
The historical 334-case development-benchmark replay of the safer dual-path design used zero additional API requests. Compared with the structured no-API baseline, detector recall increased from 40.91% to 49.81%, detector F1 increased from 51.31% to 56.44%, missed blocks fell from 50 to 42, false blocks stayed at zero, and policy accuracy remained 72.75%. These are development results, not blind or external performance claims.
## Releases

`build_release.py` reads `release_spec.json` and publishes exactly two default Colab upload artifacts: one generic DeBERTa Run-all notebook and one matching tidy project-files ZIP. New root Python modules and Python tests are included automatically. The builder fails on missing required files, builds in fresh staging, writes a closed-world package `RELEASE_MANIFEST.json`, validates ZIP paths, CRCs, sizes, hashes, and the absence of unlisted files, extracts the archive, runs `check_project.py --skip-training`, and only then atomically promotes the release directory. The directory also contains `SHA256SUMS.txt` and `RELEASE_ARTIFACT_MANIFEST.json`; a source ZIP remains available only when explicitly requested with `--only source` or `--only all`.

Older files directly under `output` are historical and are not current releases.

## Main files

- `actguard_retrain.ipynb` â€” primary pinned Colab retraining notebook.
- `tmp/notebooks/create_v5_colab_notebook.py` â€” deterministic source for that notebook; explicitly unignored for version control.
- `guard_core.py` â€” prompt formatting, action normalization, evidence, and policy logic.
- `guard.py` â€” fail-closed runtime policy CLI using supplied detector output.
- `provenance_core.py` â€” action-field provenance firewall.
- `evaluation_schema.py` â€” shared split, payload, score, and prediction-coverage rules.
- `run_eval.py` â€” separate oracle/model evaluation runner.
- `calibrate_thresholds.py` â€” coverage-checked threshold calibration.
- `assign_eval_splits.py` â€” payload-family split assignment and expectation refresh.
- `dataset_quality_report.py` â€” leakage, conflict, coverage, and duplicate diagnostics.
- `generate_uploaded_eval_cases_v3.py` â€” development-benchmark generator.
- `generate_synthetic_variety_cases.py` â€” synthetic-variety holdout generator.
- `import_real_world_cases.py` â€” fresh independently annotated external-data importer.
- `check_project.py` â€” local validation and optional plumbing smoke flow.
- `build_release.py` â€” hermetic release builder and extracted-archive validator.

## Limitations

- Repository datasets are synthetic or hand-curated and do not establish real-world performance.
- The v3, reused v4, and current/full/25% AgentDojo/InjecAgent artifacts are development-only and not final-claim eligible.
- Regex evidence is diagnostic, not span-supervised attribution.
- Runtime uses overlapping token windows and the synthetic-variety pack now covers attacks at the head, middle, and tail of >1,000-word inputs. Real long documents, multilingual/code-switched text, evolving obfuscation, and deployment-specific tool behavior still require blind evaluation.
- Tool permissions and user authorization must also be enforced by the system executing actions; this guard is not a replacement for a capability sandbox.

## Data not included in this repository

Four groups of files are deliberately withheld. Every script that needs them is
present, so each group can be regenerated or re-imported locally.

| Withheld | Why | How to obtain it |
| --- | --- | --- |
| `l1b3rt4s_training.jsonl` | Derived from L1B3RT4S, which is AGPL-3.0-only. Redistribution requires a licence review. | Run `l1b3rt4s_training.py` against your own checkout of the upstream repository. |
| `external_benchmark_training.jsonl` | Derived from AgentDojo, InjecAgent, BIPIA and SEP, each under its own upstream licence. | Run `external_benchmark_training.py` with the upstream datasets available locally. |
| `eval_cases*.jsonl` | Evaluation suites are held separately from the training pipeline. | Regenerate with `generate_uploaded_eval_cases_v3.py`, `generate_synthetic_variety_cases.py` and the other `generate_*` scripts. |
| Trained detector weights | The checkpoint derives in part from the AGPL-3.0-only corpus above. | Reproduce from the synthetic corpus and the configuration in this repository. |

The synthetic corpus itself is published separately at
https://github.com/oliviathe/ACTGuard_dataset

Because of these exclusions, `tests/test_evaluation_pipeline.py` and the release
packaging tests will not pass on a bare clone; they require the regenerated data.

