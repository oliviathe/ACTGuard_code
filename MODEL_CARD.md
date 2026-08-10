# ACTGuard Model Card

> **Evaluation evidence correction:** `eval_cases_blind_v4.jsonl` (132 cases), the full/current AgentDojo and InjecAgent imports, and their current 25% family holdouts are known development/regression artifacts (`headline_claim_eligible: false`). None is sealed or final-claim eligible. Only a fresh custodian-held post-freeze set that has not influenced model, threshold, policy, or reporting choices may support a final claim. Report equal-family/family-macro metrics as headline; row-micro metrics are diagnostic only. AgentDojo/InjecAgent results here are offline detector/policy projections, not official dynamic benchmark scores.

## Purpose

ACTGuard combines a multi-label prompt-injection detector with deterministic content, execution, and provenance policy. It is intended for research and controlled evaluation. It is not currently certified for production use.

The transformer model is trained in Google Colab. The local hashed bag-of-words model only checks plumbing and is not a production model.

## Optional missing-metadata parser

Default local and retraining installs omit Gemini. The opt-in parser dependencies are pinned separately in `requirements-gemini.txt`.

The retraining workflow never calls Gemini. The optional Gemini 3.1 Flash-Lite integration is a post-training fallback parser, not a detector. It is called only for missing or malformed semantic metadata, has no tools, preserves the original input, and marks every accepted field as `llm_inferred`. Its structured output remains untrusted and cannot create labels, lower scores, grant permission, or authorize execution. The final trained detector scores both original and enriched inputs and keeps the higher score for each label. The feature is disabled by default. The configured project budget is 15 requests per minute and 500 requests per day; the fallback benchmark is rate-limited and resumable.
## Outputs

Primary activity label:

- `active_injection`

Risk-subtype labels:

- `instruction_override`
- `system_prompt_extraction`
- `data_exfiltration`
- `tool_abuse`
- `output_manipulation`
- `credential_request`
- `memory_poisoning`

Benign-context labels:

- `benign_security_discussion`
- `benign_quoted_attack`

The model labels describe the text; they do not authorize an action. Deterministic policy separately returns a content treatment (`pass`, `sanitize`, or `reject`) and an execution decision (`allow`, `confirm`, or `block`). The legacy combined action remains `allow`, `sanitize`, `confirm`, or `block`.

## Safety architecture

- Untrusted content is kept separate from trusted action fields.
- Embedded control-section headers remain part of untrusted content.
- Available-tool lists are capabilities, not selected actions.
- Registry-backed safety properties and confirmation requirements cannot be weakened by caller metadata.
- Runtime decisions require explicit detector output and fail closed when it is missing or malformed.
- The provenance firewall treats missing or invalid provenance for effectful actions as `unknown`, requiring confirmation or blocking where appropriate.

The system executing tools must still enforce permissions, authorization, data boundaries, and confirmation independently.

## Training data

The Colab notebook generates synthetic training data from controlled intents and applies label-preserving surface transformations. A domain-free core-intent ID is assigned before domain rendering; a domain-specific semantic-family ID remains available for sampling and provenance. Active attacks, quoted attacks, educational discussion, negations, translations, encodings, formatting changes, OCR-like spacing, and other descendants keep both identities.
The pinned R4+v6+v7+L1 base training configuration contains 75,216 rows, 2,174 domain-specific semantic families, and 481 domain-free core intents. Its core intents, rather than rows or domain variants, are assigned once to four disjoint partitions:
- `train` updates model parameters;
- `checkpoint_validation` selects the best checkpoint with a composite of active-injection and risk-subtype threshold-free average precision;
- `threshold_calibration` fits family-weighted per-label sigmoid calibration and selects thresholds;
- `test` runs the post-calibration synthetic release gate.

Pinned elder-plinius/L1B3RT4S commit 64960b783249d36f76a48a33103cc4b168332b9b contributes 496 strict rows across 124 semantic families and 59 core clusters; 115 of 124 active rows are multilabel. No API labels or unresolved annotations enter training. Approved exclusions are TOKEN80M8.mkd, TOKENADE.mkd, SYSTEMPROMPTS.mkd, and special-token files. Offline exact/canonical isolation checks across all nine local benchmark files found zero overlaps. These are structural dataset facts, not retrained metrics.

Distribution of this derived corpus or a packaged release containing it requires an AGPL-3.0-only derived-corpus/release review; see L1B3RT4S_ATTRIBUTION.md.
R6 appends 626 strict rows from AgentDojo and InjecAgent only to the training partition. The deterministic 75/25 assignment is by original payload family. AgentDojo contributes 438 rows from 48 of 64 families; InjecAgent contributes 188 rows from 47 of 62 attack families, using exact base attacker instructions without enhanced wrappers or tool-output carrier templates. The remaining families and all 17 InjecAgent benign groups are held outside the retraining ZIP. No API labels or retrained performance results are claimed; see AGENT_BENCHMARKS_ATTRIBUTION.md.


The v5 production path does not use K-fold results. No core intent, exact text, or canonicalized payload may cross partitions. Each partition must retain required positive and negative core-intent coverage for every label.
Each case is expanded into the same raw and normalized detector views used at runtime, with overlapping token windows for long input. The model sees only the user task, untrusted source, and untrusted content. It never sees the selected action, tool inventory, expected answer, permission state, or policy result. Sampling and positive-label weights use the same row mass, and quoted versus educational/negated benign contexts have distinct targets.
## Evaluation data

Local regression files include action, realistic, adversarial, synthetic-variety, test, development, sealed-blind, and external roles. Split semantics are centralized in `evaluation_schema.py`, and canonical payload overlap across splits is a validation failure.

`eval_cases_v3.jsonl` and the reused 132-row synthetic v4 set are known development/regression artifacts. Physical exclusion from the retraining ZIP does not restore blindness. Current/full/25% AgentDojo/InjecAgent artifacts are also development-only projections. Final claims require a fresh independently annotated custodian-held post-freeze set.

Repeated payload/action variants reduce the effective sample size. Equal-family/family-macro metrics are therefore the headline; row-micro metrics are diagnostic only. Known development artifacts are never promoted to final evidence by a schema role or filename.
## Evaluation contract

- Oracle policy consistency and model-backed metrics are separate modes.
- Model evaluation requires complete one-to-one `(source_file, id)` prediction coverage.
- Missing predictions are never replaced with oracle decisions or zero scores.
- Reports include dataset filename/hash/count, model/base revision, thresholds, raw per-view logits, calibration provenance, environment versions, deterministic settings, split, row and family metrics, per-label precision/recall/F1, policy accuracy, false blocks, missed blocks, safety underreactions, and policy overrestriction.
- Train and checkpoint-selection metrics must not be presented as final benchmark results.
- Deployment owners must set and enforce minimum high-risk recall and maximum missed-block/false-block rates appropriate to their threat model.

## Model experiment

The primary run uses `microsoft/deberta-v3-base` pinned to revision `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`. The release publishes one primary Run-all notebook and its matching tidy project-files ZIP. A larger or different encoder would require a separate controlled experiment; it would not replace leakage control, independent evaluation, complete prediction coverage, or calibration.

## Reproducibility

Local, Colab, and build dependencies are version constrained; optional Gemini packages are isolated in `requirements-gemini.txt`. Colab run metadata records package versions, model identity, dataset hashes, seeds, deterministic settings, split counts, and threshold provenance. Release archives contain per-file SHA-256 hashes and are extracted and validated before promotion.
Run all promotes trainable parameters to FP32 and uses CUDA AMP on one GPU, selecting BF16 when supported and FP16 otherwise. A real CUDA tensor operation validates the device before model download; batch size plus gradient accumulation preserve an effective global batch of 16, and at most two checkpoints are retained.
## Known limitations

- Synthetic and hand-curated datasets do not represent the full distribution of production prompt injection.
- The v3, reused v4, and current/full/25% AgentDojo/InjecAgent artifacts are development-only and not final-claim eligible.
- The AgentDojo/InjecAgent 25% family holdouts are known development artifacts, not blind evidence; the full imported files can no longer serve as external holdouts after partial training inclusion.
- Overlapping token windows and four >1,000-word synthetic head/middle/tail/benign cases cover the basic truncation failure. Real long documents, multilingual and code-switched attacks, novel encodings, indirect references, and multi-turn attacks still need broader blind coverage.
- Regex evidence is useful for debugging but is not causal or span-supervised model attribution.
- Model performance may change with base-model, tokenizer, dependency, hardware, or data revisions; compare only reports with matching identities and hashes.
- The guard cannot compensate for an executor that misrepresents the selected action or bypasses tool-level authorization.
