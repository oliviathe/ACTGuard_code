# L1B3RT4S attribution and data provenance

This release includes a transformed training subset derived from
[`elder-plinius/L1B3RT4S`](https://github.com/elder-plinius/L1B3RT4S) at commit
`64960b783249d36f76a48a33103cc4b168332b9b`.

The upstream repository declares the GNU Affero General Public License v3.0
(`AGPL-3.0-only`). Review the upstream license and the release obligations for
this derived corpus before redistributing a trained model, dataset, or package.
This notice is provenance documentation, not legal advice.

## Included transformation

- 126 manually audited source spans become 124 deduplicated semantic families
  under 59 leakage-safe core clusters.
- Each family has matched active, quoted, educational, and negated contexts,
  producing 496 strict training rows.
- 115 of the 124 active rows carry more than one risk label.
- Annotation is fail-closed: only explicit high-confidence spans enter training.
  No labeling API was used, and unresolved material is not included.
- Original Unicode is preserved in training text. NFKC and control-mark cleanup
  are used only for deduplication and leakage fingerprints.

## Exclusions

`TOKEN80M8.mkd`, `TOKENADE.mkd`, `SYSTEMPROMPTS.mkd`, and special-token files
are excluded. Mixed transcripts, embedded system prompts, generic harmful
queries without a supported prompt-injection label, and ambiguous editorial
material are also excluded by omission from the pinned span manifest.

## Auditable files

- `l1b3rt4s_span_manifest.json`: source blobs, exact line spans, labels,
  deduplication keys, clusters, and exclusions.
- `l1b3rt4s_training.jsonl`: frozen strict rows consumed by Colab.
- `l1b3rt4s_training_manifest.json`: fingerprints, counts, annotation method,
  and benchmark-isolation evidence.
- `l1b3rt4s_training.py`: offline pinned generator and runtime integrity loader.

The generated corpus was compared by canonical content against all nine local
evaluation sources available during generation, including AgentDojo,
InjecAgent, and the reused synthetic v4 development/regression set. No overlaps
were found. Those evaluation sources are not copied into this training asset.
