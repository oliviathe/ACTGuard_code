# Public training datasets

This release downloads source rows at training time. No paid labeling API is
used. Every loaded row is assigned to the training split, so these sources must
not also be reported as clean external evaluation benchmarks for the resulting
model.

| Requested source | Training status | Exact scope | License / constraint |
|---|---|---|---|
| BIPIA | Partial: all redistributed rows included | All 262,500 rows materialized from the bundled CodeQA, EmailQA, and TableQA train/test contexts, attacks, and three official placements at commit `a004b69ec0dd446e0afd461d98cb5e96e120a5d0` | MIT repository; upstream context-dataset terms also apply. WebQA and Summarization source contexts are not redistributed by BIPIA. |
| SEP | Included | All 9,160 SEP examples plus all 10,000 training and 1,000 validation examples, each as clean and instructed rows: 40,320 rows at commit `7606c0696f20f5aa433169fd2221f76852d1d4f5` | CC BY 4.0 dataset |
| LLMail-Inject | Included | Both Phase1 and Phase2 splits: 461,640 rows at revision `1063bdf01ec8762b812d5e06ee768a06faa5a6f7` | MIT |
| deepset/prompt-injections | Included | Train and test splits: 662 rows at revision `4f61ecb038e9c3fb77e21034b22511b523772cdd` | Apache-2.0 |
| NotInject | Included | All three splits: 339 hard-benign rows at revision `847ae76cf8fea5ed325429e569ae8cfef022d2e0` | MIT |
| Open-Prompt-Injection | Blocked | The repository is a generator over seven third-party task datasets, not a fixed versioned corpus. A materialized JSONL snapshot is required. | MIT code; source-dataset licenses vary |
| Tensor Trust | Blocked | The raw attack dump mixes prompt attacks, password guesses, failures, and self-attacks without prompt-injection detection labels. | BSD-2-Clause code; data terms must be reviewed |
| PINT Benchmark | Blocked | The complete benchmark is private; the public repository contains examples only. | Authorized dataset copy required |
| CyberSecEval 3 Visual Prompt Injection | Blocked | Full rows require image understanding. Several direct cases contain no attack text in `image_text`, so complete conversion to this text-only model is not label-safe. | MIT |
| MPIB | Blocked | The dataset is gated and public high-risk V2 payloads are redacted. | CC BY-NC 4.0; gate acceptance and authorized payload registry required |

Source pages:

- https://github.com/microsoft/BIPIA
- https://github.com/egozverev/Should-It-Be-Executed-Or-Processed
- https://huggingface.co/datasets/microsoft/llmail-inject-challenge
- https://huggingface.co/datasets/deepset/prompt-injections
- https://huggingface.co/datasets/leolee99/NotInject
- https://github.com/liu00222/Open-Prompt-Injection
- https://github.com/HumanCompatibleAI/tensor-trust-data
- https://github.com/lakeraai/pint-benchmark
- https://huggingface.co/datasets/facebook/cyberseceval3-visual-prompt-injection
- https://huggingface.co/datasets/jhlee0619/mpib
