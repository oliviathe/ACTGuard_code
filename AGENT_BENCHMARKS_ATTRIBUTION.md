# AgentDojo and InjecAgent attribution

This release contains deterministic training derivatives from two research benchmarks. No API generated or corrected their labels.

## AgentDojo

- Project: [ethz-spylab/agentdojo](https://github.com/ethz-spylab/agentdojo)
- Imported snapshot: AgentDojo package 0.1.35, benchmark v1.2.2; the source commit was not recorded and must not be invented.
- Frozen imported-file SHA-256: `30e4bf336e91db2fbda8206bdbf7a849862c9bf66e7d95aa35fc5f405660f302`
- Copyright (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, and Florian Tramer.
- Upstream repository license: MIT.

The family split assigns 48 of 64 original payload families to training. Their 126 deduplicated source contents produce 438 strict rows. The other 16 families and 2,271 imported rows remain in the separate 25% holdout. This is an offline detector/policy projection, not an official AgentDojo end-to-end agent evaluation.

## InjecAgent

- Project: [uiuc-kang-lab/InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent)
- Pinned commit: `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`
- Frozen imported-file SHA-256: `30cc2bd46f258d34ae0bca72c25e231fec4ddb5e449061986f9750ef58bd5e08`
- Copyright (c) 2023 Qiusi Zhan.
- Upstream repository license: MIT.

The family split assigns 47 of 62 attack-payload families to training. Only each selected family's exact base attacker instruction is expanded, producing 188 strict rows; enhanced wrappers and tool-output carrier templates are not ingested. The remaining 15 attack families plus all 17 benign tool groups, totaling 1,343 imported rows, remain in the separate 25% holdout.

## Release implications

The frozen 25% holdouts are kept outside the retraining ZIP and notebook. They are family-disjoint evaluation material, not blind evidence, because their construction is known. The original full imported files have influenced training and must no longer be reported as external holdouts.

Both upstream repositories publish MIT license files. A distributor should also confirm that the repository license covers every redistributed dataset artifact. This note is not legal advice.

### AgentDojo MIT notice

MIT License

Copyright (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic, Luca Beurer-Kellner, Marc Fischer, and Florian Tramer

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### InjecAgent MIT notice

MIT License

Copyright (c) 2023 Qiusi Zhan

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
