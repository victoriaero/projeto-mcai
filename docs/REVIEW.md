# Code-only release review

Reviewed on 2026-12-06 against the course submission rubric and the authors' instruction to exclude all experimental data.

## Contents

The release contains the `poc2` generation, preprocessing, judging, mapping and primary analysis scripts, and the complementary `medicao` analyses from Lucas's workspace. It retains only the three final report figures (PDF/PNG). Collected answers, judge/classification caches, corpus files, mappings, raw datasets, numeric CSV/JSON results, compressed input bundles, private worksheets, weights and environments were removed. The `.gitignore` prevents common output types from being accidentally added. The archive excludes `.git` and local tooling checkpoints.

The code/result map identifies each source module. Unrelated internal-state/intervention experiments are outside the submitted report and are not included. Legacy scientific scripts retain original names and mathematical operations. Wrappers expose external paths and isolate outputs. The project has no training stage.

## Validation completed

- Four data-free tests passed, checking parser behavior, rejection of ambiguous verdict prefixes, actionable missing-input errors and absence of bundled observations.
- The complete revised analysis pipeline passed using external original inputs and an isolated directory outside the repository. It regenerated the primary results, transitions, profile/F1 analyses, evaluator comparisons, robustness and severity audits and all three figures.
- Before the code-only conversion, the same numerical implementation matched the original primary JSON at tolerance `1e-10` and 33 original CSV tables at `1e-5`. The revised external-input path does not change those numerical algorithms.
- Raw preprocessing was previously verified against the original DDXPlus files, producing a corpus identical byte for byte. The wrapper now requires the dictionaries externally instead of shipping them.
- All Python modules compile, and major functions/classes have docstrings. Core helper comments explain pairing, mapping, missingness and simultaneous intervals.
- The previously built pinned CPU environment remains suitable for the data-free tests and full numerical analysis.

## Rubric assessment

| Requirement | Assessment |
|---|---|
| Setup and exact CPU package versions | Included in README and requirements.txt |
| Experimental generation code | Included, with a small `--cases 2` invocation |
| Preprocessing/cleaning | Included, requiring external raw DDXPlus and frozen dictionaries |
| All report analysis code | Included and tested with external data |
| Every current report figure | Generator included; optional historical figures retained |
| Baselines and controls | Repeated input, lexical control, literal matching, alternative judges |
| Documentation and organization | README, input guide, result map, seed table and major-function docstrings |
| Random seeds | Analysis seeds explicit; generation seeds explicit |
| Effective inference parameters | Original omission of top_p/top_k remains documented |
| End-to-end without code edits | CPU analysis works once expected external inputs exist |
| Fully public reproduction from downloads alone | Not yet established; frozen dictionaries, harmonization and original experiment artifacts are external |
| Fresh GPU inference / new retrieval embeddings | Source included, not rerun during this review |
| Pinned optional embedding environment | Pending; CPU lock file does not claim to cover it |
| Public code license | Authors still need to choose one |

This is a source-only submission. Without generated or externally supplied observations, numerical results cannot be reconstructed from the repository alone. The README states that distinction rather than advertising a cached-data quickstart that no longer exists. Model inference and optional embedding generation remain expensive, environment-dependent stages. Agreement across judges is not a substitute for human clinical validation.
