# External inputs and optional stages

No files listed here are bundled. `tools/reproduce.py --help` documents the supplied root paths. It checks all required files before running.

Under `--data-root`:

- `data/corpus/corpus_v1_achados.jsonl`: selected cases and controlled input variants, produced by `tools/preprocess.py`.
- `data/rodada_v1/respostas_A.jsonl`, `respostas_B.jsonl`: generated answers, grouped by `tools/collect_generations.py`.
- `data/rodada_v1/juiz/cache_{olmo_hddx,mistral_hddx,olmo_criterio,mistral_criterio}.jsonl`: caches from `scripts/julgar.py`.
- `data/rodada_v1/hdf1/mapeamento_olmo.jsonl`: diagnostic strings mapped to ICD codes.
- `data/rodada_v1/hdf1/analise_parcial_olmo/resultados.json`: hierarchical metric reference report used for consistency checks in the original profile script.
- `data/interno/hddx/ddxplus_icd10cm.csv`: harmonized reference category lookup.
- `data/raw/ddxplus/release_conditions.json`: original disease metadata.
- `data/raw/icd10cm/icd10cm-tabular-2026.xml`: ICD-10-CM FY2026 hierarchy from CDC/NCHS, https://www.cdc.gov/nchs/icd/icd-10-cm/.
- `data/poc2/gravidade/cache_olmo.jsonl`, `cache_mistral.jsonl`: urgency labels from `scripts/gravidade.py julgar`.

The separate `--ddxplus-dir` supplies `test.csv`. The optional raw preprocessing also needs the DDXPlus release evidence and conditions JSON files and the external frozen dictionaries listed in the README.

The separate `--nyu-table` supplies Johnston 2017 weights from https://github.com/informationsoftworks/NYU_ED/blob/53f58dd0fea8018435442174f2a89234e4779698/data/2017_icd10_hesr.csv. The original SHA-256 is checked in the analysis. No table is redistributed here.

## Optional fresh ICD retrieval

The original code is preserved in `scripts/hddx_hdf1.py` and `scripts/hdf1_rodada_v1.py`. Fresh embeddings additionally need `icd10cm-index-2026.xml`, the external full metadata and the Harrier model at the path documented in that module. The implementation imports PyTorch and Transformers lazily. A GPU environment for this optional stage has not been rebuilt or pinned in this release; the CPU requirements file must not be presented as sufficient for fresh embeddings. Dataset harmonization and the frozen dictionary require the original reviewed artifacts. These dependencies remain limits on fully automatic reproduction from public downloads alone.

Private human annotations are not required by the main analyses. The selected severe-case audit leaves human fields blank when those worksheets are absent. It does not claim a new independent clinical validation.
