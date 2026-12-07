# Same Clinical Evidence, Different Scores?

Code for the course report by Lucas Dayrell, Samira Malaquias and Victoria Estanislau (DCC/UFMG). The study measures how terminology, presentation format, evaluator choice and outcome metrics affect differential diagnosis scores. There is no model training.

**This repository contains source code, documentation, model configuration and optional final report figures. It contains no collected LLM responses, judge outputs, mapping caches, patient corpus, numerical result tables, model weights or virtual environments.** All experimental inputs and newly generated results must be stored outside this release or in the ignored `outputs/` directory.

## Environment and quickstart

Tested with Python 3.12 on Linux. Create a fresh environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

`requirements.txt` pins all dependencies and their transitive versions for CPU analysis. `make quickstart` runs the same data-free tests in seconds. These checks use artificial strings, not collected responses. They test parsing, verdict handling, missing-input messages and the absence of bundled observation files. They do not reproduce the numerical findings. To reproduce those findings, generate or supply the external inputs described below.

## Repository structure

| Folder | Purpose |
|---|---|
| `scripts/` | Original corpus processing, diagnostic generation, judging, ICD mapping and primary analysis |
| `tools/` | Portable command-line wrappers with argument and file validation |
| `analysis/` | Complementary analyses from Lucas's `medicao/` directory |
| `config/` | Model names, original digests, schemas and Ollama templates; no responses |
| `paper/` | Figure-generation code and the three final report figures |
| `tests/` | Data-free checks |
| `docs/` | External-input instructions, methods, provenance and review findings |

Portuguese filenames and some original helper names are retained for traceability. Major functions/classes have docstrings. See [the code/result map](docs/RESULTS_MAP.md) and [the review](docs/REVIEW.md) for the coverage and limitations of this release.

## 1. Rebuild the corpus

Obtain the English test split and metadata from [DDXPlus](https://github.com/bruzwen/ddxplus), retaining the source license. Required files are `test.csv`, `release_evidences.json` and `release_conditions.json`. The original test CSV MD5 is `59ca4b16e377054afce02fca372fa650`. A different release may produce a different sample.

The frozen dictionary is also an external input. It must contain `dicionario_v1.csv`, `evidencias_v1.csv`, `CONGELADO_v1.md`, `controle_Llinha_v1.csv` and `achados_v1.csv`. Dictionary entries derive from the project's documented HPO, MeSH and MedlinePlus checks. They are not included because this release distributes code rather than experimental data. Use the original frozen files to reproduce the paper. Generating a replacement dictionary constitutes a new experiment.

```bash
python tools/preprocess.py --ddxplus-dir /path/to/ddxplus \
  --dictionary-dir /path/to/frozen_dictionary --output outputs/rebuilt_corpus
```

The output directory must not exist. Sampling, duplicate removal, eligibility rules, lexical controls and findings-list conversion are executed in isolation. Sampling uses seed `20261118`; the source generator checks the frozen dictionary hashes. The output includes `corpus_v1_achados.jsonl` with 730 cases and all variants. No author-specific input path is built into this wrapper.

## 2. Generate experiments

Install and start [Ollama](https://ollama.com/) separately. The original engine version was 0.21.2. Install compatible weights and import the templates in `config/ollama/`, replacing their historical `FROM` locations with your local weight paths. The original tags are aliases, so they are not necessarily downloadable registry names. `config/modelos_v0.json` records the model sources, original digests and schema choices.

Run a small explicit model experiment:

```bash
python tools/generate.py --corpus outputs/rebuilt_corpus/corpus_v1_achados.jsonl \
  --model Gemma-3-27B --tag YOUR_INSTALLED_OLLAMA_TAG --cases 2 \
  --repetitions 3 --output outputs/gemma_trial.jsonl
```

The wrapper checks the tag and records its actual digest. It uses the original temperature 0.1, context 8192, output cap 1024 and repetition seeds 1/2/3. Use `--cases 730` and repeat for Gemma-3-27B, MedGemma-27B, Qwen3.6-27B, MediPhi and Phi-3.5-mini for the full experiment. Thinking is disabled in the original Qwen template; only the Phi models use constrained JSON generation.

The original requests did not explicitly fix `top_p` or `top_k`. This omission is preserved and documented, rather than claiming exact inference reproduction under new defaults. Hardware, kernels, quantization and sampling defaults may change outputs despite identical seeds.

Collect generated files into the external analysis layout with:

```bash
python tools/collect_generations.py --output /path/to/experiment/data/rodada_v1 \
  outputs/gemma_full.jsonl outputs/medgemma_full.jsonl outputs/qwen_full.jsonl \
  outputs/mediphi_full.jsonl outputs/phi_full.jsonl
```

This creates `respostas_A.jsonl` and `respostas_B.jsonl` and rejects duplicate experiment keys. It does not invent or resample missing observations.

## 3. Evaluate generated responses

Use the corpus and response paths from your external experiment. For example:

```bash
python scripts/julgar.py olmo-3.1:32b-instruct /path/to/cache_olmo_hddx.jsonl \
  outputs/rebuilt_corpus/corpus_v1_achados.jsonl outputs/gemma_full.jsonl
```

Multiple response files can follow the corpus argument. Repeat with Mistral and add `--criterio` for the explicit rubric. The four expected judge-cache filenames are listed in [external inputs](docs/INPUTS.md). Temperature and seed are zero. `scripts/gravidade.py julgar` generates urgency-label caches for the two judges. Neither command runs implicitly during CPU reproduction.

`scripts/hddx_hdf1.py` and `scripts/hdf1_rodada_v1.py` contain the ICD retrieval, reranking and scoring stages. Fresh retrieval also requires external ICD-10-CM XML, the Harrier model, DDXPlus reference metadata and a suitable GPU environment. Optional embedding dependencies are not part of the validated CPU lock file. The precise extra requirements and limits are in [external inputs](docs/INPUTS.md).

## 4. Recompute the reported analyses and figures

Once the external experiment has the required corpus, responses, judgment caches, code mappings and metadata, run:

```bash
python tools/reproduce.py --data-root /path/to/experiment \
  --ddxplus-dir /path/to/ddxplus --nyu-table /path/to/2017_icd10_hesr.csv \
  --output outputs/reproduction
```

The runner validates all paths before starting. It copies code into an isolated workspace and links external inputs there, without changing their original locations. It recomputes the primary analyses, transitions, Top-1–Top-5 profiles, F1 controls, evaluator comparisons, rankings, robustness and severity audits, followed by every manuscript figure. Results stay under the chosen output directory. Use a new output directory for each run.

The original frozen primary results were reproduced at tolerance `1e-10`; 33 complementary tables matched within `1e-5` in the initial review. The code-only pipeline was separately tested against external original inputs. New model inference is not expected to reproduce the exact original numbers. The stored final figures are historical outputs, not the expected result of the data-free quickstart.

## Runtime and hardware

CPU recomputation took about 40 seconds on the shared Linux host. Allow 1–5 minutes, about 4 GB available RAM and several hundred MB for external data/results. Environment installation is additional. Raw preprocessing is CPU-only and uses the full DDXPlus test CSV. The original inference ran on two RTX 5090 GPUs with about 32 GB VRAM each. New full generations and judgments may require many GPU-hours or days and tens of GB of model storage. No new GPU inference was run in this review.

## Reproducibility and reuse

Analysis seeds are set in their original functions; the runner sets one BLAS thread and `PYTHONHASHSEED=0`. Primary and exploratory uncertainty procedures remain separate. Inputs are not distributed, so numerical reproduction requires access to the external artifacts or a new inference run. Private human worksheets are optional and are never substituted with fabricated labels.

Code provenance and methodological reuse are documented in [third-party notices](THIRD_PARTY_NOTICES.md). The authors still need to agree on a project license before public redistribution; no license is selected on their behalf. The repository was prepared locally and has not been pushed to GitHub.
