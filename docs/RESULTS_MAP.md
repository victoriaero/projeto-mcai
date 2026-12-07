# Source and result map

| Report component | Source code |
|---|---|
| Raw sampling, cleaning and controlled variants | `scripts/gerar_corpus.py`, `gerar_controle_Llinha.py`, `gerar_achados.py`; wrapper `tools/preprocess.py` |
| Diagnostic experiments | `scripts/rodar_diagnostico.py`; wrapper `tools/generate.py` |
| Binary/explicit judging, verdict parsing | `scripts/julgar.py`, `julgar_criterio.py`, `reparsear_juiz.py` |
| Urgency generation | `scripts/gravidade.py` |
| ICD retrieval, code selection and hierarchical F1 | `scripts/hddx_hdf1.py`, `hdf1_rodada_v1.py`, `carregar_modelo.py` |
| Primary equivalence and format tests, RQ1/RQ2 | `scripts/analisar_rodada_v1.py` |
| Gains and losses, including 51/76 for Gemma | `analysis/transitions.py` |
| Top-k profiles, weighting and F1 disagreement | `analysis/perfis/analisar.py` |
| Pooled equal-verdict F1 control, RQ3 | `analysis/perfis/top5_f1_controle.py` |
| Literal/category scoring and rankings | `analysis/validade/camadas.py`, `ranking.py` |
| Robustness, interaction and missing-output bounds | `analysis/robustez/robustez.py`, `composicao.py` |
| Severity and 280-test audit | `analysis/gravidade/analisar.py`, `auditar_ic.py`, `aprofundamento/analisar.py` |
| Selected severe-case evaluator disagreements | `analysis/juiz_casos_graves/examinar.py` |
| Verdict-stratified poster F1 calculation | `analysis/figuras_artigo/gerar.py` |
| All three final report figures | `paper/gerar_figuras_resultados.py` |

The diagnostic and primary analysis code was copied from the original `poc2/scripts/`. Complementary modules were copied from Lucas's `projeto_mcia/medicao/` and adapted to accept portable root paths. Numerical procedures and existing seeds were retained. This is the report's experimental scope; unrelated internal-state or causal-intervention projects are not included.

Baselines include repeated-input generations, the lay-paraphrase control, literal matching and alternative evaluators. The pooled nine-pair F1 estimate differs from the poster's common-patient, six-distinct-seed estimate. The README keeps primary and exploratory conclusions separate.
