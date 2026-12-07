# Stochastic procedures

| Stage | Seed | Unit |
|---|---:|---|
| Corpus selection | 20261118 | Patient within pathology quota |
| Diagnostic generation | 1, 2, 3 | Shared across variants |
| Judge and code selection | 0 | Cached diagnosis/reference or diagnostic string |
| Primary case bootstrap | 0 | Patient, after averaging repetitions |
| Scoring-rule comparisons | 271 | Patient within pathology |
| Rankings and position/F1 profiles | 2611 | Patient within pathology |
| Robustness and initial severity | 20261125 | Patient within pathology |
| Severity audit | 711 | Patient within pathology, 20,000 draws |
| Deeper severity profiles | 20261126 | Patient within pathology |

Bootstrap runs use 10,000 draws unless specified otherwise. The external analysis runner fixes BLAS thread counts and the Python hash seed. The original omission of explicit top_p/top_k settings cannot be repaired retroactively; it is disclosed as a limitation on exact inference replication. There is no randomized model training in this project.

Original helper vocabulary: `caso` = case, `versao` = variant, `acerto` = correctness, `juiz` = judge, `patologia` = pathology, `semente` = seed, `ler` = read and `salvar`/`gravar` = save. These names are retained for comparison with the original code.
