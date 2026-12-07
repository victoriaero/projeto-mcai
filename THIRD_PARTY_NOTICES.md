# Code and method attribution

Project code was developed for this UFMG study by Lucas Dayrell, Samira Malaquias and Victoria Estanislau. Generation and primary analysis originated in `poc2/scripts/`; complementary analyses originated in Lucas's `projeto_mcia/medicao/`. Release edits add portable wrappers, argument validation and documentation. Major functions have docstrings; existing Portuguese helper names are retained for traceability.

The diagnostic and binary judgment prompts and the hierarchical metric design follow Lim et al. (2025), *H-DDx: A Hierarchical Evaluation Framework for Differential Diagnosis*, https://arxiv.org/abs/2510.03700. The project reimplements the described evaluation using local open models, its own parsing, reference choices and caches. It is not represented as the original authors' source or an exact leaderboard replication.

External inputs referenced by the code include DDXPlus (Fansi Tchango et al., 2022), ICD-10-CM FY2026 (CDC/NCHS), HPO, MeSH, MedlinePlus and the Johnston 2017 NYU ED table. No copies of those input datasets or collected model responses are included. Recipients must obtain them under their original terms. See `docs/INPUTS.md` for source links and expected files.

No model weights, third-party library implementations or conference style files are vendored. Python dependencies are installed from their publishers and retain their own licenses. Optional report figures are project outputs.

The authors have not yet selected a project code license. Agree on one before public redistribution; this notice does not grant a license on their behalf. The code release includes no private human-review worksheets.
