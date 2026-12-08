# MIMIC-IV

The MIMIC-IV half of the project (Ji Hong Cha). Each folder is self-contained: its scripts are run
from inside the folder and read and write the sibling result folders by relative path.

| Folder | Contents |
|---|---|
| [`final/`](final/README.md) | **The results in the paper and on the webpage.** The full pipeline (cohort and labels, feature extraction, text patient histories, five memory configurations: Full History, Sliding Window, Mem0, Letta, OptMem) with Llama 3.2 3B and Gemma 4 31B served locally by vLLM, stability and temporal-stability experiments, bootstrap uncertainty, and trained baselines (logistic regression, random forest, CatBoost, GRU, TabPFN, TabICL, clinical score). Start with [`README_GEMMA31B.md`](final/README_GEMMA31B.md); publication tables and figures are in `publication_results_local_20261206_175203/`. |
| [`initial_3b/`](initial_3b/README.md) | The earlier Llama 3.2 3B-only release (Nov 27), kept for reference. Superseded by `final/`. |

The HOI label scripts shared with the MIMIC-III half are in [`../sql/`](../sql/).
