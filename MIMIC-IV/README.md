# MIMIC-IV

The MIMIC-IV half of the project. Each folder below is a self-contained snapshot with its own README;
the code and results inside are unchanged from their original commits.

| Folder | Contents |
|---|---|
| [`Project_GitHub_Final/`](Project_GitHub_Final/README.md) | The main pipeline on MIMIC-IV: cohort and labels, feature extraction, text patient histories, five memory configurations (Full History, Sliding Window, Mem0, Letta, OptMem), predictions with a local Llama 3.2 3B, evaluation, stability experiments and a logistic regression baseline |
| [`Gemma_4_31B_GitHub_Final_20261207_195026/`](Gemma_4_31B_GitHub_Final_20261207_195026/README.md) | The same study rerun with Gemma 4 31B alongside Llama, with further baselines and the final results; start with its `README_GEMMA31B.md` |

The HOI label scripts shared with the MIMIC-III half are in [`../sql/`](../sql/).
