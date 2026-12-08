# memory_study

The memory experiments on MIMIC-III. See the top-level `README.md` for the question, layout and
how to run; `SCHEMA.md` describes the four extracted tables and the visibility rule.

Data rule: patient-level MIMIC rows stay in BigQuery and the GPU runtime. Nothing patient-level is
committed, printed to logs, or sent to a hosted LLM API. See `.gitignore`.
