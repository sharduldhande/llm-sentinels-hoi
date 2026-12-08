# `patient_histories/`

Chronological patient histories; only aggregate history summaries are eligible.

Directory present in the source workspace.

This is a collaboration snapshot. Patient-level records, raw MIMIC data, memory contexts, checkpoints and unreviewed results are deliberately omitted.

Illustrative format (entirely invented, not a MIMIC record):

```json
{"subject_id": 1, "hadm_id": 1, "patient_info": "Age: 55 years; recorded gender: Unknown", "days": [{"hospital_day": 1, "cutoff": "2000-01-02 00:00:00", "text": "Hospital day 1: White blood cell count: 8 K/uL", "n_observed_labs": 1}]}
```

This example is documentation only, not an input or actual experiment result.

No result files were approved for this folder in this snapshot.

See the root README and `README_GEMMA31B.md` for workflow and reproduction instructions. Generate restricted outputs in an approved environment, not in this repository.
