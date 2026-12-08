# Publication figure captions

Context audit: 4 differing files verified, 28,808 matching context rows.
Bootstrap iterations: 2000. Intervals are conditional on saved predictions; no refitting. Pairwise intervals are exploratory, unadjusted for multiplicity.

## fig01_framework
Research workflow. Supervised models use patient-disjoint folds; LLM memory analyses use saved predictions. Not a transmission simulator.

## fig02_cohorts
Eligible and analysis cohorts; clinical complete case is a separate subset of the original common cohort, not a subset of stability by design.

## fig03_predictive_baselines
16 predictors on 6,008 matched patient-days. Patient-cluster 95% intervals; dashed references are 0.5 AUROC and observed prevalence for AP. Partial SOFA is reported separately.

## fig04_roc_pr
ROC and precision-recall curves recomputed locally from matched saved scores; PR panels zoom to precision 0–0.08, so high-precision points are clipped. See full original PR curve for the complete range.

## fig05_memory_performance
Original-input memory comparison on 6,008 common days. 95% patient-cluster bootstrap intervals; references are random discrimination and prevalence.

## fig06_token_efficiency
Within-LLM reductions relative to its full history, on original common days. Negative values denote increased total accounted tokens; memory construction costs included where recorded. Tokenizers differ.

## fig07_tradeoff
Point estimates of the performance–total token trade-off. Positive x denotes token savings; positive y denotes improved AUROC. Not a formal Pareto significance test.

## fig08_perturbation_stability
All 40 configurations matched on 5,962 days. Panel D subtracts ordinary identical-input variability; unadjusted 95% paired bootstrap intervals.

## fig09_temporal_stability
All 5,008 adjacent pairs and stable measured laboratory subset (n=118). Changes are not necessarily errors; stable labs do not prove clinical stability.

## fig10_subgroup_performance
Descriptive subgroup AUROC, original common cohort. Dash indicates suppressed estimate; no subgroup superiority or disparity inference. ICU is admission-level ever-ICU status.

## fig11_screening_budget
Retrospective expected recall at fixed screening budgets, accounting for uniformly broken score ties at the cutoff. Random screening expectation is approximately the budget fraction; no prospective deployment claim.

## fig12_memory_interaction
Difference of memory effects: (Gemma memory − Gemma full history) − (Llama memory − Llama full history). Patient-paired 95% intervals, exploratory and not multiplicity adjusted.

## Export notes
No patient-level records included. Review all aggregate results and subgroup/stratum counts against institutional data-use and disclosure requirements before sharing. Figures 3–12 distinguish original, stability, temporal and clinical cohorts. Different model families/backends/tokenizers prevent size-only causal claims. The baseline comparison contrasts supervised fitting with prompted LLM inference; it is not a replication of NeurABM.