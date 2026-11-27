# Figure captions

All plots use aggregate tables only. Probability changes are expressed in percentage points; alert rates in percent. No new bootstrap or inference is performed.

## figure_01_pipeline — Study pipeline
Chronological laboratory histories are transformed by five memory architectures before prediction. The identical-input rerun reuses original contexts. Evaluation uses separate matched cohorts; the partial SOFA comparator is not full SOFA.

## figure_02_performance — Predictive performance
Point estimates and 95% patient-cluster percentile bootstrap intervals. Dashed lines indicate AUROC 0.5 and observed infection prevalence for average precision. Intervals are pointwise and conditional on existing predictions.

## figure_03_token_efficiency — Token efficiency
Mean prediction and memory-construction input/output LLM tokens on the original matched cohort. Embeddings, database operations and wall-clock overhead are excluded.

## figure_04_perturbation_stability — Prediction stability
Original predictions compared with same-seed identical-input reruns, reformatted histories, and repeated observations. Error bars are pointwise 95% patient-cluster intervals. Alerts use an exploratory 2% threshold, not a validated clinical cutoff.

## figure_05_excess_variability — Excess variability
Perturbation metric minus the identical-input reference metric on the same global cohort. Intervals are paired patient-cluster bootstrap intervals. This is a descriptive contrast, not a causal adjustment.

## figure_06_temporal_stability — Temporal alert stability
Original predictions at adjacent eligible cutoffs; both endpoints successfully scored by all five architectures. Stable labs require matched measured panels (at least two features) and all relative changes within the stated tolerance. 10% is primary, 20% a sensitivity analysis. Stable measured labs do not establish clinical stability. Error bars are patient-cluster intervals; zero-width intervals do not prove zero population risk.

## figure_07_subgroup_auroc — Epidemiological subgroup performance
Original matched cohort, stratified by age, diabetes, chronic kidney disease (CKD), chronic obstructive pulmonary disease (COPD), and ever-ICU status. Event counts are shown as absent/present. 95% patient-cluster intervals are pointwise; suppressed intervals are not drawn. Small event counts, overlapping subgroups and no interaction tests limit interpretation.

## figure_08_performance_efficiency — Performance–efficiency trade-off
Original matched cohort for both AUROC and total LLM tokens. Vertical intervals represent AUROC uncertainty only; token counts exclude embedding and database overhead. Lower token consumption and higher discrimination are desirable.

## figure_s01_clinical_comparison — Clinical-score comparison
Point estimates and 95% patient-cluster percentile bootstrap intervals. Dashed lines indicate AUROC 0.5 and observed infection prevalence for average precision. Partial SOFA uses only creatinine and platelets; not a validated full clinical score. Intervals are pointwise and conditional on existing predictions.

## figure_s02_paired_performance — Paired performance differences
Comparison model minus Sliding Window. Positive values favor the comparison model; intervals crossing zero do not establish a difference. Pointwise paired bootstrap intervals are unadjusted for multiple comparisons.

## figure_s03_variant_performance — Performance under perturbations
All four conditions evaluated on the global matched cohort. Intervals are pointwise 95% patient-cluster intervals. Selecting the best perturbation after observing these results would be post hoc.

## figure_s04_prediction_failures — Prediction coverage
Failed attempts divided by all attempted predictions for each condition, before excluding short follow-up. Zero failures are represented by zero-length bars. Failure reasons require the separate failure breakdown table.
