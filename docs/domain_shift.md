# Domain shift: autoPET (stdmask run) vs DEEP-PSMA

Question: are LesionTracer misses on DEEP-PSMA explained by lesions that look different from the autoPET training lesions?

- stable features (ICC(3,1) >= 0.75 across the 4 autoPET mask variants): **68**
- DEEP-PSMA patients: **100** (assert 100 OK, E19); lesion rows used: 5096 detected/missed (210 false_positive rows excluded — model artifacts, not disease)
- autoPET side: 8483 std41 rows from `drive_sync/eval/kaggle_stdmask/stdmask_radiomics.csv` (FDG-only run; the FDG comparison is same-tracer, the PSMA one also carries tracer/scanner shift)

## Top-10 shifted features (by max |SMD|; SMD = (mean_a - mean_b) / pooled SD)

| feature | icc | smd_domain_psma | smd_domain_fdg | smd_status_psma | smd_status_fdg | max_abs_smd |
|---|---|---|---|---|---|---|
| original_gldm_DependenceEntropy | 0.8489107495417216 | 0.21793701813581065 | 0.7485415087964359 | -1.911697118499734 | -1.346795149817219 | 1.911697118499734 |
| original_glcm_JointEntropy | 0.8836158790492447 | 0.02582826458302631 | 1.0023455529635563 | -1.763381583332465 | -0.8481136912832966 | 1.763381583332465 |
| original_glszm_ZoneEntropy | 0.8999569032631478 | 0.04031406283367964 | 0.9390264555098715 | -1.7626433260631873 | -1.0914841732765455 | 1.7626433260631873 |
| original_glcm_SumEntropy | 0.9445920654645963 | -0.1513827317792526 | 1.065639588272202 | -1.666949667860011 | -0.7960812029546261 | 1.666949667860011 |
| original_glrlm_RunEntropy | 0.9680737127330524 | -0.18162373288362524 | 1.0044751328292252 | -1.5563473989285181 | -0.881346617292661 | 1.5563473989285181 |
| original_firstorder_Range | 0.9671474373635948 | -0.14305163442909147 | 0.6524680692908261 | -1.4697281121277168 | -0.6997645377912222 | 1.4697281121277168 |
| original_firstorder_Maximum | 0.999619646932745 | -0.15351487335090772 | 0.6457362663593329 | -1.469330033411098 | -0.6805265005281073 | 1.469330033411098 |
| original_firstorder_Entropy | 0.9715392564937338 | -0.2466132971243902 | 1.0345690730546409 | -1.4548776014479003 | -0.697607287599414 | 1.4548776014479003 |
| original_firstorder_Mean | 0.8670851687708029 | -0.17587176639869023 | 0.6053547643831624 | -1.4281547612312528 | -0.5864056744457735 | 1.4281547612312528 |
| original_firstorder_RootMeanSquared | 0.9090952868864204 | -0.1788383091481588 | 0.6059640919823204 | -1.4163150694820528 | -0.5794126693967747 | 1.4163150694820528 |

smd_domain_* = autoPET minus DEEP-PSMA (this tracer); smd_status_* = missed minus detected.

## Classifier: autoPET vs DEEP-PSMA (logistic regression on stable features, 5-fold patient-grouped CV, seed 42)

| tracer | auc_mean | auc_sd | n_autopet | n_deep |
|---|---|---|---|---|
| PSMA | 0.75 | 0.019 | 8483.0 | 3657.0 |
| FDG | 0.885 | 0.049 | 8483.0 | 1439.0 |

## Missed vs detected: out-of-domain probability (Mann-Whitney U, one-sided 'greater')

| tracer | U | p | median_ood_missed | median_ood_detected | n_missed | n_detected |
|---|---|---|---|---|---|---|
| PSMA | 440618.0 | 2.1007397447732033e-12 | 0.383 | 0.322 | 3460.0 | 197.0 |
| FDG | 146133.0 | 2.8250792256237485e-09 | 0.454 | 0.279 | 1255.0 | 184.0 |

- PSMA: p = 2.101e-12 -> missed lesions are significantly MORE out-of-domain (p < 0.05).
- FDG: p = 2.825e-09 -> missed lesions are significantly MORE out-of-domain (p < 0.05).

