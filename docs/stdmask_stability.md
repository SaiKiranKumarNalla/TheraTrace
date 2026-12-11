# Radiomics stability to the mask (Kaggle stdmask run)

ICC(3,1) per feature; stable = ICC >= 0.75. *perturb* = std41 vs its 1-voxel erosion and dilation; *redelin* = expert mask vs the 41%-of-SUVmax standardised mask.

## Cohort

| tracer | cases | lesions |
|---|---|---|
| FDG | 480 | 3966 |
| PSMA | 396 | 4517 |


## Share of lesions with no features (empty mask / below 10-voxel floor)

| tracer | expert | std41 | std41_dilate | std41_erode |
|---|---|---|---|---|
| FDG | 0.0 | 0.402 | 0.102 | 0.744 |
| PSMA | 0.0 | 0.076 | 0.001 | 0.358 |


## Per IBSI class

| tracer | ibsi_class | n_features | median_icc_perturb | stable_perturb | median_icc_redelin | stable_redelin | stable_both |
|---|---|---|---|---|---|---|---|
| FDG | firstorder | 18 | 0.93 | 14 | 0.75 | 10 | 9 |
| FDG | glcm | 24 | 0.84 | 18 | 0.87 | 15 | 15 |
| FDG | gldm | 14 | 0.81 | 12 | 0.76 | 8 | 7 |
| FDG | glrlm | 16 | 0.88 | 15 | 0.79 | 13 | 12 |
| FDG | glszm | 16 | 0.81 | 12 | 0.8 | 10 | 9 |
| FDG | ngtdm | 5 | 0.82 | 3 | 0.77 | 3 | 1 |
| FDG | shape | 14 | 0.97 | 13 | 0.56 | 1 | 1 |
| PSMA | firstorder | 18 | 0.93 | 14 | 0.88 | 11 | 11 |
| PSMA | glcm | 24 | 0.9 | 20 | 0.9 | 17 | 17 |
| PSMA | gldm | 14 | 0.9 | 11 | 0.85 | 11 | 11 |
| PSMA | glrlm | 16 | 0.92 | 13 | 0.91 | 14 | 13 |
| PSMA | glszm | 16 | 0.87 | 9 | 0.8 | 10 | 9 |
| PSMA | ngtdm | 5 | 0.83 | 3 | 0.75 | 3 | 3 |
| PSMA | shape | 14 | 0.93 | 11 | 0.43 | 2 | 2 |

