# Segmentation review: why missed expert volume was missed (harm model, rule tags)

PSMA status exact for 6841/6841 expert lesions; FDG status by centroid distance (97.8% agreement on PSMA). Tags overlap (a lesion can be faint and small), so shares can sum to more than 100%.

| tracer | missed mL | scans with empty model output | % faint | % small | % next_to_physiological_uptake | % diffuse_bone | % unexplained |
|---|---|---|---|---|---|---|---|
| FDG | 1669 | 3 | 45 | 11 | 16 | 30 | 43 |
| PSMA | 1031 | 0 | 25 | 21 | 29 | 18 | 42 |

## Missed volume by organ group (top 8 per tracer)

| tracer | organ group | missed mL |
|---|---|---|
| PSMA | bowel | 181 |
| PSMA | ribs and sternum | 145 |
| PSMA | skull | 131 |
| PSMA | liver | 76 |
| PSMA | thoracic spine | 67 |
| PSMA | prostate | 59 |
| PSMA | lumbar spine | 56 |
| PSMA | stomach | 46 |
| FDG | thoracic spine | 353 |
| FDG | lumbar spine | 261 |
| FDG | bowel | 161 |
| FDG | pelvic bones | 159 |
| FDG | long bones | 136 |
| FDG | other | 118 |
| FDG | ribs and sternum | 95 |
| FDG | liver | 79 |
