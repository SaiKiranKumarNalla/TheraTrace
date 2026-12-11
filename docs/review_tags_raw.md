# Segmentation review: why missed expert volume was missed (raw model, rule tags)

PSMA status exact for 6841/6841 expert lesions; FDG status by centroid distance (97.8% agreement on PSMA). Tags overlap (a lesion can be faint and small), so shares can sum to more than 100%.

| tracer | missed mL | scans with empty model output | % faint | % small | % next_to_physiological_uptake | % diffuse_bone | % unexplained |
|---|---|---|---|---|---|---|---|
| FDG | 1984 | 3 | 42 | 11 | 14 | 28 | 48 |
| PSMA | 1034 | 0 | 26 | 21 | 29 | 18 | 42 |

## Missed volume by organ group (top 8 per tracer)

| tracer | organ group | missed mL |
|---|---|---|
| PSMA | bowel | 182 |
| PSMA | ribs and sternum | 146 |
| PSMA | skull | 131 |
| PSMA | liver | 76 |
| PSMA | thoracic spine | 67 |
| PSMA | prostate | 59 |
| PSMA | lumbar spine | 56 |
| PSMA | stomach | 46 |
| FDG | thoracic spine | 363 |
| FDG | pelvic bones | 334 |
| FDG | lumbar spine | 266 |
| FDG | long bones | 170 |
| FDG | bowel | 162 |
| FDG | other | 147 |
| FDG | ribs and sternum | 107 |
| FDG | liver | 79 |
