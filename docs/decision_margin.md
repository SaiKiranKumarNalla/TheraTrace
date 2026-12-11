# Decision margin: segmentation errors matter near thresholds

Margin measured on the expert labels (definitions in `scripts/evaluation/decision_margin.py`; near/far cut-offs chosen after seeing the data, so this analysis is exploratory). Flips = model decision differs from the expert-label decision. This file only defines the near/far strata; its flip counts use rules v2.0 targets. The paper reports near/far agreement on rules v2.1 from docs/paper_metrics.md.

| rule | stratum | model | patients | flips | agreement | kappa |
|---|---|---|---|---|---|---|
| FDG_screen | far | raw | 67 | 13 | 0.81 | 0.41 |
| FDG_screen | far | harm | 67 | 12 | 0.82 | 0.51 |
| FDG_screen | near | raw | 33 | 18 | 0.45 | 0.11 |
| FDG_screen | near | harm | 33 | 12 | 0.64 | 0.29 |
| TheraP | far | raw | 41 | 7 | 0.83 | 0.38 |
| TheraP | far | harm | 41 | 5 | 0.88 | 0.6 |
| TheraP | near | raw | 59 | 13 | 0.78 | 0.37 |
| TheraP | near | harm | 59 | 13 | 0.78 | 0.47 |
| VISION | far | raw | 51 | 6 | 0.88 | 0.77 |
| VISION | far | harm | 51 | 4 | 0.92 | 0.84 |
| VISION | near | raw | 49 | 17 | 0.65 | 0.3 |
| VISION | near | harm | 49 | 11 | 0.78 | 0.49 |

TheraP (RECIST-like) saturated (>= 4 target lesions below SUVmax 10 on expert labels): 0/100 patients, all expert-ineligible: True; flips among them (harmonised): 0.
