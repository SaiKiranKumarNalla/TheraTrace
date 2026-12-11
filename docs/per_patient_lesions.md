# Per-patient lesion breakdown (common / missed / extra)

Common = expert lesion touched by the model; missed = expert lesion not touched; extra = model region touching no expert lesion. 26-connectivity. Values are median [IQR] over patients.

| lesions | model | tracer | patients | % lesions missed | % volume missed | patients >10% vol missed | patients >25% vol missed | extra lesions | patients with any extra | extra mL |
|---|---|---|---|---|---|---|---|---|---|---|
| all | harm | FDG | 100 | 43.8 [25.0–68.2] | 3.5 [0.9–20.5] | 34 | 23 | 1.0 [0.0–2.0] | 67 | 0.7 [0.0–2.7] |
| all | harm | PSMA | 100 | 23.2 [14.1–38.6] | 0.8 [0.3–1.9] | 6 | 3 | 2.0 [0.8–3.0] | 75 | 2.7 [0.1–5.3] |
| all | raw | FDG | 100 | 44.0 [26.6–68.8] | 3.5 [0.9–20.5] | 34 | 23 | 2.0 [0.0–4.0] | 71 | 1.0 [0.0–3.5] |
| all | raw | PSMA | 100 | 23.2 [14.1–40.2] | 0.8 [0.3–2.0] | 6 | 3 | 2.0 [1.0–4.0] | 79 | 1.4 [0.2–2.7] |
| >= 0.5 mL | harm | FDG | 100 | 12.2 [0.0–40.0] | 1.1 [0.0–15.6] | 31 | 21 | 1.0 [0.0–1.0] | 52 | 0.5 [0.0–2.4] |
| >= 0.5 mL | harm | PSMA | 100 | 4.3 [0.0–10.7] | 0.4 [0.0–1.5] | 6 | 3 | 2.0 [0.0–3.0] | 69 | 2.6 [0.0–5.0] |
| >= 0.5 mL | raw | FDG | 100 | 12.2 [0.0–40.0] | 1.1 [0.0–15.6] | 31 | 21 | 1.0 [0.0–2.0] | 55 | 0.7 [0.0–2.8] |
| >= 0.5 mL | raw | PSMA | 100 | 4.3 [0.0–10.7] | 0.4 [0.0–1.5] | 6 | 3 | 1.0 [0.0–2.0] | 65 | 1.0 [0.0–2.4] |

## Patients with the largest missed volume share (harmonised model, lesions >= 0.5 mL)

| patient | tracer | expert_n | common_n | missed_n | extra_n | expert_ml | missed_ml | missed_pct_ml | extra_ml |
|---|---|---|---|---|---|---|---|---|---|
| train_0098 | FDG | 46 | 0 | 46 | 0 | 163.0 | 162.98 | 100.0 | 0.0 |
| train_0053 | FDG | 2 | 0 | 2 | 0 | 2.2 | 2.24 | 100.0 | 0.0 |
| train_0011 | FDG | 4 | 0 | 4 | 3 | 60.9 | 60.91 | 100.0 | 11.05 |
| train_0006 | FDG | 2 | 0 | 2 | 0 | 1.3 | 1.34 | 100.0 | 0.0 |
| train_0011 | PSMA | 6 | 2 | 4 | 3 | 112.0 | 106.05 | 94.7 | 3.68 |
| train_0003 | FDG | 7 | 1 | 6 | 1 | 88.5 | 75.52 | 85.3 | 5.56 |
| train_0050 | FDG | 17 | 4 | 13 | 0 | 97.8 | 81.02 | 82.8 | 0.0 |
| train_0052 | FDG | 5 | 1 | 4 | 0 | 24.3 | 19.83 | 81.6 | 0.0 |
| train_0079 | FDG | 5 | 2 | 3 | 1 | 60.4 | 48.23 | 79.8 | 1.78 |
| train_0075 | FDG | 5 | 1 | 4 | 0 | 9.7 | 6.3 | 64.7 | 0.0 |
| train_0018 | FDG | 6 | 1 | 5 | 0 | 10.5 | 6.78 | 64.6 | 0.0 |
| train_0028 | FDG | 8 | 2 | 6 | 0 | 55.8 | 34.11 | 61.1 | 0.0 |
| train_0090 | FDG | 5 | 2 | 3 | 0 | 10.3 | 5.82 | 56.8 | 0.0 |
| train_0088 | FDG | 3 | 1 | 2 | 1 | 6.5 | 3.46 | 52.9 | 0.96 |
| train_0044 | FDG | 34 | 12 | 22 | 1 | 109.8 | 54.54 | 49.7 | 1.06 |
