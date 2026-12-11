# Does the expert-free pipeline know when to ask for review? (variant ladder)

100 patients, harmonised model. Expert outlines used only here, after the pipeline ran. Truth per patient: needs review = a wrong automatic decision (eligible/ineligible differing from the expert; 'indeterminate' is a referral, not an error) or a tracer with > 25% of expert volume missed / no model lesion. Unexplained-uptake data available for 100/100 patients (V3+ equal V2 for the rest). QC thresholds fixed a priori. V4 lets MedGemma make every review decision except the hard checks.

| variant | pipeline | patients | sent to review | needs review (truth) | caught | false alarms | **silent errors** (wrong decision released) | sensitivity | specificity |
|---|---|---|---|---|---|---|---|---|---|
| V0 | no QC, rules 2.0 (empty FDG passes the FDG criterion) | 100 | 0 | 49 | 0 | 0 | 35 | 0.00 | 1.00 |
| V1 | rules 2.1: indeterminate decisions -> review | 100 | 3 | 49 | 3 | 0 | 34 | 0.06 | 1.00 |
| V2 | V1 + no-lesions flag | 100 | 3 | 49 | 3 | 0 | 34 | 0.06 | 1.00 |
| V3a | V2 + unexplained-uptake flag, QC 1.0 (all organs outside the normal list) | 100 | 85 | 49 | 47 | 38 | 2 | 0.96 | 0.25 |
| V3 | V2 + unexplained-uptake flag, QC 1.1 (bone, prostate, soft tissue only) | 100 | 41 | 49 | 29 | 12 | 20 | 0.59 | 0.76 |
| V4 | V2 + MedGemma decides (reads the unexplained-uptake data and images; its accept/flag replaces the fixed flag) | 100 | 94 | 49 | 48 | 46 | 1 | 0.98 | 0.10 |
| M1 | MedGemma alone, images only (prompt 4.1) | 100 | 21 | 49 | 11 | 10 | 27 | 0.22 | 0.80 |
| M2 | MedGemma alone, images + pipeline numbers (prompt 4.1) | 100 | 3 | 49 | 1 | 2 | 33 | 0.02 | 0.96 |
| M3 | MedGemma alone, images + numbers + QC 1.1 result (prompt 4.1) | 100 | 40 | 49 | 26 | 14 | 22 | 0.53 | 0.73 |
| V3+M3 | QC rule V3 OR MedGemma M3 (either asks for review) | 100 | 48 | 49 | 31 | 17 | 18 | 0.63 | 0.67 |
