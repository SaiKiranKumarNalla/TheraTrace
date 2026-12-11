# Data card (working notes)

## Sources
| Source | Content | Licence | Status |
|---|---|---|---|
| HF `YongchengYAO/autoPET-III-Lite` | 1038 lesion-positive autoPET III studies (CT, PET SUVbw, masks), files unchanged | CC BY-NC 4.0 | ACTIVE, streamed via HTTP Range |
| TCIA `Clinical-Metadata-FDG-PET_CT-Lesions.csv` | diagnosis, age, sex for all 1014 FDG studies | CC BY 4.0 | `data_meta/fdg_clinical.csv` |
| HF `jwppku/AutoPET-RG-Lym` | 135 physician reports (Chinese) on autoPET lymphoma | CC BY-NC 4.0 | evaluation only |
| PET2Rep (HF, gated, access granted) | 565 PET/CT + reports | see card | evaluation only |
| fdat (Tübingen) | full release incl. negatives + PSMA metadata | – | unreachable (E1, E5) |

## Cohort in our dataset (2026-11-30)
| Tracer | Studies | Patients | Diagnosis (studies) |
|---|---|---|---|
| FDG | 501 | 489 | melanoma 188 · lung cancer 168 · lymphoma 145 |
| PSMA | 537 | 368 | prostate cancer (PSMA metadata unavailable: fdat down) |

FDG demographics: M 290 / F 209 / missing 2; age median 62 y (IQR 52–73).
Not included: 513 FDG negative-control studies (not in the HF mirror) → Tier 2 FP-volume
evaluation on negatives needs fdat/TCIA later.

## Hold-outs (leakage control)
- **AutoPET-RG-Lym**: 135 patients = 136 of our 145 FDG lymphoma studies (+17 negatives not in our set).
  These patients are excluded from reporter training/validation and form the external report test set.
  Consequence: only 9 lymphoma studies remain for reporter training → report as a limitation.
- Splits are patient-level (`patient_id` = tracer + hash; E4), stratified by tracer.

## Organ / lesion statistics
Computed in Phase 2 (TotalSegmentator organ assignment per lesion); filled in after the full run.

## Phase 2a results (2026-11-30, 1038 studies, `drive_sync/derived/`)
1035 studies with features · 27,382 lesions · 5,548 lesions with radiomics (≥1 mL, ≤10/study, 997 studies) · 0 duplicates.

| Group | Studies | Lesions | Lesions/study | MTV mL | TLG | SUVmax | SUVpeak | Dmax cm |
|---|---|---|---|---|---|---|---|---|
| FDG lung cancer | 167 | 1,858 | 6 [3–10] | 152 [67–328] | 677 [261–1535] | 19.3 [14.7–27.2] | 13.6 [10.3–17.5] | 35 [17–56] |
| FDG lymphoma | 144 | 3,177 | 9 [3–20] | 161 [47–326] | 988 [230–2630] | 20.7 [14.3–28.3] | 13.8 [9.5–19.6] | 24 [8–46] |
| FDG melanoma | 188 | 3,552 | 5 [2–13] | 29 [6–125] | 143 [34–737] | 19.6 [13.8–29.7] | 11.8 [7.6–18.1] | 25 [6–51] |
| PSMA prostate | 536 | 18,795 | 8 [2–48] | 44 [6–242] | 312 [26–2263] | 23.1 [9.5–46.6] | 15.4 [6.3–30.1] | 49 [10–68] |
Median [IQR]. Lesion volumes: <0.1 mL 2,810 · 0.1–1 mL 8,915 · 1–10 mL 12,644 · 10–100 mL 2,595 · >100 mL 418.

QC fails (3): two FDG with isolated SUVmax 1,617 / 2,415 but normal p99 (1.2 / 2.5) — likely single-voxel
artefacts; one PSMA with SUVmin −1.28 (reconstruction negatives). Candidates for "warn, keep" in Phase 2b.

## Scanner resolution (E13) — affects radiomics and cross-tracer comparisons
| Tracer | PET spacing (mm) | Voxel mm³ | Studies | Volume for 100 native voxels |
|---|---|---|---|---|
| FDG | 2.04 × 2.04 × 3 | 12.4 | 501 | 1.2 mL |
| PSMA | 2.73 × 2.73 × 3.27 | 24.4 | 196 | 2.4 mL |
| PSMA | 4.07 × 4.07 × 2 | 33.2 | 235 | 3.3 mL |
| PSMA | 4.07 × 4.07 × 5 | 82.9 | 106 | 8.3 mL |
Radiomics require ≥100 NATIVE voxels: 4,502 of 5,548 lesions qualify (FDG 2,327 / PSMA 2,175; 873 studies).
Tracer and scanner resolution are fully confounded → cross-tracer texture comparisons need a common grid (4 mm) and are stated as a limitation.

## External evaluation sets (Option A, 2026-11-30)
- **DEEP-PSMA** (Zenodo 15281784, CC BY-NC 4.0): 100 mCRPC patients, PSMA + FDG PET/CT before LuPSMA, Peter MacCallum (single centre).
  Challenge task (MICCAI 2025): TTB segmentation on both tracers; explicit FP-avoidance organs: liver, kidneys, brain, bladder, salivary glands;
  paired-data use optional; discordance NOT a task/metric. GT drawn by SUV-threshold method. "Training data only" rule applied to challenge entries.
- **Synthetic Lesions in Real FDG PET** (Kaggle quinndebourbon, 13.3 GB, DICOM incl. CTAC): GE Duetto lesion insertion; licence not stated → evaluation only, no redistribution.
- Head & neck (HECKTOR / TCIA): skipped by decision.
- Segmenter: LesionTracer final 5-fold checkpoint (Zenodo 14007247, CC BY 4.0), inference only.
