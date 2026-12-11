# Overnight 2026-12-01 — LesionTracer (autoPET III winner, 5 folds, no TTA) zero-shot on DEEP-PSMA

100 mCRPC patients x {PSMA, FDG}; GT = DEEP-PSMA TTB (SUV-threshold labels). Per-scan medians.
Source: Drive `eval/deep_psma_scan_metrics_v2.csv`; predictions `preds/deep_psma/`. 4.99 h on L4.

| | FDG | PSMA |
|---|---|---|
| Dice | 0.75 (IQR 0.30) | 0.61 (IQR 0.13) |
| Dice, prediction restricted to SUV >= DEEP-PSMA threshold | **0.85** | 0.61 |
| GT lesions detected | 56% | 77% |
| FP volume (mL) | 6.6 | 3.2 |
| FN volume (mL) | 15.1 | **195.8** |
| FP lesions / scan | 2 | 2 |
| scans with Dice < 0.3 | 11 | 3 |

False positives by region (% of total FP volume; organ labels = TotalSegmentator v2.4 "total" map, verified from the
DEEP-PSMA baseline repo `totseg_v24`; table `docs/fp_by_organ.csv`). Total FP: FDG 3,067 mL, PSMA 555 mL over 100 scans.

| region | FDG | PSMA |
|---|---|---|
| bone | **68%** | 41% |
| outside organ masks (soft tissue, nodes; salivary glands are not a TS "total" class) | 25% | 45% |
| kidney / urinary bladder | 0% | 4% |
| liver, brain, bowel, spleen | ≤1% each | ≤1% each |

Reading:
- FDG: after harmonising to the SUV-threshold label definition, zero-shot Dice 0.85 ≈ "Two Tracers" in-domain nnU-Net (0.81; different split, not a head-to-head).
- PSMA: the model finds most lesions (77%) but misses large volume (median FN 196 mL): under-segments extensive mCRPC bone disease. Fine-tuning target.
- The organs DEEP-PSMA warns about (liver, kidney, brain, bladder) cause almost no FP: the autoPET model already handles physiological uptake. FP are mainly low-SUV bone voxels (FDG Dice rises 0.75 -> 0.85 when restricted to SUV >= threshold).
- Caveats: no mirroring TTA; GT is threshold-defined; organ ids unverified; DEEP-PSMA cases are train-split of the challenge (public), not the hidden test.
