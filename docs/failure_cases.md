# Failure cases: train_0098 and train_0011 (checked 2026-12-08)

Question: are the worst misses caused by bad inputs (orientation, SUV scaling, a pipeline bug)
or by the model itself?

Answer: **the inputs are valid, and both are model failures.**

Input checks (both patients, both tracers):
- The direction matrices are identity. The PSMA origin of train_0011 (z = +599 mm) is only a
  coordinate offset, and the image and label stay aligned.
- The SUV ranges are plausible for SUVbw.
- Inference ran normally, taking about 62 s per scan with no errors.

| Patient | Tracer | Expert | Model | Why it was missed |
|---|---|---|---|---|
| train_0098 | FDG | 46 lesions, 163 mL | **empty (0 voxels)** | The disease is faint and diffuse in bone or marrow: femurs, hips, sacrum and L4. Lesion SUVmax has a median of 2.89 and a maximum of 5.5, and the expert threshold is 2.56. This is outside what the model saw for FDG in training. PSMA in the same patient is heavy (1,883 mL expert) and is detected well. |
| train_0011 | FDG + PSMA | ~100% / 95% missed | a few tiny spots (head, bladder) | The disease is abdominal visceral disease. Organ labels (TotalSegmentator, `docs/review_tags.md`) place it in the stomach (PSMA P1, 46 mL, SUVmax 50), small bowel and colon, and liver (FDG F2). This sits among intense physiological bowel, renal and urinary activity, which the model appears to suppress. *Correction 2026-12-08: an earlier reading of the MIP said peri-renal or ureteric. The organ labels say bowel, stomach and liver.* |

Figures (orange = expert, blue = model):
- [train_0098.png](figures/failure_cases/train_0098.png)
- [train_0011.png](figures/failure_cases/train_0011.png)

The two cases show two failure modes:
1. Low-contrast diffuse FDG bone disease, made worse by the threshold-label convention.
2. Disease inside or next to organs with physiological uptake (bowel, stomach, liver).

These should be named limitations in the README and in the report checks (the expected misses).
