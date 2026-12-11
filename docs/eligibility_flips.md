# Eligibility flips: cause x rule x source

| cause | FDG_screen|harm | FDG_screen|raw | TheraP|harm | TheraP|raw | VISION|harm | VISION|raw |
|---|---|---|---|---|---|---|
| fdg_bone_fp | 6 | 11 | 0 | 0 | 0 | 0 |
| fdg_other_fp | 12 | 15 | 2 | 4 | 0 | 0 |
| missed_fdg | 6 | 4 | 0 | 0 | 0 | 0 |
| psma_extra_lesion | 0 | 0 | 1 | 4 | 6 | 17 |
| psma_missed_lesion | 0 | 0 | 2 | 1 | 9 | 6 |
| registration | 0 | 1 | 0 | 0 | 0 | 0 |

## Examples (one per cause, by priority: borderline, registration, fdg_*, psma_*)

| row | patient | rule | source | expert_decision | model_decision | flipped_criteria | cause |
|---|---|---|---|---|---|---|---|
| 0 | train_0001 | FDG_screen | raw | eligible | ineligible | FDG+/PSMA- disease < 1.0 mL | registration |
| 77 | train_0073 | FDG_screen | harm | eligible | ineligible | FDG+/PSMA- disease < 1.0 mL | fdg_bone_fp |
| 71 | train_0071 | TheraP | harm | eligible | ineligible | FDG+/PSMA- disease < 1.0 mL | fdg_other_fp |
| 29 | train_0028 | FDG_screen | harm | ineligible | eligible | FDG+/PSMA- disease < 1.0 mL | missed_fdg |
| 1 | train_0002 | VISION | raw | eligible | ineligible | no measurable lesion with SUVmax <= liver SUVmean | psma_extra_lesion |
