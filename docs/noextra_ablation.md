# Ablation: remove model regions with no expert overlap (oracle false-positive filter)

n = 100 patients. `raw`/`harm` = original model labels; `_nx` = same labels with every 26-connected component that does not touch the expert mask deleted. Missed disease is untouched, so remaining flips come from misses or boundary differences.

## Main setting (1 mL cut-off, 10 mm margin)

| rule | source | n | expert_eligible | model_eligible | agreement | kappa | flips_to_ineligible | flips_to_eligible |
|---|---|---|---|---|---|---|---|---|
| TheraP | raw | 100 | 5 | 4 | 0.91 | -0.047 | 5 | 4 |
| TheraP | harm | 100 | 5 | 2 | 0.95 | 0.265 | 4 | 1 |
| TheraP | raw_nx | 100 | 5 | 9 | 0.9 | 0.237 | 3 | 7 |
| TheraP | harm_nx | 100 | 5 | 8 | 0.97 | 0.754 | 0 | 3 |
| VISION | raw | 100 | 58 | 47 | 0.77 | 0.544 | 17 | 6 |
| VISION | harm | 100 | 58 | 61 | 0.85 | 0.689 | 6 | 9 |
| VISION | raw_nx | 100 | 58 | 54 | 0.82 | 0.635 | 11 | 7 |
| VISION | harm_nx | 100 | 58 | 70 | 0.86 | 0.701 | 1 | 13 |
| FDG_screen | raw | 100 | 43 | 20 | 0.69 | 0.323 | 27 | 4 |
| FDG_screen | harm | 100 | 43 | 31 | 0.76 | 0.493 | 18 | 6 |
| FDG_screen | raw_nx | 100 | 43 | 36 | 0.77 | 0.521 | 15 | 8 |
| FDG_screen | harm_nx | 100 | 43 | 50 | 0.87 | 0.74 | 3 | 10 |


## Discordant FDG volume

| index | expert | raw | harm | raw_nx | harm_nx |
|---|---|---|---|---|---|
| median discordant mL (10 mm) | 2.2 | 6.7 | 4.0 | 4.1 | 1.1 |
| median |model - expert| mL | 0.0 | 5.7 | 1.4 | 3.7 | 0.4 |


## Total flips summed over the 9 sensitivity settings

| source | FDG_screen | TheraP | VISION |
|---|---|---|---|
| harm | 209 | 39 | 135 |
| harm_nx | 120 | 27 | 126 |
| raw | 262 | 72 | 207 |
| raw_nx | 198 | 70 | 162 |

