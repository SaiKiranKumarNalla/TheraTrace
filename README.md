<p align="center"><img src="docs/assets/veritomix_logo.png" width="320" alt="VeriTomix"></p>

# TheraTrace

**Can an AI that outlines tumours well still pick the wrong patients for treatment?**

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![licence](https://img.shields.io/badge/licence-CC%20BY--NC--ND%204.0-orange)

**Preprint (PDF):** [docs/TheraTrace_preprint.pdf](docs/TheraTrace_preprint.pdf), not yet peer-reviewed.

![Graphical abstract](docs/figures/graphical_abstract.png)

## In short

- Men with advanced prostate cancer can be treated with a radioactive drug called **[¹⁷⁷Lu]Lu-PSMA-617**.
- To decide who should get it, doctors look at two PET scans:
  - **PSMA PET:** does the cancer carry the target the drug attaches to?
  - **FDG PET:** is there cancer the drug cannot reach? If there is too much, the patient is usually not treated.
- Clinical trials (TheraP, VISION) turned this into fixed rules based on measurements of every tumour.
- AI can outline the tumours and apply these rules automatically.
- AI outlines are usually judged by how closely they overlap an expert's outline (the **Dice** score, from 0 to 1).
- We asked a different question: **does the AI lead to the same treatment decision as the expert?**

**Answer:**
- Raw AI outlines had modest overlap with expert outlines (median Dice 0.61 for PSMA, 0.75 for FDG), rising to 0.96 and 0.94 after border harmonisation to the expert SUV thresholds.
- Even after harmonisation, **34 of 100 patients** had at least one discordant binary criterion result (**37 of 100** including 3 indeterminate outputs due to empty AI FDG segmentations).
- A second AI (MedGemma 2, zero-shot on static 2D views) asked to double-check the results did not find the discordant patients any better than picking patients at random.

## What we did

We built the pipeline from two existing AI models, used as they are (no retraining):

| Step | What happens | Tool |
|---|---|---|
| 1. Outline | Find and outline every tumour on both scans | LesionTracer (winner of the autoPET III challenge) |
| 2. Adjust | Redraw each outline with the hospital's own brightness threshold, so it follows the same drawing convention as the expert | code |
| 3. Measure | Volume, brightness (SUV) and location of every tumour | code + TotalSegmentator |
| 4. Decide | Apply the TheraP, VISION and FDG trial rules → eligible / not eligible | code |
| 5. Double-check | An AI that reads images and text looks at the outlines and says "accept" or "flag for a human", then writes a report | MedGemma (26B) |

The expert outlines were used only at the end, to score the pipeline.

**Data:** 100 patients from the public DEEP-PSMA dataset (Peter MacCallum Cancer Centre, Melbourne). Each patient has one PSMA and one FDG PET/CT scan. The AI had never seen data from this hospital.

## What we found

### 1. Good harmonised outlines, but changed criterion results

| | PSMA scan | FDG scan |
|---|---|---|
| Raw overlap with expert (Dice, median) | 0.61 | 0.75 |
| Harmonised overlap with expert (Dice, median) | 0.96 | 0.94 |
| Expert tumours the AI found | 74% | 56% |

| Criterion (PET-only surrogate, rules v2.1) | Same result as expert | Ineligible only on AI | Eligible only on AI | Indeterminate | Binary κ (3-cat κ) |
|---|---|---|---|---|---|
| TheraP-like | 82 / 100 | 12 | 4 | 2 | 0.57 (0.55) |
| VISION-like | 85 / 100 | 6 | 9 | 0 | 0.69 (0.69) |
| FDG screen | 74 / 100 | 18 | 5 | 3 | 0.49 (0.47) |

- **Most errors would withhold treatment.** Two out of three errors excluded a patient the expert's outlines made eligible.
- **The main cause is small extra regions.** The FDG rule excludes a patient once more than 1 mL of cancer shows on FDG but not on PSMA. A few small extra spots outlined by the AI are enough to cross that line.
- **The overlap score hides this.** A tiny extra spot barely changes the score, but it can change the decision.

### 2. The AI double-check did not catch the wrong decisions

We compared four ways of deciding which patients a human should re-check:

| Who flags patients for a human check | Patients flagged | Wrong decisions caught (of 34) | Expected by random picking |
|---|---|---|---|
| A simple fixed rule | 41 | 14 | 13.9 |
| MedGemma, images only | 21 | 7 | 7.1 |
| MedGemma, images + measurements | 3 | 1 | 1.0 |
| MedGemma, images + rule findings | 40 | 12 | 13.6 |

- **All four did no better than chance.**
- **The fixed rule and MedGemma did catch badly outlined scans.** But the decision errors come from small spots that look normal on the images.
- **Given the measurements, MedGemma almost always agreed with them.** It flagged only 3 of 100 patients.

### 3. The written reports restated decisions accurately, with verified free-text errors

- **Every computed criterion result was restated accurately (300 / 300).**
- Automated checking flagged **37 potential free-text errors across 20 of 100 full reports** (80 / 100 without a flag).
- Full manual audit of all 37 flags confirmed **27 genuine errors (73% precision, 95% CI 57–85%) across 13 of 100 reports**:
  - wrong FDG/PSMA concordance status (**11 / 14** confirmed);
  - wrong anatomical site (**7 / 12** confirmed);
  - unsupported numbers / ungrounded tracer names or doses (**9 / 11** confirmed).
- Checker recall on unflagged reports was not measured and claims of absence were not checked.

### 4. Extra: tumour texture measurements (radiomics)

- **Most texture measurements stay the same** if a tumour's outline changes slightly.
- **Shape measurements change a lot** when the outline is redrawn, so they should not be trusted on AI outlines.
- **Tumours the AI missed looked less like the tumours it was trained on.** This suggests that differences between hospitals explain part of the misses. The analysis is exploratory because tumour size also plays a role.

## What this means

- **Judge AI for treatment selection by the decisions it makes,** not only by how well its outlines overlap.
- **Focus human checks on patients whose values sit close to a rule's cut-off.** In these patients a small error flips the decision, so they need checking more than outlines that merely look wrong.

## Limitations

- One hospital, 100 patients, one outlining model and one checking model.
- The "correct" answer is the same rules applied to expert outlines, not what happened to the patients.
- The rules are simplified PET-only versions of the trial criteria.
- MedGemma saw 2D overview images, not full 3D scans, and was not specially trained for this task.

## Files

| What | Where |
|---|---|
| Entry point | [`theratrace.py`](theratrace.py) |
| Figure code | [`scripts/figures/paper_figures.py`](scripts/figures/paper_figures.py) |
| Eligibility rules | [`src/petct/eligibility.py`](src/petct/eligibility.py) |
| Detailed results | [`docs/`](docs/) |
| Run, error and test logs | [`RUNLOG.md`](RUNLOG.md), [`ERRORS.md`](ERRORS.md), [`TESTS.md`](TESTS.md) |

## Where the computing was done

| Step | Used for the published results | Can it run on your own computer? |
|---|---|---|
| Tumour outlining (LesionTracer) | **Google Colab**, NVIDIA L4 GPU, about 100 s per scan | Yes, with a CUDA GPU (16 GB or more recommended) |
| AI double-check and reports (MedGemma) | **Modal** cloud, NVIDIA A100 80 GB GPU | Yes, with a CUDA GPU: 24 GB for the small 4B model, 80 GB for the 26B model used in the paper |
| Everything else (measurements, rules, statistics, figures) | Laptop CPU | Yes, no GPU needed |

The local and cloud versions use the same code, settings and output files, so results can be compared directly.

## Run it yourself

All steps are run through one command, `theratrace.py`. Run them from the repository folder, in this order:

```bash
pip install -r requirements.txt              # CPU steps
pip install -r requirements-gpu.txt          # only on the GPU machine (outlining and local MedGemma)

python theratrace.py list                    # show all steps
python theratrace.py test                    # quick check on synthetic data (no downloads)
```

| # | Step | Command | Needs |
|---|---|---|---|
| 1 | Outline tumours | `python theratrace.py segment --data-dir <DEEP-PSMA folder> --model-dir <LesionTracer weights> --out-dir preds/` | GPU |
| 2 | Measure and compare with expert | `PETCT_PRED_DIR=preds/ python theratrace.py measure` | CPU, internet (reads DEEP-PSMA from Zenodo) |
| 3 | Lesion-level analysis | `PETCT_PRED_DIR=preds/ python theratrace.py lesions` | CPU |
| 4 | Organs and unexplained uptake | `PETCT_PRED_DIR=preds/ python theratrace.py anatomy` | CPU |
| 5 | Apply the trial rules | `python theratrace.py decide` | CPU |
| 6a | MedGemma, on your GPU | `python theratrace.py review-local --model 26b` (or `--model 4b`) | GPU, Hugging Face access to MedGemma |
| 6b | MedGemma, on Modal (as in the paper) | `python theratrace.py review --model 26b` | Modal account |
| 7 | Score everything | `python theratrace.py evaluate` | CPU |
| 8 | Figures | `python theratrace.py figures` | CPU |

Notes:
- `PETCT_PRED_DIR` points the later steps to your own outlines. Without it, they read the outlines of the published run from Google Drive (needs `rclone` access).
- Every step resumes where it stopped, and the MedGemma steps never regenerate a report that already exists.
- Scans are read directly from Zenodo and deleted after use; no patient images are stored or included in this repository.

## Repository layout

| Folder | Contents |
|---|---|
| `theratrace.py` | single entry point for all steps |
| `src/petct/` | library: eligibility rules, measurements, QC, MedGemma prompts and generation, report checker |
| `scripts/pipeline/` | pipeline steps: segmentation, measurement, rules, MedGemma review |
| `scripts/evaluation/` | agreement, review-trigger and report scoring |
| `scripts/figures/` | figures and per-patient HTML reports |
| `scripts/radiomics/` | side analysis, not part of the pipeline |
| `scripts/archive/` | one-off scripts kept for the record |
| `configs/pipeline.yaml` | paths and parameters |
| `docs/USAGE.md` | full usage guide |
| `tests/` | unit tests on synthetic data |
| `docs/` | result tables and summaries |
| `docs/reports_html/` | 100 per-patient HTML pipeline reports (text/measurements/traces/verbatim VLM reports; images omitted per Data Availability policy) |

## Data and licences

- **LesionTracer:** Rokuss et al., arXiv:2409.09478 ([Zenodo 14007247](https://zenodo.org/records/14007247)), CC BY 4.0.
- **DEEP-PSMA:** [doi:10.5281/zenodo.15281784](https://doi.org/10.5281/zenodo.15281784), CC BY-NC 4.0.
- **Code, derived outputs, reports, figures and summary tables:** [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) (Attribution-NonCommercial-NoDerivatives 4.0 International; non-commercial sharing with attribution only, no derivative works).

## Contributors & AI assistance

- **Authors:** Sai Kiran Kumar Nalla (VeriTomix, Independent Research Project, Toulouse, France), Olivier Caselles (Oncopole Claudius Regaud / Université de Toulouse & Tachyons SAS).
- **AI coding & review tools used during development:** Claude (Anthropic), Gemini / Antigravity (Google), and Mistral Vibe (Mistral AI).
