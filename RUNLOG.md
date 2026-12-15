# RUNLOG
One entry per run. Machine-readable twin: `logs/runs.jsonl`.

| Date | Phase/step | Executor | Command / notebook cell | Commit | Seed | Result |
|---|---|---|---|---|---|---|
| 2026-11-30 | P1 scaffold | Claude | repo layout, runlog.py, stream.py, configs | – | – | created |
| 2026-11-30 | P1 qc/split | Mistral Vibe (`vibe -p`, spec `logs/vibe_task_phase1.md`) | output `logs/vibe_phase1_output.txt` | – | 42 | written; Vibe could not run tests (E3) |
| 2026-11-30 | P1 review | Claude | reviewed Vibe qc.py/split.py; fixed E2, E4; `pytest -q` | – | 42 | 17 passed |
| 2026-11-30 | sync | Claude | `scripts/sync_from_drive.sh --dry-run` | – | – | Drive folder not created yet (expected before first Colab run) |
| 2026-11-30 | P1 smoke | Claude via `colab-main exec -s autopet-p1 -f scripts/colab_p1_smoke.py` | HF stream, 3 cases | – | – | 3/3 QC pass, ~12 s/case (est. 3.5 h for 1038 on CPU) |
| 2026-11-30 | Drive mount | user (TTY consent) + Claude write test | `colab-main drivemount -s autopet-p1` | – | – | WRITE_OK MyDrive/autopet_project/derived |
| 2026-11-30 | P2 spec + metadata | Claude | TCIA FDG metadata matched 501/501; RG-Lym 136 studies flagged holdout (`data_meta/fdg_studies_meta.csv`) | – | – | docs/DATA.md |
| 2026-11-30 | P2 features | Vibe (spec `logs/vibe_task_phase2.md`) + Claude (pipeline.py, crops E10) | `colab_p2_timing.py` | – | – | 11.6 s/case |
| 2026-11-30 13:56 | **P2a full run** | Claude, detached on Colab `autopet-p1` | `run_phase2a_full.py` → `MyDrive/autopet_project/derived/`, log `phase2a.log` | – | – | RUNNING, 1038 cases, ETA ~3.5 h |
| 2026-11-30 14:56 | P2a progress | Claude | status check | – | – | 160/1038 in 60 min (~22 s/case incl. raw copy to Drive; ETA ~6.5 h total); 29 QC fails = E11; 0 crashes |
| 2026-11-30 16:2x | P2a restart | Claude | killed stuck run; kept 200 finished valid cases, purged in-flight rows; 43 E11 rejects queued for redo; relaunched with timeout/retry + threshold 1000 | – | – | RUNNING |
| 2026-11-30 | parallel runner | Claude | added `petct/parallel.py` + pure `pipeline.compute_case`; 34 tests pass; NOT used for current run (user: let it run) — for Phase 2b/Tier 2 | – | – | ready |
| 2026-11-30 17:23 | P2a progress | Claude | status | – | – | 340/1038, ~27 s/case, 2 QC fails (SUV>1000), 0 crashes, ETA ~22:40 |
| 2026-11-30 17:53 | P2a progress | Claude | status (1st exec: 'Connection was lost', CLI websocket; retry OK, run unaffected) | – | – | 420/1038, ~22 s/case, 2 QC fails, 0 crashes, ETA ~21:45; balance 39.11 CU |
| 2026-11-30 18:22 | P2a progress | Claude | status | – | – | 500/1038, ~22 s/case, 2 QC fails, 0 crashes, ETA ~21:40 |
| 2026-11-30 20:17 | **P2a complete** | Claude | run finished 1038/1038 (n_ok 838 this launch); session then reclaimed by Colab; results pulled via rclone to drive_sync/derived | – | – | 1035 with features, 27,382 lesions, 5,548 radiomics rows, 3 QC fails |
| 2026-11-30 | T2 split | Claude | data_meta/split_tier2.csv (train 637 / val 129 / test 272, RG-Lym 136 forced to test, no patient leakage) | – | 42 | on Drive derived/ |
| 2026-11-30 | Overnight steps 1-5 | User authorised autonomous run; Vibe operates VM `petct-infer` (L4), Claude orchestrates/reviews | user note: if VM dies and Drive cannot be remounted, worst-case fallback = temporary local download (check free disk, delete after) | – | 42 | started |
| 2026-11-30 | Failure rule | User: if session fails -> stop ALL GPU sessions on account, log state, pause until user returns | – | – | – | rule |
| 2026-12-01 | S2 timing | run_overnight.py on L4, LesionTracer 5 folds, mirroring TTA off | first 3 scans | 100 s/scan, ETA 5.5 h (~13 units) | 42 | proceed with all 200 DEEP-PSMA scans; autoPET test + synthetic deferred |
| 2026-12-01 | S4 organs | DEEP-PSMA ships totseg_24 -> reused, no TotalSegmentator run | – | – | – | decision |
| 2026-12-01 | S3+S5 | run_overnight.py, 200/200 scans, 4.99 h | docs/RESULTS_overnight.md | FDG Dice 0.75 (thr 0.85), PSMA 0.61 | 42 | done; session stopped 08:05 (E18) |
| 2026-12-01 | S5 organ map | totseg_24 = TotalSegmentator v2.4 total (117 cls), map saved data_meta/totseg_v2_total_labels.json | docs/fp_by_organ.csv | FDG FP 68% bone; PSMA 45% outside organs, 41% bone | – | done |
| 2026-12-01 | **report feature table + full IBSI classes** | Mistral Vibe (files only; tests run by Claude) | `src/petct/report_features.py` (tlg/Dmax/heterogeneity/pattern/liver ratio/report table) + `tests/test_report_features.py`; `features.py` `_RADIOMICS_CLASSES` = all 7 IBSI classes (kernel inherits via concatenation); `scripts/deep_psma_radiomics.py` + `scripts/domain_shift.py` (domain shift) | – | 42 | written, NOT RUN (interpreter blocked, ERRORS.md 2026-12-01/3); Claude runs `pytest -q` |

## CPU robustness pass (2026-12-01, Mistral Vibe wrote files; tests run by Claude)

Bootstrap CIs (patient-level, n=2000, seed 0) for every headline metric, decision-flip
attribution, registration sensitivity, and a training-free bone-FP filter on harmonised FDG.

| File | Role |
|---|---|
| `src/petct/stats.py` | `bootstrap_ci` (percentile, NaN-resamples skipped, n_valid logged), `kappa`, `icc_3_1` (Shrout & Fleiss 1979), `spearman`, `median_bias` — pure functions, module logger |
| `scripts/robustness_ci.py` | -> `docs/ci_table.csv`, `docs/ci_table.md`: Dice (FDG/PSMA, raw/harm), detection rate, PSMA TTB Spearman, discordant ICC(log1p)/bias (mL), kappa TheraP(RECIST-like)/VISION/FDG_screen at 1 mL/10 mm, raw+harm, all with 95% CI |
| `scripts/flip_analysis.py` | -> `docs/eligibility_flips.csv/.md`: every model!=expert decision with flipped criteria, values and rule-based cause (registration/borderline/fdg_bone_fp/fdg_other_fp/missed_fdg/psma_*) |
| `scripts/registration_sensitivity.py` | -> `docs/registration_sensitivity.csv`: discordant ICC/bias + FDG_screen kappa (harm) for all vs organ_dice>=0.65 vs >=0.70, with n and CIs |
| `scripts/bone_fp_filter.py` | streaming (Zenodo range + rclone, temp dirs, resumable) bone-FP filter on harmonised FDG -> `drive_sync/eval/bone_filter.csv` (filtered discordant mL m5/m10/m15, fdg dice, removed_ml, n_removed, removed_expert_ml) |
| `scripts/score_bone_filter.py` | -> `docs/bone_filter_score.csv`: FDG_screen kappa (harm, 1 mL, 10 mm) before vs after filter + bootstrap CI, expert-true FDG voxels removed |
| `tests/test_stats.py`, `tests/test_flip_analysis.py`, `tests/test_bone_filter.py` | synthetic-only tests (CI contains point; kappa 1 identical; ICC S&F 1979 = 0.71; flip causes; bone-filter rules) |

All scripts assert and print patient count 100 (scans 200) per ERRORS.md E19.

## 2026-12-07 — No-extra ablation scored + stdmask stability
| `scripts/score_noextra.py` | `drive_sync/eval/discordance_noextra.csv` (100/100) -> `docs/noextra_ablation.{csv,md}`: eligibility agreement for raw/harm vs oracle-FP-filtered raw_nx/harm_nx, 3x3 sensitivity grid |
| `scripts/stdmask_stability.py` | Kaggle `stdmask_radiomics.csv` (876 cases, 8483 lesions, FDG+PSMA) -> `docs/stdmask_stability.{csv,md}`: ICC(3,1) per feature for 1-voxel perturbation and expert-vs-41% re-delineation |
Not run: `scripts/domain_shift.py` — needs `drive_sync/eval/deep_psma_radiomics.csv` (streaming job `deep_psma_radiomics.py` never launched).

## 2026-12-07 — TheraTrace-Check + MedGemma 2 reporter scaffold
| `src/petct/check.py` | number (unit-aware, rounding-tolerant), decision and reason checks against build_report_table + trace |
| `src/petct/reporter.py` | prompt v1.0, fixed ELIGIBILITY line format |
| `scripts/modal_report.py` | Modal runner: MedGemma 2 4B (L40S) / 26B-A4B (A100-80GB), greedy, revision recorded. Not yet run. |
| `logs/run_deep_radiomics_loop.sh` | DEEP-PSMA radiomics streaming job, running locally |

## 2026-12-07 — anatomy pass (running)
| `src/petct/anatomy.py` | organ per lesion, PSMA criterion flags, FDG concordance, labelled PSMA/FDG coronal MIPs |
| `scripts/anatomy_pass.py` | streaming, 4 sources (expert/raw/harm/harm_nx) -> drive_sync/eval/anatomy_{psma,fdg}.csv + drive_sync/mips/*.png; in_expert flag per lesion. train_0001: 28 expert PSMA lesions, all bone. |

## 2026-12-07 — reporter v2 (template + MedGemma anatomy) and report documents
| `src/petct/report_v2.py` | case (lesions with organ, trace, 3x3 sensitivity, registration flag), template text, prompt v2.0 (image + DATA, no numbers) |
| `src/petct/check.py` `check_anatomy` | numbers in text, unknown IDs, site and status claims (list-aware), unlocated explanations, DATA ISSUES flags vs model-only regions |
| `scripts/build_cases.py`, `scripts/render_reports.py` | cases_v2.jsonl + fp_ids.json; per-case HTML (MIPs, tables, criteria, MedGemma text, check) in drive_sync/reports_html |
| `scripts/modal_report.py` | v2 arms image/text. Smoke: train_0001 x 4 sources, 4B, image: decisions 4/4; checker found 12 false contour alarms (expert), F2 status contradiction (harm, harm_nx), no lesion cited in 9/10 ineligible explanations |

## 2026-12-07 — prompt v3 (PET2Rep-style, zero-shot) and combined per-patient document
| `src/petct/report_v2.py` | ORGAN_GROUPS head-to-toe, organ_table (PSMA+FDG background uptake + lesion IDs), SYSTEM_V3, build_messages_v3 (MIP + 2 fusion images; source and patient id not sent) |
| `src/petct/check.py` | v3 section names; numbers="check" validates every number against the case (allowed_values_case) |
| `scripts/build_cases.py` | + cases_v3.jsonl |
| `scripts/render_reports.py` | one HTML per patient: fusion slices, cross-source comparison, per-source MIP/summary/criteria/organs/lesions/MedGemma/check |
| `scripts/modal_report.py` | v3 path (reports_v3_<model>.jsonl), max_new_tokens 3072. Not yet run on 26B. |

## 2026-12-07 — decision margin
| `scripts/decision_margin.py` | margin to flipping each rule on expert labels; agreement near vs far (exploratory cut-offs) -> docs/decision_margin.{csv,md}. VISION κ near 0.49 / far 0.84; FDG screen 0.29 / 0.51; rules-engine TheraP saturated in 77/100 (0 flips). README now labels which TheraP definition each number uses. |

## 2026-12-07 — rules 2.0 (RECIST-like TheraP)
eligibility.evaluate default therap="recist" (<= 5 targets, long axis >= 10 mm, largest first); score_eligibility reproduces the
headline (expert 27 eligible; harm κ 0.521). decision_margin TheraP near 59 pts/13 flips/κ 0.47, far 41/5/0.60; saturation 0/100.
Legacy scripts (registration_sensitivity, score_bone_filter, flip_analysis, robustness_ci, score_noextra) pinned to "all_measurable".
Anatomy pass restarted (long_axis_mm per lesion).

## 2026-12-07 — per-patient lesion breakdown
| `scripts/per_patient_lesions.py` | common / missed / extra per patient x tracer x model, all lesions and >= 0.5 mL -> docs/per_patient_lesions.{csv,md}. FDG: 23/100 patients miss > 25% of expert volume (train_0098 all 46 lesions, 163 mL); PSMA: 3/100. |

## 2026-12-08 — pre-MedGemma build (no Modal spend)
| step | result |
|---|---|
| anatomy pass (100 patients, long_axis) + build_cases + render_reports | 400 v3 cases, 100 combined documents |
| `scripts/domain_shift.py` (STDMASK_CSV=drive_sync/eval/kaggle_stdmask/stdmask_radiomics.csv) | missed lesions more out-of-domain (FDG p=3e-9, PSMA p=2e-12); autoPET side >=100 voxels only (size confound) |
| `scripts/build_review_cases.py` | 100 review cases (harm vs expert) + no-LLM review template; docs/review_tags.md: unexplained by rules ~42% of missed volume |
| `report_v2.template_v3` | no-LLM baseline arm for v3; 0/400 unfaithful |
| `scripts/build_perturbations.py` | 30 perturbed cases (5 patients x 6 kinds, seed 42) |
| `scripts/modal_report.py` | accepts review_cases.jsonl and perturb_cases.jsonl (own output files, resume-safe) |

## 2026-12-08 — first MedGemma 2 26B smoke run (Modal A100-80GB)
| run | result |
|---|---|
| v3 train_0001 x 4 sources | 4 reports, 36-41 s each, decisions 4/4 correct, 0 checker errors. By hand: 3 errors the checker misses (FDG skeleton "no FDG-avid lesions" while F1-F4 are bone; "no FDG+/PSMA- disease" while F2 is discordant; P2 "below SUVmax 10" at 28.7) -> negation / absence check needed |
| review train_0098 | faithful (0 errors); all 7 cited lesion sites and SUVmax correct; names complete FDG failure + faint/diffuse bone as main mode |
| spend ledger | $0.14 GPU generation only; load_seconds recorded as 0, so weight download / load is NOT in the ledger -> check modal.com usage |

## 2026-12-08 — rules 2.1 and review 1.1
| change | result |
|---|---|
| rules 2.1 (E27) | empty FDG segmentation -> FDG criterion not assessable -> "indeterminate (review)"; 16 model decisions in 4 patients |
| review 1.1 | MedGemma review DATA adds model-only regions (model-MIP IDs, site, SUVmax, mL) and expert vs model decisions; asks which segmentation difference causes each changed decision |
| documents | eligibility table shows "? not assessable" and INDETERMINATE (review) |

## 2026-12-08 — chain first, expert comparison after
| step | result |
|---|---|
| `scripts/unexplained_pass.py` (background, ~100 s/patient) | expert-free uptake above the scan cut-off, outside normal organs and the model; train_0098 FDG 205 mL with an empty model |
| `src/petct/pipeline_qc.py` + `scripts/build_pipeline.py` | QC 1.0 (thresholds fixed a priori): no_lesions, unexplained_uptake (>= 5 mL and >= 25% of model volume), physiological_site, AUTO/REVIEW |
| `scripts/eval_qc.py` (code QC only, unexplained not yet available) | REVIEW 3/100; needs review (truth) 49; **34 patients with a wrong automatic decision released as AUTO** |
| exploratory, not adopted | expert-free "borderline" flag (grid flip or within 25% of a cut-off) catches 27/54 wrong rule decisions but sends 61/100 to review; VISION errors 0/15 caught |
| prompt v4 (blind) | free-form report on the model outlines + QC data; MedGemma's own 'PSMA QC / FDG QC: accept or flag' lines |
| documents | A. pipeline (no expert), B. comparison with the expert (B3: was the pipeline right), C. earlier reports |
| `scripts/eval_qc.py` variant ladder | V0 no QC (rules 2.0) -> V1 rules 2.1 -> V2 +no-lesions -> V3 +unexplained uptake -> V4 +borderline (exploratory) -> V5/V6 +MedGemma QC; same expert truth for all; per patient in docs/eval_qc.csv and section B3 of each document |
| `scripts/run_pipeline.sh` | one command: build_pipeline -> eval_qc -> render_reports |
| 2026-12-10 | **repository restructure** | Claude | `theratrace.py` single entry point (stages segment → figures); `src/petct/medgemma.py` (job building + generation shared by `scripts/modal_report.py` and new `scripts/review_local.py`); new `scripts/segment_lesiontracer.py` (Colab/local GPU, same settings as the published L4 run); `petct.stream.pred_root/pred_copy_cmd` (PETCT_PRED_DIR = local predictions, else Drive via rclone) wired into 10 scripts; one-off scripts moved to `scripts/archive/`; `scripts/kaggle_stdmask` → `scripts/radiomics_kaggle`; `requirements-gpu.txt` | – | 42 | 140 tests pass; no GPU run |
| 2026-12-14 | **decision-margin AUC** | Claude | new `scripts/evaluation/margin_auc.py` (added to the `evaluate` stage): distance of each decisive model-outline value from its cut-off as a continuous review score; outputs `docs/margin_auc.{json,md}`. AUC for any discordance 0.62 (0.50–0.73), VISION-like 0.73, FDG screen 0.63, TheraP-like 0.45; 85% sensitivity needs 71/100 flagged. Replaces the binary AI near-threshold trigger in the preprint (Methods, Results, Discussion, abstract; trigger table rows removed) | – | 42 | 157 tests pass; exploratory, same 100 patients |
| 2026-12-14 | **false-positive metrics** | Claude | `paper_metrics.py` segmentation(): patients with ≥ 1 false-positive lesion, false-positive lesions and volume (mL) per patient, false-positive share of model volume (harmonised). PSMA: 75/100 patients, median 2 (IQR 1–3), 2.7 mL, 0.6% of model volume; FDG: 67/100, 1 (0–2), 0.7 mL, 1.4%. Added to Table 2, Results, Metrics. Corrected preprint: fp_by_organ.csv is % of FP volume, not counts | – | 42 | existing metrics unchanged (JSON additions only) |
| 2026-12-14 | **preprint simplified** | Claude | abstract cut to six headline numbers; one result per Results paragraph; SUVmax, total-volume Bland-Altman, idealised false-positive filter, review-text error rates and checker precision moved to the Supplement (new Supplementary Fig. S1, Table 5 → Supplementary Table S5); Fig. 4 reduced to 4 panels (`paper_figures.fig2("main"/"supp")`), Fig. 6 panel c (filter) removed; raw false positives (`raw_fp_*` in paper_metrics.json) added | – | 42 | no analysis removed; numbers unchanged |

## 2026-12-15 — medRxiv preparation
- Added DOIs to the references from PubMed/Crossref, a word count (abstract 338, main text 5,195) and a not-peer-reviewed disclaimer. Fixed the "-like" naming; stated that the criteria are PET-only simulated versions; renumbered Supplementary Tables S3–S5 in citation order. Redrew Fig. 2a (paper_figures.fig1; RULES labels now TheraP-like/VISION-like). Ran a blind Mistral review (round2/vibe_review.md). Backup: preprint/reviews/TheraTrace_preprint_2026-12-15_before_medrxiv.docx.
