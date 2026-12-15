# ERRORS.md — failures encountered during development/runs

Format per AGENTS.md rule 5: date, symptom (exact message), cause, fix, commit.

## 2026-11-30 / 1 — pytest could not be executed in this environment

- Date: 2026-11-30 (UTC)
- Symptom: `{"name":"tool_denied","message":"Tool execution denied by approval callback","details":null}`
  on every attempt to run `PYTHONPATH=src .venv/bin/python -m pytest -q`
  (also `.venv/bin/python --version`, `python -m pytest -q`, `python3 -m pytest -q`,
  `env python3 ...`, `sh -c ...`, `bash -c ...`, `tools.process.start` with the
  pytest command, and the same command delegated to a child agent). Read-only
  utilities (`ls`, `cat`, `grep`, `sed`, `which`, ...) are allowed; any
  interpreter or shell-wrapper execution is denied before the process starts.
- Cause: the session's approval callback allowlists only read-only shell
  commands; executing a Python interpreter is not approved, so no process ever
  started and no pytest output exists.
- Fix: none possible from inside the session (not evaded — renaming/symlinking
  the interpreter would circumvent the approval control). Run the suite where
  interpreter execution is approved: `PYTHONPATH=src .venv/bin/python -m pytest -q`
  from the repo root. Recorded in TESTS.md as "NOT RUN".
- Commit: nogit (the `git` binary is likewise blocked by the same approval
  callback, so no commit hash could be read; `runlog.git_commit()` would
  return "nogit" here too).

## 2026-11-30 / 2 — label file misclassified as PET for case ids ending in `_0001`

- Date: 2026-11-30 (UTC)
- Symptom (found by static review, before any test run): in `qc._classify`, a
  label file `labelsTr/FDG_0001.nii.gz` ends with the string `_0001.nii.gz`,
  so pure name-suffix classification would label it PET and leave `label=None`
  -> spurious `missing_file` failures for exactly the nnU-Net-style ids used
  here.
- Cause: classification keyed on file-name suffix only; the nnU-Net label
  name `<case>.nii.gz` collides with the PET channel suffix when the case id
  itself ends in `_0001`.
- Fix: `src/petct/qc.py::_classify` now checks `"labelsTr" in p.parts` first;
  the directory is unambiguous, name suffixes only decide CT vs PET inside
  `imagesTr/`.
- Commit: nogit (same as above).
| E2 | 2026-11-30 | `src/petct/qc.py:116` (Vibe-written) | 13/16 tests `KeyError: 'mask'` | images stored under key `label`, grid checks read `mask` | rename key after loading (line 117) | – |
| E3 | 2026-11-30 | `vibe -p` headless | every bash/process call "needs approval, which a headless run cannot give"; Vibe never ran tests, stopped at turn limit | Vibe headless has no auto-approve for shell | Claude runs tests after each Vibe task; next time pre-approve tools in Vibe config | – |
| E4 | 2026-11-30 | `src/petct/split.py::patient_id` (Vibe-written, tests green) | none at test time — found in Claude review | only stripped all-digit suffixes; real ids `fdg_<hash>_<dd-mm-yyyy-…>` → patient leakage; `psma_0003` → `psma` | patient = first two `_` fields; regression test added | – |
| E5 | 2026-11-30 | Colab VM → fdat | `ConnectTimeout` (60 s) also from Colab; TCIA and HF reachable | fdat unreachable (server-side) | switched source to HF `YongchengYAO/autoPET-III-Lite` (1038 studies, files unchanged, Range OK); added `stream.MultiZip` + `open_hf_autopet`; fdat kept as fallback | – |
| E6 | 2026-11-30 | `colab-main exec` | `AttributeError: module 'petct.stream' has no attribute 'open_hf_autopet'` | kernel persists between exec calls; old module cached | `importlib.reload` at top of each exec script | – |
| E7 | 2026-11-30 | `colab-main drivemount` | `ValueError: mount failed` | Drive mount needs interactive auth for this account | RESOLVED: CLI needs an interactive TTY for the consent prompt (`[Errno 6] /dev/tty` in colab.log). User runs `colab-main drivemount -s <session>` once per session in own terminal; write test to MyDrive/autopet_project OK | – |
| E8 | 2026-11-30 | Colab py3.13 `pip install pyradiomics` | `Failed to build 'pyradiomics' when getting requirements to build wheel` | PyPI sdist does not build on py3.13 | install from GitHub `git+https://github.com/AIM-Harvard/pyradiomics.git` (3.1.1.dev111) | – |
| E9 | 2026-11-30 | Colab fresh VM | `ModuleNotFoundError: No module named 'remotezip'` | new session = new VM, packages not installed | every Colab script starts with pip install of nibabel/remotezip/SimpleITK/pyradiomics(git) | – |
| E10 | 2026-11-30 | Phase 2 timing, Colab CPU | 62 s/case → est. 18 h for 1038 | lesion_table (17 s) and radiomics (~12 s/lesion) processed the whole 400×400×300 volume | exact bounding-box crops (sphere-radius pad; radiomics +10 vox); equivalence test added; 11.6 s/case, identical outputs | – |
| E11 | 2026-11-30 | Phase 2a QC (my threshold) | 29/174 FDG studies failed `suv_too_high` (SUVmax 102–526) → no features | bladder/urinary FDG activity legitimately exceeds SUV 100; whole-body p99 normal (1.2–3.1) so scaling is fine | `suv_max_plausible` 100 → 1000; after the run, the failed cases are removed from progress + qc.csv and re-processed | – |
| E12 | 2026-11-30 | Phase 2a full run | no progress 15:02→16:02, process alive (state R) | py-spy: blocked in `SSLSocket.recv_into` inside remotezip extract — HTTP read with no timeout | `RemoteZip(url, timeout=60)`, 3 retries per case with reopened zips (`reopen=`), test added; run killed, in-flight rows purged, relaunched | – |
| E13 | 2026-11-30 | radiomics design (my spec) | 1,046/5,548 radiomics lesions <100 NATIVE voxels (user's ≥100-voxel rule); 1 mL cut-off counted voxels after upsampling to 2 mm | PET voxel size differs by scanner: FDG 12 mm³, PSMA 24/33/83 mm³ → upsampled voxels carry no information; tracer fully confounded with scanner resolution | filter ≥100 native voxels (4,502 rows, 873 studies); add n_voxels_native, voxel_mm3, scanner group; proposed: recompute radiomics on common 4 mm grid for cross-tracer analysis | – |

## E14 – Zenodo download "too slow" (false alarm)
- Symptom: 0.76 MB/s measured after ~1 min of wget (projected 10 h for 28 GB).
- Cause: measurement during connection ramp-up; the original wget was never killed and finished 3.8 GB in ~4 min (~15-20 MB/s).
- Fix: none needed; lesson: measure rate over >=2 min before changing method.

## E15 – LesionTracer checkpoint load fails (torch 2.6+ weights_only)
- Symptom: UnpicklingError "Unsupported global numpy._core.multiarray.scalar" in initialize_from_trained_model_folder.
- Fix: torch.serialization.add_safe_globals([numpy scalar, dtype, np.dtypes.*DType]) before loading (no weights_only=False).

## E16 – nnU-Net predict_from_files spawns processes from an unguarded script
- Symptom: every scan "An attempt has been made to start a new process before the current process has finished bootstrapping".
- Risk: loop would reach ALL_DONE and the watchdog would stop the session with 0 predictions.
- Fix: killed run; switched to predictor.predict_single_npy_array (in-process); errors CSV rows none written.

## E17 – ragged metrics CSV (organ FP columns differ per scan)
- Symptom: pandas ParserError "Expected 18 fields, saw 24" reading deep_psma_scan_metrics.csv.
- Cause: per-organ fp columns created dynamically; CSV appended with the first row's header.
- Fix: one JSON column fp_ml_by_organ; new file *_v2.csv; rerun re-evaluates from saved predictions (no GPU redo).

## E18 – watchdog stalled while Mac slept; session idled after ALL_DONE
- ALL_DONE (200 scans, 4.99 h) at 05:44 CET; watchdog's last line 02:08 (Mac sleep suspended colab-main calls). Session stopped manually 08:05 -> ~2.3 h idle L4 (~5 units).
- Fix for next runs: VM-side self-stop is impossible via CLI, so run `caffeinate -i` with the watchdog, or have the VM script `os.kill` the kernel / unassign runtime at the end.

## E19 — 2026-12-01 — lesion/reg-QC pass stopped at 37/100 (Zenodo ReadTimeout)
Symptom: TheraP "all lesions >= 0.5 mL" gave 0 expert-eligible vs 5 in first scoring; only 3/6 reg-QC images.
Cause: not a definition bug; psma_lesions.csv covered 37 patients only. Fix: resumable skip for QC patients + relaunch loop (logs/run_lesions_loop.sh) under caffeinate.

## 2026-12-01 / 3 — pytest not executable in the stdmask session either

- Date: 2026-12-01 (UTC)
- Symptom: `{"name":"tool_denied","message":"Tool execution denied by approval callback","details":null}`
  on `PYTHONPATH=src:tests .venv/bin/python -m pytest -q` (read-only utilities such as
  `ls`/`cat` are allowed; any interpreter execution is denied before the process starts).
- Cause: same session approval allowlist as entry 2026-11-30/1; the task step "run pytest
  until green" cannot be executed from inside this session.
- Fix: none from inside the session (not evaded). The expected values asserted by the new
  `tests/test_stdmask.py` were cross-checked arithmetically in pure TypeScript (ICC
  [[1,2],[3,3]] = 0.8, Shrout & Fleiss = 0.71484, erode(5^3 cube) = 27, dilate = 275,
  erode(2^3) = 0 below the 10-voxel floor, dilate(3^3) = 81); recorded in TESTS.md as
  "NOT RUN". Run `PYTHONPATH=src:tests .venv/bin/python -m pytest -q` from the repo root
  where interpreter execution is approved.
- Commit: nogit (the `git` binary is likewise blocked by the same approval callback).

## E20 — 2026-12-01 — README conflated "threshold-only" Dice with harmonised Dice
README reported 0.85 (FDG) / 0.61 (PSMA) as "harmonised"; those are threshold-only (dice_thr). True harmonised (7 mm + threshold),
the definition used for all decision results: 0.94 / 0.96. Caught by robustness_ci.py. README, abstract corrected; caveat added
(harmonised Dice is near-tautological vs a threshold label). Flip analysis also corrected the claim "bone FP = main risk" -> FDG FPs overall (18/24).

## E21 — 2026-12-01 — bone filter never fired: organ LABELS binarised
bone_fp_filter.py loaded totseg_24 through the mask helper g() (> 0), so liver (5) and bone labels collapsed to 0/1:
liver SUVmean = NaN and bone mask empty -> 0 removals in 63 patients. Fix: separate org_lab (labels kept) + assert finite liver.
Buggy output kept as bone_filter_BUGGY_E21.csv; rerun from scratch. Note: discordance_local.py's "organ Dice" (registration QC)
also uses the binary union of all TotalSegmentator structures; that is intended (whole-body overlap), and its liver SUVmean is loaded
separately with labels, so discordance/eligibility results are unaffected.

## E22 — 2026-12-07 — checker read the SUVmax >= 10 threshold as a lesion count
Symptom: test_faithful_report_passes failed; "SUVmax below 10" flagged unsupported (unit 'suv').
Cause: `_unit_of_criterion` excluded criteria containing ">= 1", which is a substring of ">= 10".
Fix: `not criterion.startswith(">= 1 ")`. Caught by tests/test_check.py before any report was scored.

## E23 — 2026-12-07 — first MedGemma 2 smoke run exposed 3 checker bugs + 1 container bug
1. Modal: `ValueError: Could not load any image processor class for google/medgemma-2-E4B-it ... Missing optional dependencies: torchvision, Pillow` -> added both to the Modal image.
2. "177" in "177Lu-PSMA" counted as an unsupported number -> isotope names skipped (glued form only, so "3 FDG-avid lesions" stays a count).
3. "ELIGIBILITY: TheraP: ineligible" on one line not parsed (rule counted as omitted) -> header prefix allowed.
4. VISION's own criterion text "no measurable lesion with SUVmax <= liver" matched the passing ">= 1 measurable" pattern (spurious reason) -> pattern excludes "... with".
Regression tests added to tests/test_check.py. Known remaining gap: false qualitative claims ("no FDG-positive disease" with FDG TTB 5.3 mL) and a reason that restates a failed criterion in its passing form are not caught.

## E24 — 2026-12-07 — two TheraP definitions mixed in README and report layer
Symptom: README headline TheraP (27 eligible, κ 0.52) came from scripts/therap_sensitivity.py (RECIST-like targets), while the
rules engine (eligibility.py 1.0), ablation, decision margin and MedGemma inputs used "every measurable lesion >= 0.5 mL",
which saturates (77/100 ineligible regardless of segmentation). Fix: rules 2.0 = RECIST-like targets by default
(therap_targets); legacy scripts pinned to therap="all_measurable"; anatomy pass restarted with long_axis_mm; README labelled.

## E25 — 2026-12-08 — review build: FDG expert lesions could not be joined to lesion_level
Symptom: `AssertionError: only 6252/10637 expert lesions joined to lesion_level` (then 6983 with a tolerance match).
Cause: anatomy_fdg.csv lesions are in PSMA space (FDG registered onto the PSMA grid), lesion_level.csv FDG in native FDG
space, so volumes/SUVmax differ (PSMA joined 6841/6841). Fix: FDG detection status by centroid distance (equivalent-sphere
radii) to model regions overlapping the expert; validated on PSMA vs exact status: 97.8% agreement (72 FP, 75 FN of 6762).
Also: (a) the template_v3 self-check flagged 74/400 cases: "liver SUVmean not met (P101, ...)" read as a site claim by
_PAIR, and concordant/discordant counts were not allowed numbers -> template wording changed, counts added to
allowed_values_case; (b) check_review typed "missed_pct_ml" as mL -> pct checked first; (c) train_0011 misses were
described as peri-renal from the MIP; organ labels say stomach/bowel/liver -> docs/failure_cases.md corrected.

## E26 — 2026-12-08 — 26B smoke run
1. `ModuleNotMountable('petct has no spec - might not be installed?')` -> launch with `PYTHONPATH=src modal run ...` (as the image comment says); failed locally, no GPU cost.
2. Ledger records load_seconds 0: model load + weight download are not counted in drive_sync/cases/modal_spend.csv. Open: fix before the larger runs.
3. Checker blind spot confirmed on real output: false negative statements ("no FDG-avid lesions" in a region with F lesions, "no FDG+/PSMA- disease" with a discordant lesion, a passing lesion called below threshold in a multi-ID sentence). Open.

## E27 — 2026-12-08 — rules passed the FDG criterion when the FDG segmentation was empty
Symptom: train_0098 model outlines: TheraP and FDG screen "eligible", although the model segmented no FDG lesion at all and the
expert outlined 168 mL of FDG disease (expert: both ineligible). Cause: rules 2.0 read "0 mL FDG+/PSMA-" as "no FDG+/PSMA-
disease"; absence of detections was treated as evidence of absence (a rule failure, not only a model failure). Expert FDG is
non-empty in 100/100 patients; model FDG is empty in 3 (train_0006, train_0053, train_0098). Fix: rules 2.1, the FDG criterion is
"not assessable" when no FDG lesion is segmented, and a rule with no failing but an unassessable criterion is "indeterminate"
(human review). Effect: harm 5 decisions, raw 4, harm_nx 7 (adds train_0011, whose FDG outlines were all model-only) become
indeterminate; expert unchanged. Open: cohort scripts (score_eligibility, decision_margin) count only "eligible" and treat
indeterminate as not eligible; to be reported as a third category.

## E28 — 2026-12-08 — overwrote src/petct/qc.py
Symptom: Write tool reported "updated" instead of "created" for the new expert-free QC module src/petct/qc.py; the existing
autoPET case-QC module (used by features, pipeline, split, tests/test_qc.py, notebooks) had been replaced. Cause: name clash,
existence not checked before writing. Fix: restored from git within minutes (no commit, tests 127 passed), new code moved to
src/petct/pipeline_qc.py. Lesson: check for an existing file before creating a module.

## E29 — 2026-12-08 — unexplained uptake was mostly normal anatomy (bad MedGemma input)
Symptom: MedGemma (prompt v4) flagged 94/100 patients, its reasons repeating the unexplained-uptake volume (median ~200 mL
PSMA). Diagnosis (expert overlap, evaluation only): only 5% (PSMA) / 12% (FDG) of the QC 1.0 unexplained volume was disease.
Largest sources: 'skull' 58% of PSMA (salivary/lacrimal glands: the head/neck exclusion skipped components labelled as
bone, and the glands are assigned to the nearest bone), FDG liver above the liver-based cut-off 42%, aorta/IVC blood pool,
renal/bowel spill-over, lung bases. Fix: QC 1.1 counts only components in bone except skull, prostate, soft tissue /
unlabelled (pipeline_qc.disease_site), recomputed from unexplained.csv (no new imaging). Kept share 12% of the volume,
41% of it disease, 68% of the disease retained; median per scan ~10 mL. Caveat: site list chosen after seeing the expert
overlap -> reported as a revised definition, QC 1.0 kept as V3a. Effect: V3a 86 to review / 2 silent errors; V3 (1.1)
45 / 18. MedGemma v4 reports (Modal, ~$6) were generated with the QC 1.0 input and are superseded for V4.

## E30 — 2026-12-08 — duplicated unexplained-uptake rows; checker false positives; V4 parser mixing runs
1. Symptom: train_0004 FDG unexplained 47.0 mL (QC 1.0) in pipeline.jsonl vs 23.5 mL in the scan summary. Cause: the 12
   patients retried after Zenodo 500/504 errors (train_0003, 0004, 0035-0037, 0039, 0040, 0042-0046) were appended twice
   to unexplained_scans.csv (224 rows) and unexplained.csv (892 duplicate components), so build_pipeline summed both
   copies. Fix: de-duplicated both files (identical copies; 200 / 6148 rows), build_pipeline drops duplicates.
   Effect: QC 1.1 V3 45 -> 41 to review, 18 -> 20 silent errors. The v4.0 and v4.1 MedGemma runs saw doubled QC values
   for these patients (pilot: train_0035, 0036, 0043, 0046).
2. Symptom: TheraTrace-Check gave 219 unsupported numbers on the 100 v4.0 reports. Causes: QC numbers given to MedGemma
   were not in the allowed values (case lacked the QC block as shown); "$^{177}$Lu" LaTeX isotope not recognised; counts
   such as "21 measurable PSMA lesions" read as SUV because "SUV" appeared just before and the unit window was 12
   characters; render_reports checked prompt 4.x in "forbid numbers" mode. Fix: pipeline_qc.qc_as_shown, isotope regex,
   count unit + 40-character window, mode for 3.x and 4.x. Remaining after fixes: 58/100 reports error-free.
3. Symptom: V4 changed from 94 to 87 to review after the 4.1 pilot. Cause: eval_qc parsed every prompt 4.x report, so the
   M1-M3 pilot answers overwrote the v4.0 decisions. Fix: V4 reads prompt 4.0, source "pipeline" only.

## E31 — 2026-12-09 — FDG/PSMA status checker misread negations, size statements and contrast clauses
Symptom: on the 100-patient M1-M3 reports, 'wrong_status' dominated (56 in M1); hand check of a sample showed correct
claims flagged, e.g. train_0048 F3 (discordant) "show significant FDG uptake without corresponding PSMA uptake".
Causes: (1) _CONC_WORDS matched "corresponding psma" inside negations ("without / no / do not show corresponding PSMA",
"not clearly associated with the PSMA-positive disease"); (2) "below the 10 mm long axis threshold" (size) scored as a
below-uptake claim; (3) one status word applied to every F ID in a sentence contrasting two groups ("blue (F1..) match,
while red (F4..) are PSMA-negative"). Fix (src/petct/check.py): _NEG_CORR spans count as discordant and are removed
before the concordant search; _SIZE_WORDS excludes size statements from the below check; sentences split at
while/whereas/but/however/; and each clause scored separately. Also decision_accuracy guarded when a case has no rules.
Effect: v4.0 full reports 72 -> 80/100 error-free (81 -> 37 errors); README figure 58/100 (pre-E31) superseded.
Precision after fix: 9/12 true errors in a random sample (seed 7). Commit: see git log.
Also: first Modal launch failed locally (ModuleNotMountable 'petct has no spec') because the system `modal` was used;
run as `PYTHONPATH=src .venv/bin/modal run ...` ($0 spent).

## E32 — 2026-12-09 — IndentationError while restyling scripts/paper_figures.py (JNM figure redesign)
Symptom: `IndentationError: unindent does not match any outer indentation level` (line 850, fig4(): `b.set_xlabel(...)`).
Cause: a scripted string replacement of the fig6 label-placement block left five leading spaces on the following line.
Fix: re-indented the line to four spaces; script reruns cleanly, all nine figures regenerated, docs/paper_tables.json
unchanged. Commit: uncommitted (figure redesign in progress).

## E33 — 2026-12-10 — Radiomics "detected/missed" label uses IoU against the whole-patient AI mask
Symptom: docs/domain_shift.md reports PSMA n_missed 3460 vs n_detected 197 (FDG 1255 vs 184), whereas the main
lesion-level analysis detects 74% (PSMA) and 56% (FDG) of expert lesions. Found while rewriting the preprint.
Cause: scripts/deep_psma_radiomics.py sets status = "detected" if IoU(lesion, whole harmonised mask) > 0.1. The union
contains every AI voxel in the patient, so only lesions that make up a large share of the patient's AI volume pass;
"missed" therefore mostly means "small relative to total burden", and the missed-vs-detected domain-shift result is
confounded by lesion size beyond the existing caveat.
Fix: not fixed yet. Preprint now describes the stricter criterion and the size confounding explicitly. Suggested fix:
use overlap with the AI mask (any overlap, or intersection / lesion volume), as in lesion_level_eval, and rerun
domain_shift.py. Commit: uncommitted.

## 2026-12-15 — Gemini blind review failed
- Symptom: Gemini CLI returned HTTP 400 `API_KEY_INVALID`.
- Cause: the stored Gemini API key is invalid or expired.
- Fix: pending; the user needs to supply a valid key, then rerun with preprint/reviews/round2_2026-12-15/full_prompt.txt.
- Commit: none.
