# Rules for every coding agent (Mistral Vibe executes, Claude orchestrates)

## Project
TheraTrace-Check: open autoPET III (FDG + PSMA) feature dataset, a numeric-faithfulness
metric for PET reports, and a tool-grounded MedGemma reporter. Released on Hugging Face.

## Hard rules
1. **Python 3.10+, PyTorch for any model code.** No TensorFlow.
2. **Every line explained.** Each non-trivial line has a trailing or preceding `#` comment
   saying *why*, not just what. Every function has a docstring: purpose, args (with units),
   returns, raises.
3. **Everything logged.** Use `petct.runlog.get_logger(__name__)`; never `print` in `src/`.
4. **Every test documented.** Each test function has a docstring stating the claim it checks.
   After running tests, append results to `TESTS.md`.
5. **Every error documented.** Any failure during development or runs goes in `ERRORS.md`:
   date, symptom (exact message), cause, fix, commit.
6. **No raw data on the Mac.** Imaging data lives on Colab VM disk / Google Drive only.
   Tests use small synthetic arrays generated in the test.
   Exception (user decision 2026-12-07): derived 2D MIP renders (PNG, with mask overlays) may be sent
   to Modal for the MedGemma reporter. Volumes (NIfTI) never leave Colab/Drive.
7. **Determinism.** Seeds are explicit arguments; default seed 42.
8. **Units.** PET voxels are SUVbw (g/mL). Volumes in mL. Spacing in mm.
9. Do not touch files outside this repo. Do not add dependencies not in `requirements.txt`
   without saying so in your final message.

## Layout
- `src/petct/` library code · `tests/` pytest · `notebooks/` Colab entry points
- `configs/` YAML · `RUNLOG.md` `ERRORS.md` `TESTS.md` traceability logs
