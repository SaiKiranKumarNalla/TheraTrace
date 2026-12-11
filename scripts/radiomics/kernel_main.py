"""Kaggle kernel main: FDG + PSMA lesion radiomics on standardised (41% SUVmax) masks + 1-voxel perturbations.

For every FDG case of autoPET-III-Lite (HF mirror, streamed via HTTP range requests --
only the Images-PET and Masks zips are opened, the CT zip is skipped to halve the
download) each 26-connected expert lesion with >= 100 native voxels (ERRORS.md E13)
is described by pyradiomics features on four mask variants: "expert", "std41"
(EANM 41% SUVmax sub-volume, petct.stdmask.standardise_mask), "std41_erode" and
"std41_dilate" (1-voxel 6-connected perturbations, petct.stdmask.perturb_mask).
One row per (case_id, lesion_id, variant) is appended to
/kaggle/working/stdmask_radiomics.csv after every case, so a Kaggle restart resumes
by skipping case_ids already present. Cases are processed with a
ProcessPoolExecutor(4); each worker keeps its own remote-zip connections.

Run on Kaggle as a script kernel built by build_kernel.py; locally with
PYTHONPATH=src python scripts/radiomics/kernel_main.py (writes to STDMASK_OUT,
default /kaggle/working/stdmask_radiomics.csv).
"""
from __future__ import annotations

import logging  # silence pyradiomics INFO in workers
import os  # STDMASK_OUT override for local smoke runs
import tempfile  # per-case scratch dir on the VM disk
from concurrent.futures import ProcessPoolExecutor, as_completed  # 4-way case parallelism
from pathlib import Path  # output/scratch paths

import nibabel as nib  # NIfTI reading
import numpy as np  # voxel math
import pandas as pd  # resumable CSV append
import yaml  # optional configs/data.yaml load (repo runs)

from petct.runlog import get_logger
from petct.stream import group_cases, open_hf_autopet  # HF range-request streaming
from petct.features import label_lesions, radiomics_features  # 26-conn labelling + pyradiomics
from petct.stdmask import perturb_mask, standardise_mask  # 41% mask + perturbations

log = get_logger(__name__, "kernel_main")

OUT_CSV = Path(os.environ.get("STDMASK_OUT", "/kaggle/working/stdmask_radiomics.csv"))  # Kaggle working dir
HF_REPO = "YongchengYAO/autoPET-III-Lite"  # HF mirror (E5: fdat unreachable)
# CT zip deliberately not opened: this job needs PET + mask only, halving the download
HF_FILES = ("Images-PET.zip", "Masks.zip")
MIN_NATIVE_VOXELS = 100  # E13: >=100 native voxels, else texture encodes scanner resolution, not tumour
N_WORKERS = 4  # ProcessPoolExecutor size (Kaggle CPU quota)
VARIANTS = ("expert", "std41", "std41_erode", "std41_dilate")  # mask variants written per lesion
BASE_COLUMNS = ["case_id", "lesion_id", "variant", "n_voxels_expert", "n_voxels_native"]  # fixed leading columns


def _load_cfg() -> dict:
    """Parsed configs/data.yaml when available (repo checkout), else an embedded default.

    Returns:
        Config dict with a ``radiomics`` block. The embedded default is identical
        to the radiomics block of configs/data.yaml (binWidth 0.25 SUVbw grey
        levels, 2 mm isotropic resampling, min_volume_ml 1.0 mL), so the flat
        Kaggle kernel (no configs/ dir) and a local repo run use the same settings.
    """
    p = Path(__file__).resolve().parents[2] / "configs" / "data.yaml"  # repo root when run from scripts/
    if p.exists():
        return yaml.safe_load(p.read_text())
    return {"radiomics": {"binWidth": 0.25, "resampledPixelSpacing": [2.0, 2.0, 2.0], "min_volume_ml": 1.0}}


CFG = _load_cfg()  # module-level so forked workers inherit it without re-reading any file

_WORKER_ZIP = None  # per-process MultiZip handle, opened once by the pool initializer


def _init_worker(repo: str, files: tuple[str, ...]) -> None:
    """Pool initializer: open this worker process's own remote zips (range GETs are per-process).

    Args:
        repo: HF dataset repo id.
        files: which of the three zips to open (PET + Masks; CT skipped).
    """
    global _WORKER_ZIP
    _WORKER_ZIP = open_hf_autopet(repo, files=files)
    logging.getLogger("radiomics").setLevel(logging.ERROR)  # pyradiomics INFO lines would flood the log


def process_case(case_id: str, members: list[str]) -> list[dict]:
    """Extract one case's PET + mask members and compute all mask-variant radiomics rows.

    Args:
        case_id: autoPET case id, e.g. "FDG_0001" (FDG-only filtering happens in the caller).
        members: this case's zip member names (``Images-PET/<case>_0001.nii.gz`` and
            ``Masks/<case>.nii.gz``); the CT member is never downloaded.
    Returns:
        List of row dicts, one per (lesion, variant): keys ``case_id``,
        ``lesion_id`` (26-connected component id), ``variant`` (one of VARIANTS),
        ``n_voxels_expert`` (native voxels of the expert lesion, >= 100),
        ``n_voxels_native`` (native voxels of that variant's mask) plus all
        pyradiomics feature keys (missing -> NaN when radiomics_features returned
        {}, e.g. a std41 variant below radiomics.min_volume_ml). Empty list if the
        case has no lesion with >= MIN_NATIVE_VOXELS voxels.
    """
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:  # scratch on VM disk, wiped per case
        paths = {m: Path(_WORKER_ZIP.extract(m, Path(tmp))) for m in members}  # range GETs
        # directory names decide the file role (E2: a case id may itself end in "_0001")
        pet_path = next(p for m, p in paths.items() if "Images-PET" in m)
        mask_path = next(p for m, p in paths.items() if "Masks" in m)
        pet_img = nib.load(str(pet_path))
        pet = pet_img.get_fdata(dtype=np.float32)  # SUVbw g/mL; float32 halves memory vs float64
        spacing = tuple(float(s) for s in pet_img.header.get_zooms()[:3])  # mm, numpy axis order (x,y,z)
        mask = nib.load(str(mask_path)).get_fdata(dtype=np.float32) > 0.5  # binary expert mask

        labels, n = label_lesions(mask)  # 26-connected components, ids 1..n
        for lab in range(1, n + 1):
            expert = labels == lab  # boolean mask of this one component
            n_expert = int(np.count_nonzero(expert))
            if n_expert < MIN_NATIVE_VOXELS:
                continue  # E13: skip small lesions, texture would encode scanner resolution
            std = standardise_mask(pet, expert)  # EANM 41%-of-SUVmax sub-volume of this lesion
            variants = {
                "expert": expert,
                "std41": std,
                "std41_erode": perturb_mask(std, "erode"),   # -1 voxel, 6-connectivity
                "std41_dilate": perturb_mask(std, "dilate"),  # +1 voxel, 6-connectivity
            }
            for variant, vm in variants.items():
                # {} when the variant is below radiomics.min_volume_ml (row still written, features NaN)
                feats = radiomics_features(pet, vm.astype(np.uint8), spacing, CFG)
                rows.append({"case_id": case_id, "lesion_id": int(lab), "variant": variant,
                             "n_voxels_expert": n_expert,
                             "n_voxels_native": int(np.count_nonzero(vm)),  # native voxels of this variant
                             **feats})
        log.info("Case %s: %d lesions, %d rows across %d variants", case_id, n, len(rows), len(VARIANTS))
    return rows


def _append_rows(rows: list[dict], out_csv: Path, columns: list[str]) -> list[str]:
    """Append one case's rows to the CSV (durable after every case) and return the column list.

    Args:
        rows: row dicts from ``process_case``.
        out_csv: target CSV (header written only when the file is new).
        columns: persistent column list (BASE_COLUMNS + feature keys seen so far).
    Returns:
        The possibly extended column list. Rows are reindexed to ``columns`` so a
        lesion whose radiomics returned {} still writes a full-width row; if a case
        introduces feature keys not yet in ``columns`` (pyradiomics omits failed
        features), the whole file is rewritten once with the widened header so the
        CSV never goes ragged (E17 lesson).
    """
    df = pd.DataFrame(rows)
    new_keys = [c for c in df.columns if c not in columns]
    if new_keys and out_csv.exists():
        # widen the header: concat aligns by column name, so old rows get NaN in the new columns
        columns = columns + sorted(new_keys)
        pd.concat([pd.read_csv(out_csv), df], ignore_index=True).to_csv(out_csv, index=False)
        return columns
    columns = columns + sorted(new_keys)
    df = df.reindex(columns=columns)  # uniform width -> no ragged CSV
    out_csv.parent.mkdir(parents=True, exist_ok=True)  # /kaggle/working exists on Kaggle; local override too
    df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
    return columns


def main() -> None:
    """Stream all FDG cases from the HF mirror and append stdmask radiomics rows, resumably.

    Skips case_ids already present in OUT_CSV, processes the rest with a
    ProcessPoolExecutor(N_WORKERS), appends after every case and logs progress
    every 10 cases. A failed case is logged and NOT marked done, so the next
    launch retries it.
    """
    zf = open_hf_autopet(HF_REPO, files=HF_FILES)  # parent handle only lists the central directory
    cases = group_cases(zf.namelist())
    # FDG + PSMA. WHY PSMA too: the domain-shift analysis compares autoPET vs DEEP-PSMA WITHIN each tracer, so the
    # PSMA-scanner resolution confound (E13) never mixes tracers; 2 mm resampling makes texture comparable. Tracer is
    # the case_id prefix ("FDG_"/"PSMA_"). FDG first so the FDG half finishes even if the run is cut short.
    fdg = {c: m for c, m in sorted(cases.items(), key=lambda kv: kv[0].lower().startswith("psma"))
           if c.split("_", 1)[0].lower() in ("fdg", "psma")}
    done: set[str] = set()
    if OUT_CSV.exists():
        done = set(pd.read_csv(OUT_CSV, usecols=["case_id"])["case_id"])  # resume: skip finished cases
    todo = [c for c in fdg if c not in done]  # FDG first, then PSMA; deterministic order
    log.info("%d FDG+PSMA cases in mirror, %d already in %s, %d to process", len(fdg), len(done), OUT_CSV, len(todo))
    columns = list(BASE_COLUMNS)
    n_ok = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker,
                             initargs=(HF_REPO, HF_FILES)) as pool:
        futures = {pool.submit(process_case, c, fdg[c]): c for c in todo}
        for fut in as_completed(futures):
            case = futures[fut]
            try:
                rows = fut.result()
            except Exception as e:  # noqa: BLE001 - one bad case must not kill the run; not marked done
                log.error("Case %s failed: %r", case, e)
                continue
            if rows:
                columns = _append_rows(rows, OUT_CSV, columns)  # durable after every case
            n_ok += 1
            if n_ok % 10 == 0:
                log.info("Progress: %d/%d cases processed (%d total rows in %s)",
                         n_ok, len(todo), len(pd.read_csv(OUT_CSV)) if OUT_CSV.exists() else 0, OUT_CSV)
    log.info("DONE: %d/%d cases processed, output %s", n_ok, len(todo), OUT_CSV)


if __name__ == "__main__":
    main()
