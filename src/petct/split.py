"""Deterministic patient-level train/val/test split of the QC-passed cases.

Patients, not cases, are the splitting unit: a patient with several studies
(date/index suffixes in the case id) must never appear in two splits, or the
model could memorise patient-specific anatomy. Stratification by tracer keeps
FDG and PSMA represented in every split. Seeds are explicit arguments with
default 42 (AGENTS.md rule 7).
"""
from __future__ import annotations

import pathlib  # OS-independent paths

import numpy as np  # seeded RNG for the patient shuffle
import pandas as pd  # QC table I/O

from petct.runlog import get_logger

log = get_logger(__name__)


def patient_id(case_id: str) -> str:
    """Extract the patient part of an autoPET case id.

    Assumptions (documented per AGENTS.md): autoPET III case ids may carry a
    study suffix after the patient part, e.g. 'FDG_patient7_20240115' (a date,
    8 digits YYYYMMDD) or 'PSMA_0003_01' (a study index). We therefore cut
    before the LAST underscore whenever the remainder is purely numeric --
    which covers both an 8-digit date and any digit-only study index -- and
    keep the whole id otherwise. Ids without an underscore are returned as-is.
    The patient part itself may contain underscores and is kept intact.

    Args:
        case_id: full case id, e.g. 'FDG_patient7_20240115'.
    Returns:
        Patient id, e.g. 'FDG_patient7'.
    """
    parts = case_id.split("_")  # autoPET III: <tracer>_<patient-hash>_<study-date>
    # E4 fix: patient = tracer + patient hash (first two fields). The Vibe version cut
    # only numeric suffixes, so real ids ('fdg_3f5e..._05-02-2002-NA-...') kept the date
    # (same patient in train and test) and 'psma_0003' collapsed to 'psma'.
    if len(parts) >= 3:
        return "_".join(parts[:2])
    return case_id  # 1-2 fields: no study suffix to strip


def make_split(qc_csv: str | pathlib.Path, seed: int = 42,
               fractions: dict[str, float] = {"train": 0.7, "val": 0.15, "test": 0.15}
               ) -> pd.DataFrame:
    """Split QC-passed cases into train/val/test, grouped by patient, stratified by tracer.

    Args:
        qc_csv: path to the QC CSV written by ``petct.qc.append_qc_row``; only
            rows with status == 'pass' are used.
        seed: RNG seed for the patient shuffle; the same seed always reproduces
            the identical split (AGENTS.md determinism rule).
        fractions: split name -> fraction; normalised to sum to 1. Applied per
            tracer: every split except the last (dict insertion order) gets
            floor(n * fraction) patients of that tracer and the last split
            takes the remainder, so no patient is ever dropped. The default
            matches configs/data.yaml (train .70 / val .15 / test .15).
    Returns:
        DataFrame with columns case_id, patient_id, tracer, split, sorted by
        case_id. Assumption: a patient belongs to exactly one tracer (the
        tracer is part of the case-id prefix, hence of the patient id).
    """
    df = pd.read_csv(qc_csv)
    cols = ["case_id", "patient_id", "tracer", "split"]
    if df.empty or "status" not in df.columns:
        log.warning("QC table %s has no usable rows -> empty split", qc_csv)
        return pd.DataFrame(columns=cols)
    df = df[df["status"] == "pass"].copy()  # failed cases never enter a split
    if df.empty:
        log.warning("QC table %s has no passing rows -> empty split", qc_csv)
        return pd.DataFrame(columns=cols)
    df["patient_id"] = df["case_id"].astype(str).map(patient_id)

    total = float(sum(fractions.values()))
    fracs = {k: float(v) / total for k, v in fractions.items()}  # normalise (input itself is never mutated)
    names = list(fractions.keys())  # dict order decides which split receives the remainder
    rng = np.random.default_rng(seed)  # explicit seed -> deterministic shuffle
    patient_split: dict[str, str] = {}
    for tracer in sorted(df["tracer"].unique()):  # sorted: result must not depend on CSV row order
        patients = sorted(df.loc[df["tracer"] == tracer, "patient_id"].unique())
        order = rng.permutation(len(patients))  # shuffled patient order within this tracer
        shuffled = [patients[i] for i in order]
        n = len(shuffled)
        idx = 0
        for name in names[:-1]:
            k = int(n * fracs[name])  # floor for all but the last split
            for p in shuffled[idx:idx + k]:
                patient_split[p] = name
            idx += k
        for p in shuffled[idx:]:  # remainder goes to the last split so counts sum to n
            patient_split[p] = names[-1]

    df["split"] = df["patient_id"].map(patient_split)
    out = df[cols].sort_values("case_id").reset_index(drop=True)  # stable, readable order
    log.info("Split of %s (seed=%d): %d cases, per split %s", qc_csv, seed, len(out),
             out["split"].value_counts().to_dict())
    return out
