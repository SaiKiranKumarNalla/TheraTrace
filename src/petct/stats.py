"""Bootstrap confidence intervals and agreement statistics as pure functions (no I/O, no state).

Used by the CPU robustness scripts (scripts/evaluation/robustness_ci.py, flip_analysis.py,
registration_sensitivity.py, score_bone_filter.py) so every reported number carries a
patient-level 95% CI. Units follow AGENTS.md rule 8: volumes in mL, SUV in SUVbw g/mL,
spacing in mm; Dice, kappa, ICC and Spearman are unitless.

kappa is implemented in pure numpy with the same unweighted formula as
sklearn.metrics.cohen_kappa_score (used in scripts/evaluation/therap_sensitivity.py) so that src/
needs no scikit-learn dependency (AGENTS.md rule 9: it is not in requirements.txt);
spearman delegates to scipy (in requirements.txt).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _sps  # scipy.stats.spearmanr, in requirements.txt

from petct.runlog import get_logger

logger = get_logger(__name__)  # AGENTS.md rule 3: module logger, never print in src/


def bootstrap_ci(fn, *arrays, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Percentile bootstrap CI over patients (rows) for an arbitrary statistic.

    Resamples patients (rows of the input arrays) with replacement, applies ``fn`` to each
    resample and takes the percentile interval. Resamples where ``fn`` returns NaN (e.g.
    kappa on a resample with a single class) are skipped; the count of valid resamples
    (n_valid) is logged because a low n_valid means a wide, unstable CI.

    Args:
        fn: statistic callable taking one array per positional arg, returning a scalar.
        *arrays: equal-length arrays (1-D or 2-D with rows = patients); 2-D arrays are
            resampled row-wise (e.g. an (n, k) rater matrix for ICC).
        n: number of bootstrap resamples (default 2000).
        seed: RNG seed for np.random.default_rng; explicit so runs are reproducible
            (AGENTS.md rule 7).
        alpha: two-sided error rate; 0.05 gives a 95% CI.
    Returns:
        (point, lo, hi): point estimate on all rows, lower/upper percentile CI.
        (point, nan, nan) if every resample was NaN.
    Raises:
        ValueError: if the arrays do not all have the same number of rows.
    """
    arrays = [np.asarray(a, dtype=float) for a in arrays]  # uniform float arrays for indexing
    m = arrays[0].shape[0]  # number of patients = number of rows
    if any(a.shape[0] != m for a in arrays):
        raise ValueError(f"bootstrap_ci: ragged inputs, row counts {[a.shape[0] for a in arrays]}")
    point = float(fn(*arrays))  # estimate on the full cohort
    rng = np.random.default_rng(seed)  # seeded generator -> deterministic resamples
    vals: list[float] = []
    for _ in range(n):
        idx = rng.integers(0, m, size=m)  # draw m patient indices with replacement
        v = float(fn(*[a[idx] for a in arrays]))  # statistic on this resample
        if np.isfinite(v):  # skip NaN resamples (e.g. single-class kappa) but keep count
            vals.append(v)
    if not vals:  # degenerate cohort (e.g. all resamples single-class): report NaN CI
        logger.warning("bootstrap_ci: 0/%d valid resamples, point=%s", n, point)
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])  # percentile method
    logger.info("bootstrap_ci: point=%.4f ci95=[%.4f, %.4f] n_valid=%d/%d", point, lo, hi, len(vals), n)
    return point, float(lo), float(hi)


def kappa(a, b) -> float:
    """Cohen's kappa (unweighted) between two 1-D label arrays, e.g. eligibility decisions.

    Args:
        a, b: equal-length 1-D arrays of labels (any hashable values; 1 = eligible here).
    Returns:
        Kappa in [-1, 1]; NaN when expected agreement pe == 1 (a single class present,
        kappa undefined) so bootstrap_ci skips such resamples.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    po = float((a == b).mean())  # observed agreement
    labels = np.union1d(a, b)  # every label seen on either side, as sklearn does
    pe = float(sum((a == lab).mean() * (b == lab).mean() for lab in labels))  # chance agreement from marginals
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")  # undefined when pe == 1


def spearman(a, b) -> float:
    """Spearman rank correlation between two equal-length 1-D arrays (e.g. TTB volumes in mL).

    Returns:
        Correlation in [-1, 1]; NaN for constant input (ranks undefined).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.ptp(a) == 0 or np.ptp(b) == 0:  # constant tracer -> ranks undefined, avoid scipy warning
        return float("nan")
    return float(_sps.spearmanr(a, b).statistic)


def icc_3_1(a) -> float:
    """ICC(3,1) — two-way mixed model, single measure, absolute agreement (Shrout & Fleiss 1979).

    Args:
        a: (n, k) array, rows = patients (n), columns = raters/measurements (k, e.g. k=2
            for expert vs model discordant volume in mL, typically log1p-transformed).
    Returns:
        ICC in [-1, 1] from the two-way ANOVA mean squares; NaN if the denominator is 0.
    """
    a = np.asarray(a, dtype=float)
    n, k = a.shape  # n patients, k raters
    grand = a.mean()  # grand mean over all n*k cells
    row = a.mean(axis=1, keepdims=True)  # per-patient mean (removes patient effect)
    col = a.mean(axis=0, keepdims=True)  # per-rater mean (removes rater bias)
    ms_r = k * float(((row[:, 0] - grand) ** 2).sum()) / (n - 1)  # between-patient mean square, df n-1
    resid = a - row - col + grand  # residual of the additive two-way model (no interaction term in ICC(3,1))
    ms_e = float((resid ** 2).sum()) / ((n - 1) * (k - 1))  # error mean square, df (n-1)(k-1)
    denom = ms_r + (k - 1) * ms_e  # ICC(3,1) denominator; 0 only for degenerate data
    return float((ms_r - ms_e) / denom) if denom > 0 else float("nan")


def median_bias(model, expert) -> float:
    """Median of (model - expert) across patients, in the inputs' units (mL for volumes).

    Args:
        model, expert: equal-length 1-D arrays (e.g. discordant FDG+/PSMA- volume in mL).
    Returns:
        Median signed difference; positive = model overestimates vs expert.
    """
    return float(np.median(np.asarray(model, dtype=float) - np.asarray(expert, dtype=float)))
