"""Claims for petct.stats: bootstrap CI brackets the point estimate, identical raters give kappa 1,
and ICC(3,1) reproduces the Shrout & Fleiss (1979) worked example to 2 dp."""
import numpy as np

from petct.stats import bootstrap_ci, icc_3_1, kappa, median_bias, spearman

# 6 targets x 4 raters matrix from the Shrout & Fleiss (1979) worked example;
# hand-computed two-way ANOVA gives MS_R = 11.2417, MS_E = 1.0194 -> ICC(3,1) = 0.7148 -> 0.71
SHROUT_FLEISS_1979 = np.array([
    [9, 2, 5, 8],
    [6, 1, 3, 2],
    [8, 4, 6, 8],
    [7, 1, 2, 6],
    [10, 5, 6, 9],
    [6, 2, 4, 7],
], dtype=float)


def test_ci_contains_point():
    """For a mean of 100 i.i.d. values, the 95% percentile bootstrap CI (n=500, seed=0) brackets the point estimate."""
    rng = np.random.default_rng(42)  # fixed synthetic sample (AGENTS.md rule 6/7)
    x = rng.normal(loc=5.0, scale=2.0, size=100)  # synthetic volumes in mL
    point, lo, hi = bootstrap_ci(np.mean, x, n=500, seed=0)
    assert lo <= point <= hi
    assert lo < hi  # CI has positive width for a non-degenerate sample


def test_bootstrap_skips_nan_resamples():
    """kappa on imbalanced labels is NaN for single-class resamples; bootstrap_ci still returns a finite CI from the valid ones."""
    a = np.array([1] * 95 + [0] * 5)  # 95% one class -> some resamples have a single class on both sides
    b = np.array([1] * 90 + [0] * 10)
    point, lo, hi = bootstrap_ci(kappa, a, b, n=500, seed=0)
    assert np.isfinite(point) and np.isfinite(lo) and np.isfinite(hi)  # NaN resamples skipped, CI still finite


def test_kappa_identical_raters_is_one():
    """Identical rating vectors give kappa exactly 1 (po = 1, pe < 1)."""
    a = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    assert kappa(a, a) == 1.0


def test_kappa_single_class_is_nan():
    """Both raters constant on the same label give pe = 1, so kappa is NaN (skipped by bootstrap_ci)."""
    assert np.isnan(kappa(np.ones(10), np.ones(10)))


def test_icc_shrout_fleiss_example():
    """ICC(3,1) of the Shrout & Fleiss (1979) 6-target x 4-rater matrix equals 0.71 to 2 dp."""
    assert round(icc_3_1(SHROUT_FLEISS_1979), 2) == 0.71


def test_icc_perfect_agreement_is_one():
    """When every rater gives the same score per patient, MS_E = 0 and ICC(3,1) = 1."""
    a = np.column_stack([np.arange(10.0), np.arange(10.0)])
    assert icc_3_1(a) == 1.0


def test_spearman_and_median_bias():
    """Spearman of a monotone pair is 1 (constant input -> NaN); median_bias keeps input units (mL)."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearman(x, x * 3) == 1.0
    assert np.isnan(spearman(np.ones(4), x))  # constant ranks undefined
    assert median_bias(np.array([2.0, 4.0]), np.array([1.0, 1.0])) == 2.0  # median of (1, 3) in mL
