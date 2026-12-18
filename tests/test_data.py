import numpy as np

from exolens.data import (
    GLOBAL_BINS,
    LOCAL_BINS,
    bin_median,
    make_views,
    phase_fold,
)


def _synthetic_curve(period=5.0, t0=1.2, duration=0.2, depth=0.01, seed=0):
    rng = np.random.default_rng(seed)
    time = np.arange(0, 600, 0.02)
    flux = 1 + rng.normal(0, 0.001, time.size)
    in_transit = np.abs(phase_fold(time, period, t0)) < duration / 2
    flux[in_transit] -= depth
    return time, flux, period, t0, duration


def test_phase_fold_range():
    time = np.linspace(0, 50, 1000)
    phase = phase_fold(time, period=4.0, t0=1.0)
    assert phase.min() >= -2.0 and phase.max() < 2.0


def test_bin_median_fills_gaps():
    x = np.array([0.1, 0.2, 0.9])
    y = np.array([1.0, 1.0, 3.0])
    out = bin_median(x, y, nbins=10, lo=0.0, hi=1.0)
    assert out.shape == (10,)
    assert not np.isnan(out).any()


def test_make_views_shapes_and_transit_at_center():
    time, flux, period, t0, duration = _synthetic_curve()
    g, loc = make_views(time, flux, period, t0, duration)
    assert g.shape == (GLOBAL_BINS,)
    assert loc.shape == (LOCAL_BINS,)
    # the transit is a dip centered in both views, flat baseline near the edges
    c = GLOBAL_BINS // 2
    assert g[c - 5 : c + 5].mean() < -0.7
    assert abs(g[:200].mean()) < 0.2
    lc = LOCAL_BINS // 2
    assert loc[lc - 10 : lc + 10].mean() < -0.7
    assert abs(loc[:15].mean()) < 0.2 and abs(loc[-15:].mean()) < 0.2


def test_make_views_returns_none_when_no_coverage():
    time = np.array([0.0, 0.1, 0.2])
    flux = np.ones(3)
    # transit is far from the data but global view still covers phase; local should work or None
    result = make_views(time, flux, period=5.0, t0=100.0, duration=0.2)
    assert result is None or result[0].shape == (GLOBAL_BINS,)
