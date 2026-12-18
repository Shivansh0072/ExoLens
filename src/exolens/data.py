"""Data download and preprocessing for Exolens.

Pipeline for one candidate signal:
    download light curve -> remove NaNs/outliers -> flatten (transits masked)
    -> phase-fold on the known period -> bin into a GLOBAL and a LOCAL view
    -> normalize.

Labels come from the NASA Exoplanet Archive (Kepler KOI and TESS TOI tables).
Light curves come from MAST through ``lightkurve``.

Command line example:
    python -m exolens.data --mission kepler --n 300
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message=".*tpfmodel.*")

ARCHIVE_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

GLOBAL_BINS = 2001  # whole orbit
LOCAL_BINS = 201  # zoom on the transit
LOCAL_WIDTH_DURATIONS = 4.0  # local view spans this many transit durations in total

DATA_DIR = Path("data")

# Offsets that convert archive epochs to the time system of the light curves.
BTJD_OFFSET = 2457000.0  # TESS: BTJD = BJD - 2457000 (Kepler epochs are already BKJD)


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def _tap_query(query: str, cache_path: Path, refresh: bool = False) -> pd.DataFrame:
    """Run a query on the NASA Exoplanet Archive TAP service, with a CSV cache."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        return pd.read_csv(cache_path)
    url = f"{ARCHIVE_TAP}?query={quote_plus(query)}&format=csv"
    df = pd.read_csv(url)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def load_kepler_labels(data_dir: Path = DATA_DIR, refresh: bool = False) -> pd.DataFrame:
    """Kepler KOI table with a unified schema.

    label 1 = CONFIRMED planet, label 0 = FALSE POSITIVE. CANDIDATE rows are dropped.
    """
    query = (
        "select kepid, kepoi_name, koi_disposition, koi_period, koi_time0bk, "
        "koi_duration, koi_depth from cumulative"
    )
    raw = _tap_query(query, Path(data_dir) / "raw" / "koi_cumulative.csv", refresh)
    df = pd.DataFrame(
        {
            "star_id": raw["kepid"],
            "name": raw["kepoi_name"],
            "disposition": raw["koi_disposition"],
            "period": raw["koi_period"],
            "t0": raw["koi_time0bk"],  # BKJD
            "duration": raw["koi_duration"] / 24.0,  # hours -> days
            "depth_ppm": raw["koi_depth"],
        }
    )
    df["label"] = df["disposition"].map({"CONFIRMED": 1, "FALSE POSITIVE": 0})
    return _finalize_labels(df)


def load_tess_labels(data_dir: Path = DATA_DIR, refresh: bool = False) -> pd.DataFrame:
    """TESS TOI table with a unified schema.

    label 1 = CP/KP (confirmed or known planet), label 0 = FP/FA (false positive/alarm).
    PC (planet candidate) and APC rows are dropped because they are unresolved.
    """
    query = (
        "select toi, tid, tfopwg_disp, pl_orbper, pl_tranmid, pl_trandurh, pl_trandep from toi"
    )
    raw = _tap_query(query, Path(data_dir) / "raw" / "toi.csv", refresh)
    df = pd.DataFrame(
        {
            "star_id": raw["tid"],
            "name": raw["toi"].astype(str),
            "disposition": raw["tfopwg_disp"],
            "period": raw["pl_orbper"],
            "t0": raw["pl_tranmid"] - BTJD_OFFSET,  # BJD -> BTJD
            "duration": raw["pl_trandurh"] / 24.0,  # hours -> days
            "depth_ppm": raw["pl_trandep"],
        }
    )
    df["label"] = df["disposition"].map({"CP": 1, "KP": 1, "FP": 0, "FA": 0})
    return _finalize_labels(df)


def _finalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["label", "period", "t0", "duration"]).copy()
    df = df[(df["period"] > 0) & (df["duration"] > 0)]
    df["label"] = df["label"].astype(int)
    df["star_id"] = df["star_id"].astype(int)
    return df.reset_index(drop=True)


def load_labels(mission: str, data_dir: Path = DATA_DIR, refresh: bool = False) -> pd.DataFrame:
    mission = mission.lower()
    if mission == "kepler":
        return load_kepler_labels(data_dir, refresh)
    if mission == "tess":
        return load_tess_labels(data_dir, refresh)
    raise ValueError(f"Unknown mission: {mission!r} (use 'kepler' or 'tess')")


# --------------------------------------------------------------------------- #
# Light curves (needs network + lightkurve)
# --------------------------------------------------------------------------- #
def download_lightcurve(star_id: int, mission: str, max_quarters: int | None = None):
    """Download and stitch long-cadence light curves of a star. Returns None on failure.

    ``max_quarters`` limits how many quarters/sectors are downloaded (faster, fewer transits).
    """
    import lightkurve as lk

    mission = mission.lower()
    if mission == "kepler":
        search = lk.search_lightcurve(
            f"KIC {star_id}", mission="Kepler", author="Kepler", cadence="long"
        )
    else:
        search = lk.search_lightcurve(
            f"TIC {star_id}", mission="TESS", author="SPOC", exptime=120
        )
    if len(search) == 0:
        return None
    if max_quarters:
        search = search[:max_quarters]
    collection = search.download_all(quality_bitmask="default")
    if collection is None or len(collection) == 0:
        return None
    return collection.stitch()


def clean_and_flatten(lc, period: float, t0: float, duration: float):
    """Remove NaNs/outliers and flatten the light curve while protecting the transits."""
    lc = lc.remove_nans()
    # Clip only upward spikes hard; keep downward points because transits are dips.
    lc = lc.remove_outliers(sigma_upper=4, sigma_lower=20)

    cadence = float(np.nanmedian(np.diff(lc.time.value)))
    window_days = max(0.75, 3.0 * duration)
    window_length = int(window_days / cadence)
    window_length += 1 - window_length % 2  # must be odd
    window_length = max(window_length, 51)

    mask = lc.create_transit_mask(period=period, transit_time=t0, duration=1.5 * duration)
    return lc.flatten(window_length=window_length, mask=mask).remove_nans()


# --------------------------------------------------------------------------- #
# Views (pure numpy, easy to test)
# --------------------------------------------------------------------------- #
def phase_fold(time: np.ndarray, period: float, t0: float) -> np.ndarray:
    """Phase in days, in [-period/2, period/2), with the transit at 0."""
    return ((time - t0 + 0.5 * period) % period) - 0.5 * period


def bin_median(x: np.ndarray, y: np.ndarray, nbins: int, lo: float, hi: float):
    """Median of y in ``nbins`` equal bins over [lo, hi]. Empty bins are interpolated.

    Returns None if no point falls inside the range.
    """
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(x, edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    if not ok.any():
        return None
    idx, yy = idx[ok], y[ok]
    order = np.argsort(idx, kind="stable")
    idx, yy = idx[order], yy[order]
    bounds = np.searchsorted(idx, np.arange(nbins + 1))

    out = np.full(nbins, np.nan)
    for i in range(nbins):
        s, e = bounds[i], bounds[i + 1]
        if e > s:
            out[i] = np.median(yy[s:e])

    missing = np.isnan(out)
    if missing.any():
        out[missing] = np.interp(np.flatnonzero(missing), np.flatnonzero(~missing), out[~missing])
    return out


def normalize_view(view: np.ndarray) -> np.ndarray:
    """Median to 0 and deepest point to -1 (AstroNet-style), so depth is comparable."""
    view = view - np.median(view)
    scale = abs(view.min())
    return view / scale if scale > 0 else view


def make_views(time, flux, period, t0, duration):
    """Build (global_view, local_view) from a flattened light curve.

    Returns None if the data do not cover the transit.
    """
    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)
    phase = phase_fold(time, period, t0)

    global_view = bin_median(phase, flux, GLOBAL_BINS, -period / 2, period / 2)

    half = min(LOCAL_WIDTH_DURATIONS * duration / 2, period / 2)
    local_view = bin_median(phase, flux, LOCAL_BINS, -half, half)

    if global_view is None or local_view is None:
        return None
    return normalize_view(global_view).astype(np.float32), normalize_view(local_view).astype(
        np.float32
    )


# --------------------------------------------------------------------------- #
# Dataset building with per-signal caching
# --------------------------------------------------------------------------- #
def process_signal(row, mission: str, cache_dir: Path, max_quarters: int | None = None):
    """Process one label row into views, with an on-disk cache. Returns a dict or None."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = str(row["name"]).replace("/", "_").replace(" ", "_")
    path = cache_dir / f"{mission}_{int(row['star_id'])}_{safe_name}.npz"

    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}

    lc = download_lightcurve(int(row["star_id"]), mission, max_quarters)
    if lc is None:
        return None
    flat = clean_and_flatten(lc, row["period"], row["t0"], row["duration"])
    views = make_views(flat.time.value, flat.flux.value, row["period"], row["t0"], row["duration"])
    if views is None:
        return None

    out = {
        "global_view": views[0],
        "local_view": views[1],
        "label": np.int8(row["label"]),
        "star_id": np.int64(row["star_id"]),
    }
    np.savez_compressed(path, **out)
    return out


def build_dataset(
    mission: str,
    n: int | None = 300,
    data_dir: Path = DATA_DIR,
    random_state: int = 42,
    max_quarters: int | None = None,
) -> dict:
    """Process up to ``n`` signals (stratified-ish random sample) and save one .npz.

    Re-running is cheap: finished signals are loaded from cache, failures are skipped.
    """
    data_dir = Path(data_dir)
    labels = load_labels(mission, data_dir)
    if n is not None and n < len(labels):
        # Random sample keeps the natural class balance of the archive.
        labels = labels.sample(n=n, random_state=random_state).reset_index(drop=True)

    cache_dir = data_dir / "processed" / mission
    results, failed = [], 0
    start = time.time()
    for i, (_, row) in enumerate(labels.iterrows(), start=1):
        t_signal = time.time()
        try:
            res = process_signal(row, mission, cache_dir, max_quarters)
        except Exception as exc:  # network hiccups, odd light curves, ...
            print(f"[{i}/{len(labels)}] {row['name']}: failed ({type(exc).__name__}: {exc})", flush=True)
            res = None
        else:
            status = "ok" if res is not None else "no data"
            print(
                f"[{i}/{len(labels)}] {row['name']}: {status} "
                f"({time.time() - t_signal:.0f}s, total {(time.time() - start) / 60:.1f} min)",
                flush=True,
            )
        if res is None:
            failed += 1
        else:
            results.append(res)

    if not results:
        raise RuntimeError("No light curves could be processed. Check your connection.")

    dataset = {
        "global_view": np.stack([r["global_view"] for r in results]),
        "local_view": np.stack([r["local_view"] for r in results]),
        "label": np.array([r["label"] for r in results], dtype=np.int8),
        "star_id": np.array([r["star_id"] for r in results], dtype=np.int64),
    }
    out_path = data_dir / "processed" / f"{mission}_dataset.npz"
    np.savez_compressed(out_path, **dataset)
    print(f"Saved {len(results)} signals to {out_path}")
    return dataset


def load_dataset(mission: str, data_dir: Path = DATA_DIR) -> dict:
    with np.load(Path(data_dir) / "processed" / f"{mission}_dataset.npz") as z:
        return {k: z[k] for k in z.files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Exolens dataset.")
    parser.add_argument("--mission", choices=["kepler", "tess"], required=True)
    parser.add_argument("--n", type=int, default=300, help="number of signals (0 = all)")
    parser.add_argument("--quarters", type=int, default=6, help="max quarters/sectors per star")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    build_dataset(
        args.mission, n=args.n or None, data_dir=args.data_dir, max_quarters=args.quarters or None
    )


if __name__ == "__main__":
    main()
