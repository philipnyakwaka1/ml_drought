"""
src/preprocessing/whittaker_baseline.py

Step 1 of the native 1 km BOKU MODIS NDVI Whittaker pipeline
(Klisch & Atzberger, 2016, Remote Sensing 8(4), 267).

Responsibilities:
  1. Reads raw 1 km MOD13A2 / MYD13A2 (061) GeoTIFF exports from GEE
     (`ndvi_modis_kenya_YYYYMMDD_{MOD,MYD}.tif`, bands: NDVI, DayOfYear,
     VI_Usefulness, DetailedQA; NoData = -9999).
  2. Runs offline weighted Whittaker smoothing (d=2, daily spacing) over
     2002-01-01 .. 2019-12-31 ONLY (strictly excluding 2020-2025 val/test).
     2002 acts as the warm-up year (Aqua MYD13A2 begins July 4, 2002).
  3. Samples every 7th day ("Mondays") and freezes weekly climatology &
     baseline statistics strictly over 2003-2019 (your ML training period):
       - ndvi_mean / ndvi_std     (fallback when < 10 valid obs in NRT window)
       - ndvi_min  / ndvi_max     (frozen VCI baseline for Eq. 1)
       - delta_pos_max / neg_min  (weekly ΔNDVI right-edge constraint bounds)
       - delta_mean / delta_std   (diagnostic change-rate stats)
  4. Saves reusable outputs to `<output_root>/baseline_stats/`:
       - offline_mondays_2002_2019.nc
       - weekly_stats_2003_2019.nc

Also exports the shared Whittaker solver, DayOfYear resolver, Table 1 weight
mapper, Kenya mask rasterizer, and date utilities imported by `whittaker_nrt.py`.

Note: Klisch & Atzberger (2016) cite Atzberger et al. (2014) for lambda and
describe the ΔNDVI bounds conceptually without printing exact numeric values;
both are exposed here as configurable parameters (plus `--calibrate-lambda`).
"""

import argparse
from datetime import date, timedelta
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import xarray as xr


# ==============================================================================
# Shared Pipeline Constants (ML Baseline: 2003-2019; 2002 = Aqua warm-up year)
# ==============================================================================
NODATA_VAL = -9999
NDVI_SCALE = 0.0001
NDVI_PHYS_MIN = -0.2
NDVI_PHYS_MAX = 1.0

SMOOTH_START_DATE = date(2002, 1, 1)
BASELINE_START_YEAR = 2003
BASELINE_END_YEAR = 2019

MIN_OBS_WINDOW = 10            # Klisch & Atzberger (2016): min 10 valid MOD+MYD obs
WINDOW_DAYS = 175              # Trailing 25-week (175-day) observation window
DEFAULT_LAMBDA = 10000.0       # Daily spacing, d=2 (tune via --calibrate-lambda)
DEFAULT_RELEASE_LAG_DAYS = 19  # Nominal 16-day composite + ~3-day LP DAAC lag
DEFAULT_DELTA_QUANTILES = (0.01, 0.99)
DEFAULT_MIN_DELTA_MAG = 0.015  # Safety floor so flat dry pixels don't lock slope=0
DEFAULT_MIN_VCI_RANGE = 0.05   # Guard against near-zero (max - min) VCI blow-ups

FILE_PATTERN = re.compile(r"(\d{8})_(MOD|MYD)\.tif$", re.IGNORECASE)

# Klisch & Atzberger (2016) Table 1 / Figure 4 VI Usefulness weights (DetailedQA bits 2-5)
# 0..3 -> 1.0 ("highest/good quality"), 4 -> 0.8, 5 -> 0.6, 6 -> 0.4, 7 -> 0.2, >=8 -> 0.0
VI_USEFULNESS_WEIGHT_LUT = np.array(
    [1.0, 1.0, 1.0, 1.0, 0.8, 0.6, 0.4, 0.2] + [0.0] * 8,
    dtype=np.float32,
)


def parse_modis_files(
    raw_dir: Union[str, Path],
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> List[Dict[str, object]]:
    """Scan `raw_dir` for `*_YYYYMMDD_{MOD,MYD}.tif`, sorted chronologically."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw MODIS directory does not exist: {raw_path}")

    entries: List[Dict[str, object]] = []
    for p in sorted(raw_path.glob("*.tif")):
        m = FILE_PATTERN.search(p.name)
        if not m:
            continue
        ds = m.group(1)
        sensor = m.group(2).upper()
        nom_date = date(int(ds[0:4]), int(ds[4:6]), int(ds[6:8]))
        if start_date is not None and nom_date < start_date:
            continue
        if end_date is not None and nom_date > end_date:
            continue
        entries.append({
            "path": p,
            "nominal_date": nom_date,
            "nominal_ord": nom_date.toordinal(),
            "sensor": sensor,
            "file_id": f"{ds}_{sensor}",
        })

    entries.sort(key=lambda e: (e["nominal_ord"], e["sensor"]))
    return entries


def map_vi_usefulness_weights(vi_usefulness: np.ndarray) -> np.ndarray:
    """Map integer VI Usefulness (0..15; anything else -> 0.0) to Table 1 weights."""
    out = np.zeros(vi_usefulness.shape, dtype=np.float32)
    valid = (vi_usefulness >= 0) & (vi_usefulness <= 15)
    if np.any(valid):
        out[valid] = VI_USEFULNESS_WEIGHT_LUT[vi_usefulness[valid].astype(np.int32)]
    return out


def resolve_pixel_acq_ordinals(
    nominal_date: date,
    doy_arr: np.ndarray,
    nodata: int = NODATA_VAL,
) -> np.ndarray:
    """
    Vectorized conversion of per-pixel MODIS `DayOfYear` (1..366) to exact
    Gregorian ordinal (`date.toordinal()`), handling year-end rollovers and
    leap years. Invalid pixels receive `-1`.
    """
    doy = doy_arr.astype(np.int32, copy=False)
    out = np.full(doy.shape, -1, dtype=np.int32)
    valid = (doy != nodata) & (doy >= 1) & (doy <= 366)
    if not np.any(valid):
        return out

    nom_doy = nominal_date.timetuple().tm_yday
    d_v = doy[valid]
    yrs = np.full(d_v.shape, nominal_date.year, dtype=np.int32)
    if nom_doy > 340:
        yrs[d_v < 30] += 1
    elif nom_doy < 30:
        yrs[d_v > 340] -= 1

    max_doy = np.where(
        ((yrs % 4 == 0) & (yrs % 100 != 0)) | (yrs % 400 == 0),
        366,
        365,
    )
    ok = d_v <= max_doy
    if not np.any(ok):
        return out

    ords = np.full(d_v.shape, -1, dtype=np.int32)
    for y in np.unique(yrs[ok]):
        jan1_ord = date(int(y), 1, 1).toordinal()
        sel = ok & (yrs == y)
        ords[sel] = jan1_ord + (d_v[sel] - 1)

    out[valid] = ords
    return out


def week_bin_of_date(d: date) -> int:
    """Map calendar date to 52 balanced week-of-year bins (1..52)."""
    return min(52, (d.timetuple().tm_yday - 1) // 7 + 1)


def get_mondays_between(start_date: date, end_date: date) -> List[date]:
    """Return every calendar Monday `d` satisfying `start_date <= d <= end_date`."""
    days_ahead = (0 - start_date.weekday()) % 7
    cur = start_date + timedelta(days=days_ahead)
    mondays: List[date] = []
    while cur <= end_date:
        mondays.append(cur)
        cur += timedelta(days=7)
    return mondays


def get_reference_grid(file_path: Path) -> Dict[str, object]:
    """Read native 1 km GeoTIFF grid geometry (keeping raw row order + ascending lats)."""
    with rasterio.open(file_path) as src:
        height, width = src.height, src.width
        transform = src.transform
        crs = src.crs
        rows = np.arange(height, dtype=np.float64) + 0.5
        cols = np.arange(width, dtype=np.float64) + 0.5
        lats_raw = transform.f + rows * transform.e
        lons_raw = transform.c + cols * transform.a
    lat_flipped = bool(lats_raw[0] > lats_raw[-1])
    lats_asc = lats_raw[::-1].copy() if lat_flipped else lats_raw.copy()
    return {
        "height": height,
        "width": width,
        "transform": transform,
        "crs": crs,
        "lats_raw": lats_raw,
        "lons": lons_raw,
        "lats_asc": lats_asc,
        "lat_flipped": lat_flipped,
    }


def build_kenya_land_mask(
    grid_info: Dict[str, object],
    counties_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Rasterize Kenya polygons onto native 1 km grid (`all_touched=True`)."""
    h = int(grid_info["height"])
    w = int(grid_info["width"])
    if counties_path is None or not Path(counties_path).exists():
        print("[Info] No county boundary file supplied/found; processing full bbox grid.")
        return np.ones((h, w), dtype=bool)

    gdf = gpd.read_file(counties_path)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    geom = (
        gdf.geometry.union_all()
        if hasattr(gdf.geometry, "union_all")
        else gdf.geometry.unary_union
    )
    mask = rasterize(
        [(geom, 1)],
        out_shape=(h, w),
        transform=grid_info["transform"],
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    ).astype(bool)
    print(f"Kenya land mask active: {int(mask.sum()):,} / {h * w:,} native 1 km pixels.")
    return mask


def build_d2_dtd_diags(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact (main, 1st super, 2nd super) diagonals of D^T D for d=2 differences."""
    if n < 3:
        raise ValueError(f"Whittaker d=2 requires n >= 3, got {n}")
    d0 = np.full(n, 6.0, dtype=np.float64)
    d0[0] = 1.0
    d0[1] = 5.0
    d0[-2] = 5.0
    d0[-1] = 1.0

    d1 = np.full(n - 1, -4.0, dtype=np.float64)
    d1[0] = -2.0
    d1[-1] = -2.0

    d2 = np.ones(n - 2, dtype=np.float64)
    return d0, d1, d2


def solve_whittaker_d2_batch(
    w_batch: np.ndarray,
    wy_batch: np.ndarray,
    lam: float,
    d0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
) -> np.ndarray:
    """
    Exact vectorized pentadiagonal LDL^T solver for (W + lam * D^T D) z = wy
    across a batch of B pixel time series simultaneously.
    Requires >= 2 distinct days with strictly positive weight per column.
    """
    t_len, n_px = w_batch.shape
    ld0 = lam * d0
    ld1 = lam * d1
    ld2 = lam * d2

    d_fac = np.empty((t_len, n_px), dtype=np.float64)
    l1 = np.empty((t_len - 1, n_px), dtype=np.float64)
    l2 = np.empty((t_len - 2, n_px), dtype=np.float64)

    d_fac[0] = w_batch[0] + ld0[0]
    l1[0] = ld1[0] / d_fac[0]
    d_fac[1] = (w_batch[1] + ld0[1]) - (l1[0] * l1[0]) * d_fac[0]

    for i in range(2, t_len):
        ld2_val = ld2[i - 2]
        l2_val = ld2_val / d_fac[i - 2]
        l2[i - 2] = l2_val
        l1_val = (ld1[i - 1] - ld2_val * l1[i - 2]) / d_fac[i - 1]
        l1[i - 1] = l1_val
        d_fac[i] = (
            (w_batch[i] + ld0[i])
            - (l1_val * l1_val) * d_fac[i - 1]
            - (l2_val * ld2_val)
        )

    v = np.empty((t_len, n_px), dtype=np.float64)
    v[0] = wy_batch[0]
    v[1] = wy_batch[1] - l1[0] * v[0]
    for i in range(2, t_len):
        v[i] = wy_batch[i] - l1[i - 1] * v[i - 1] - l2[i - 2] * v[i - 2]

    z = v / d_fac
    z[t_len - 2] -= l1[t_len - 2] * z[t_len - 1]
    for i in range(t_len - 3, -1, -1):
        z[i] -= l1[i] * z[i + 1] + l2[i] * z[i + 2]

    return z


def scatter_land_to_grid(
    values_land: np.ndarray,
    land_mask: np.ndarray,
    lat_flipped: bool,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Place `(..., N_land)` array onto `(..., H, W)` with ascending latitude."""
    h, w = land_mask.shape
    lead_shape = values_land.shape[:-1]
    fill_val = np.nan if np.issubdtype(dtype, np.floating) else 255
    grid = np.full(lead_shape + (h, w), fill_val, dtype=dtype)
    grid[..., land_mask] = values_land.astype(dtype, copy=False)
    if lat_flipped:
        grid = grid[..., ::-1, :].copy()
    return grid


def load_raw_modis_land_cube(
    file_entries: Sequence[Dict[str, object]],
    land_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Read each raw 4-band GeoTIFF ONCE into compact RAM arrays over Kenya land pixels:
      - ndvi_int : (N_files, N_land) int16 (scaled * 10000; NODATA_VAL = -9999)
      - acq_ord  : (N_files, N_land) int32 (exact Gregorian ordinal; -1 invalid)
      - vi_u     : (N_files, N_land) uint8 (0..15; 255 invalid)
    """
    n_files = len(file_entries)
    n_land = int(land_mask.sum())
    ndvi_int = np.full((n_files, n_land), NODATA_VAL, dtype=np.int16)
    acq_ord = np.full((n_files, n_land), -1, dtype=np.int32)
    vi_u = np.full((n_files, n_land), 255, dtype=np.uint8)

    for idx, entry in enumerate(file_entries):
        with rasterio.open(entry["path"]) as src:
            b_ndvi = src.read(1)[land_mask]
            b_doy = src.read(2)[land_mask]
            b_viu = src.read(3)[land_mask]

        ords = resolve_pixel_acq_ordinals(entry["nominal_date"], b_doy, nodata=NODATA_VAL)
        valid = (b_ndvi != NODATA_VAL) & (ords > 0) & (b_viu >= 0) & (b_viu <= 15)

        if np.any(valid):
            ndvi_int[idx, valid] = np.clip(b_ndvi[valid], -32768, 32767).astype(np.int16)
            acq_ord[idx, valid] = ords[valid]
            vi_u[idx, valid] = b_viu[valid].astype(np.uint8)

        if (idx + 1) % 100 == 0 or (idx + 1) == n_files:
            print(f"  Loaded {idx + 1:4d}/{n_files} raw GeoTIFFs into compact land cube.")

    return {"ndvi_int": ndvi_int, "acq_ord": acq_ord, "vi_u": vi_u}


def calibrate_lambda_cv(
    cube: Dict[str, np.ndarray],
    start_ord: int,
    t_len: int,
    d0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    candidates: Sequence[float] = (500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
    sample_pixels: int = 1500,
    seed: int = 42,
) -> float:
    """
    Hold out 15% of high-quality (`VI_Usefulness <= 3`) observations across a
    random sample of Kenya land pixels inside 2002-2019 and select `lambda`
    minimizing held-out RMSE.
    """
    rng = np.random.default_rng(seed)
    n_land = cube["ndvi_int"].shape[1]
    px_idx = rng.choice(n_land, size=min(sample_pixels, n_land), replace=False)

    end_ord = start_ord + t_len - 1
    ndvi_s = cube["ndvi_int"][:, px_idx]
    ord_s = cube["acq_ord"][:, px_idx]
    viu_s = cube["vi_u"][:, px_idx]

    n_px = len(px_idx)
    w_all = np.zeros((t_len, n_px), dtype=np.float64)
    wy_all = np.zeros((t_len, n_px), dtype=np.float64)
    y_hold_sum = np.zeros((t_len, n_px), dtype=np.float64)
    hold_cnt = np.zeros((t_len, n_px), dtype=np.int32)

    for f in range(ndvi_s.shape[0]):
        ords = ord_s[f]
        in_win = (ords >= start_ord) & (ords <= end_ord)
        if not np.any(in_win):
            continue
        cols = np.where(in_win)[0]
        rows = ords[cols] - start_ord
        ws = map_vi_usefulness_weights(viu_s[f, cols]).astype(np.float64)
        ys = ndvi_s[f, cols].astype(np.float64) * NDVI_SCALE
        pos = ws > 0.0
        if not np.any(pos):
            continue
        cols, rows, ws, ys = cols[pos], rows[pos], ws[pos], ys[pos]
        viu_ok = viu_s[f, cols] <= 3
        is_hold = viu_ok & (rng.random(len(cols)) < 0.15)

        if np.any(~is_hold):
            np.add.at(w_all, (rows[~is_hold], cols[~is_hold]), ws[~is_hold])
            np.add.at(wy_all, (rows[~is_hold], cols[~is_hold]), ws[~is_hold] * ys[~is_hold])
        if np.any(is_hold):
            np.add.at(y_hold_sum, (rows[is_hold], cols[is_hold]), ys[is_hold])
            np.add.at(hold_cnt, (rows[is_hold], cols[is_hold]), 1)

    valid_px = (np.sum(w_all > 0, axis=0) >= 20) & (np.sum(hold_cnt, axis=0) >= 1)
    if not np.any(valid_px):
        print("[Warn] Insufficient observations for CV calibration; keeping default lambda.")
        return DEFAULT_LAMBDA

    w_fit = w_all[:, valid_px]
    wy_fit = wy_all[:, valid_px]
    h_mask = hold_cnt[:, valid_px] > 0
    y_true = y_hold_sum[:, valid_px][h_mask] / hold_cnt[:, valid_px][h_mask]

    best_lam, best_rmse = float(candidates[0]), float("inf")
    print("Calibrating Whittaker lambda (d=2, daily spacing) on held-out VI_U <= 3 obs (2002-2019):")
    for lam in candidates:
        z = solve_whittaker_d2_batch(w_fit, wy_fit, float(lam), d0, d1, d2)
        rmse = float(np.sqrt(np.mean((z[h_mask] - y_true) ** 2)))
        print(f"  lambda={lam:8.1f} -> held-out RMSE = {rmse:.5f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_lam = float(lam)

    print(f"--> Selected lambda = {best_lam:.1f} (held-out RMSE = {best_rmse:.5f})")
    return best_lam


def run_baseline(
    raw_dir: Union[str, Path],
    output_root: Union[str, Path],
    counties_path: Optional[Union[str, Path]] = None,
    smooth_start: date = SMOOTH_START_DATE,
    baseline_start_year: int = BASELINE_START_YEAR,
    baseline_end_year: int = BASELINE_END_YEAR,
    lam: float = DEFAULT_LAMBDA,
    calibrate_lambda: bool = False,
    batch_size: int = 1024,
    delta_quantiles: Tuple[float, float] = DEFAULT_DELTA_QUANTILES,
    min_delta_mag: float = DEFAULT_MIN_DELTA_MAG,
    overwrite: bool = False,
) -> Path:
    out_dir = Path(output_root) / "baseline_stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / f"weekly_stats_{baseline_start_year}_{baseline_end_year}.nc"
    mondays_path = out_dir / f"offline_mondays_{smooth_start.year}_{baseline_end_year}.nc"

    if stats_path.exists() and mondays_path.exists() and not overwrite:
        print(f"[Skipping] Baseline outputs already exist at {out_dir}")
        return stats_path

    # Strictly truncate raw archive at Dec 31 of baseline_end_year (zero val/test leakage)
    smooth_end = date(baseline_end_year, 12, 31)
    files = parse_modis_files(raw_dir, start_date=smooth_start, end_date=smooth_end)
    if not files:
        raise FileNotFoundError(f"No raw MODIS GeoTIFFs found in {raw_dir} for {smooth_start}..{smooth_end}")

    print(
        f"=== Step 1: Offline Whittaker Baseline ({smooth_start} .. {smooth_end} | "
        f"Frozen stats: {baseline_start_year}-{baseline_end_year}) ===\n"
        f"  Raw files (strictly <= {smooth_end}): {len(files)} "
        f"({files[0]['file_id']} -> {files[-1]['file_id']})"
    )

    grid = get_reference_grid(files[0]["path"])
    land_mask = build_kenya_land_mask(grid, counties_path)
    n_land = int(land_mask.sum())

    cube = load_raw_modis_land_cube(files, land_mask)

    start_ord = smooth_start.toordinal()
    end_ord = smooth_end.toordinal()
    t_len = end_ord - start_ord + 1
    d0, d1, d2 = build_d2_dtd_diags(t_len)

    if calibrate_lambda:
        lam = calibrate_lambda_cv(cube, start_ord, t_len, d0, d1, d2)

    all_mondays = get_mondays_between(smooth_start, smooth_end)
    monday_idx = np.array([m.toordinal() - start_ord for m in all_mondays], dtype=np.int32)
    n_mon = len(all_mondays)
    offline_mon_land = np.full((n_mon, n_land), np.nan, dtype=np.float32)

    print(f"Running offline weighted Whittaker (d=2, lambda={lam:.1f}, T={t_len} days, {n_mon} Mondays)...")
    for b_start in range(0, n_land, batch_size):
        b_end = min(b_start + batch_size, n_land)
        b_len = b_end - b_start

        w_batch = np.zeros((t_len, b_len), dtype=np.float64)
        wy_batch = np.zeros((t_len, b_len), dtype=np.float64)

        ndvi_b = cube["ndvi_int"][:, b_start:b_end]
        ord_b = cube["acq_ord"][:, b_start:b_end]
        viu_b = cube["vi_u"][:, b_start:b_end]

        for f in range(ndvi_b.shape[0]):
            ords = ord_b[f]
            in_win = (ords >= start_ord) & (ords <= end_ord)
            if not np.any(in_win):
                continue
            cols = np.where(in_win)[0]
            rows = ords[cols] - start_ord
            ws = map_vi_usefulness_weights(viu_b[f, cols]).astype(np.float64)
            pos = ws > 0.0
            if not np.any(pos):
                continue
            cols, rows, ws = cols[pos], rows[pos], ws[pos]
            ys = ndvi_b[f, cols].astype(np.float64) * NDVI_SCALE
            np.add.at(w_batch, (rows, cols), ws)
            np.add.at(wy_batch, (rows, cols), ws * ys)

        valid_px = np.sum(w_batch > 0.0, axis=0) >= 2
        if np.any(valid_px):
            z = solve_whittaker_d2_batch(
                w_batch[:, valid_px], wy_batch[:, valid_px], lam, d0, d1, d2
            )
            z = np.clip(z, NDVI_PHYS_MIN, NDVI_PHYS_MAX)
            offline_mon_land[:, b_start:b_end][:, valid_px] = z[monday_idx, :].astype(np.float32)

        if b_end == n_land or (b_end // batch_size) % 100 == 0:
            print(f"  Smoothed {b_end:,}/{n_land:,} land pixels.")

    mon_grid = scatter_land_to_grid(offline_mon_land, land_mask, grid["lat_flipped"], np.float32)
    ds_mon = xr.Dataset(
        {"ndvi": (("time", "lat", "lon"), mon_grid)},
        coords={
            "time": pd.DatetimeIndex([pd.Timestamp(m) for m in all_mondays], name="time"),
            "lat": grid["lats_asc"],
            "lon": grid["lons"],
        },
        attrs={
            "description": "Offline weighted Whittaker smoothed Monday NDVI (2002-2019 baseline only)",
            "lambda_daily_d2": float(lam),
            "smooth_start": str(smooth_start),
            "smooth_end": str(smooth_end),
            "crs": "EPSG:4326",
        },
    )
    ds_mon.to_netcdf(
        mondays_path,
        encoding={"ndvi": {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)}},
    )
    print(f"Saved offline Monday NDVI -> {mondays_path}")

    # Compute frozen weekly statistics STRICTLY over 2003-2019
    base_sel = np.array(
        [baseline_start_year <= m.year <= baseline_end_year for m in all_mondays],
        dtype=bool,
    )
    base_mondays = [m for m, keep in zip(all_mondays, base_sel) if keep]
    base_vals = offline_mon_land[base_sel]
    base_weeks = np.array([week_bin_of_date(m) for m in base_mondays], dtype=np.int32)

    deltas = np.full_like(offline_mon_land, np.nan)
    deltas[1:] = offline_mon_land[1:] - offline_mon_land[:-1]
    base_deltas = deltas[base_sel]

    n_weeks = 52
    stats_land = {
        "ndvi_mean": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "ndvi_std": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "ndvi_min": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "ndvi_max": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "delta_mean": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "delta_std": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "delta_neg_min": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
        "delta_pos_max": np.full((n_weeks, n_land), np.nan, dtype=np.float32),
    }
    q_lo, q_hi = float(delta_quantiles[0]), float(delta_quantiles[1])

    for wk in range(1, n_weeks + 1):
        w_mask = base_weeks == wk
        sub_v = base_vals[w_mask]
        sub_d = base_deltas[w_mask]
        idx_w = wk - 1

        if sub_v.shape[0] > 0:
            stats_land["ndvi_mean"][idx_w] = np.nanmean(sub_v, axis=0)
            stats_land["ndvi_std"][idx_w] = np.nanstd(sub_v, axis=0)
            stats_land["ndvi_min"][idx_w] = np.nanmin(sub_v, axis=0)
            stats_land["ndvi_max"][idx_w] = np.nanmax(sub_v, axis=0)

        if sub_d.shape[0] > 0:
            stats_land["delta_mean"][idx_w] = np.nanmean(sub_d, axis=0)
            stats_land["delta_std"][idx_w] = np.nanstd(sub_d, axis=0)
            d_lo = np.nanquantile(sub_d, q_lo, axis=0)
            d_hi = np.nanquantile(sub_d, q_hi, axis=0)
            stats_land["delta_neg_min"][idx_w] = np.minimum(d_lo, -min_delta_mag)
            stats_land["delta_pos_max"][idx_w] = np.maximum(d_hi, min_delta_mag)

    data_vars = {
        k: (("week", "lat", "lon"), scatter_land_to_grid(v, land_mask, grid["lat_flipped"], np.float32))
        for k, v in stats_land.items()
    }
    enc = {
        k: {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)}
        for k in data_vars
    }
    ds_stats = xr.Dataset(
        data_vars,
        coords={
            "week": np.arange(1, n_weeks + 1, dtype=np.int32),
            "lat": grid["lats_asc"],
            "lon": grid["lons"],
        },
        attrs={
            "description": "Frozen weekly NDVI climatology, VCI min/max baseline & ΔNDVI constraint bounds",
            "baseline_start_year": int(baseline_start_year),
            "baseline_end_year": int(baseline_end_year),
            "smooth_start": str(smooth_start),
            "smooth_end": str(smooth_end),
            "lambda_daily_d2": float(lam),
            "difference_order": 2,
            "delta_quantiles": f"{q_lo},{q_hi}",
            "min_delta_mag": float(min_delta_mag),
            "week_bin_rule": "min(52, (doy - 1) // 7 + 1)",
            "crs": "EPSG:4326",
        },
    )
    ds_stats.to_netcdf(stats_path, encoding=enc)
    print(f"Saved frozen weekly baseline stats -> {stats_path}")
    return stats_path


def main() -> None:
    parser = argparse.ArgumentParser(description="BOKU-faithful offline Whittaker baseline (2003-2019).")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--counties-path", type=Path, default=None)
    parser.add_argument("--lambda-param", type=float, default=DEFAULT_LAMBDA)
    parser.add_argument("--calibrate-lambda", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_baseline(
        raw_dir=args.raw_dir,
        output_root=args.output_root,
        counties_path=args.counties_path,
        lam=args.lambda_param,
        calibrate_lambda=args.calibrate_lambda,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()