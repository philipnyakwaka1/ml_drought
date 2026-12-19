"""
src/preprocessing/whittaker_nrt.py

Step 2 of the native 1 km BOKU-faithful MODIS NDVI Whittaker pipeline
(Klisch & Atzberger, 2016, Remote Sensing 8(4), 267).

Uses the frozen 2003-2019 baseline statistics from `whittaker_baseline.py` to:
  1. Run causal NRT weighted Whittaker filtering over a 175-day trailing window
     strictly honoring realistic satellite composite availability
     (`nominal_start + release_lag_days <= t_proc`, where `t_proc = M0 - 1d`).
  2. Emit un-overwritten annual NetCDFs in `weekly/` indexed by TARGET Monday date:
       - ndvi_out0 .. ndvi_out4/YYYY.nc                (0..4 wk lags = y_nrt)
       - ndvi_ref/YYYY.nc                              (13-wk lagged ref = y_ref)
       - quality_out0..out4/{NLM,QLM,NWM,QWM}/YYYY.nc  (Table 2 indicators)
       - uncertainty_out0..out4/YYYY.nc                (modeled NDVI uncertainty)
       - vci1w_out0..out4, vci1w_ref/YYYY.nc
       - vci1w_unc_out0..out4/YYYY.nc
  3. Stream-calibrate the uncertainty model STRICTLY on 2003-2019 (`y_nrt - y_ref`)
     residuals and validate empirical coverage (`y_ref` inside `y_nrt ± u`)
     per split (Train 2003-2019 / Val 2020-2022 / Test 2023-2025).
  4. Stream-build operational monthly NetCDFs ready for `engineer.py` /
     `dataloader.py` under `<output_root>/monthly/`:
       - modis_VCI/modis_VCI_nrt.nc      (inv-var weighted 4 wks: out3..out0)
       - modis_VCI3M/modis_VCI3M_nrt.nc  (inv-var weighted 12 wks: out4×8, out3..out0)
       - ndvi/ndvi_nrt.nc                (inv-var weighted 4 wks: out3..out0)
       - vci_uncertainty/vci_uncertainty_nrt.nc
       - ref_baseline/*.nc               (13-wk lagged y_ref monthly reference)

Modes:
  --mode hindcast   : Full causal archive (2003-2025) + 2003-2019 uncertainty calibration
                      + y_nrt vs y_ref validation + weekly VCI1W + monthly products.
  --mode calibrate  : Re-run uncertainty calibration, validation, VCI1W & monthly build
                      from existing `weekly/` archive.
  --mode predict    : Operational live single-weekend update (`--proc-date YYYY-MM-DD`).
                      Merges monthly snapshot without overwriting past months.
"""

import argparse
import calendar
from datetime import date, timedelta
import os
from pathlib import Path
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import xarray as xr

from .whittaker_baseline import (
    BASELINE_END_YEAR,
    BASELINE_START_YEAR,
    DEFAULT_LAMBDA,
    DEFAULT_MIN_VCI_RANGE,
    DEFAULT_RELEASE_LAG_DAYS,
    MIN_OBS_WINDOW,
    NDVI_PHYS_MAX,
    NDVI_PHYS_MIN,
    NDVI_SCALE,
    WINDOW_DAYS,
    build_d2_dtd_diags,
    build_kenya_land_mask,
    get_mondays_between,
    get_reference_grid,
    load_raw_modis_land_cube,
    map_vi_usefulness_weights,
    parse_modis_files,
    scatter_land_to_grid,
    solve_whittaker_d2_batch,
    week_bin_of_date,
)

# Relative day offsets from upcoming Monday M0 inside length-176 daily grid
# [M0 - 175, ..., M0]; observations strictly restricted to [M0 - 175, M0 - 1] (175 days).
LAG_OFFSETS_DAYS: Dict[str, int] = {
    "out0": 0,   # idx 175 -> M0 (upcoming Monday, widest uncertainty)
    "out1": 7,   # idx 168 -> M0 - 7d
    "out2": 14,  # idx 161 -> M0 - 14d
    "out3": 21,  # idx 154 -> M0 - 21d
    "out4": 28,  # idx 147 -> M0 - 28d
    "ref": 91,   # idx  84 -> M0 - 91d (12 wks before + ~13 wks after)
}
NRT_LAGS = ("out0", "out1", "out2", "out3", "out4")
ALL_LAGS = NRT_LAGS + ("ref",)

MIN_UNC_NDVI = 0.005  # Floor preventing infinite inverse-variance weights
MIN_UNC_VCI = 0.5


# ==============================================================================
# Core Causal NRT Kernel (Shared by Hindcast & Live Predict)
# ==============================================================================
def load_baseline_stats(
    stats_path: Path, land_mask: np.ndarray, lat_flipped: bool
) -> Dict[str, np.ndarray]:
    """Load frozen `weekly_stats_2003_2019.nc` onto `(52, N_land)` arrays."""
    with xr.open_dataset(stats_path) as ds:
        lam = float(ds.attrs.get("lambda_daily_d2", DEFAULT_LAMBDA))
        out: Dict[str, np.ndarray] = {"lambda": np.array(lam, dtype=np.float64)}
        for var in ("ndvi_mean", "ndvi_std", "ndvi_min", "ndvi_max", "delta_neg_min", "delta_pos_max"):
            arr = ds[var].values
            if lat_flipped:
                arr = arr[:, ::-1, :]
            out[var] = arr[:, land_mask].astype(np.float32)
    return out


def apply_delta_ndvi_constraint(
    lag_ndvi: Dict[str, np.ndarray],
    target_mondays: Dict[str, date],
    base_stats: Dict[str, np.ndarray],
    constrained_mask: np.ndarray,
) -> None:
    """
    Constrain consecutive Monday-to-Monday ΔNDVI steps from `out4` outward to
    `out0` using frozen 2003-2019 weekly bounds `[delta_neg_min, delta_pos_max]`.
    """
    if not np.any(constrained_mask):
        return
    chain = ("out4", "out3", "out2", "out1", "out0")
    for idx in range(1, len(chain)):
        prev_k, cur_k = chain[idx - 1], chain[idx]
        wk_idx = week_bin_of_date(target_mondays[cur_k]) - 1
        d_lo = base_stats["delta_neg_min"][wk_idx, constrained_mask]
        d_hi = base_stats["delta_pos_max"][wk_idx, constrained_mask]

        prev_v = lag_ndvi[prev_k][constrained_mask]
        cur_v = lag_ndvi[cur_k][constrained_mask]
        valid = np.isfinite(prev_v) & np.isfinite(cur_v) & np.isfinite(d_lo) & np.isfinite(d_hi)
        if np.any(valid):
            step = np.clip(cur_v[valid] - prev_v[valid], d_lo[valid], d_hi[valid])
            updated = cur_v.copy()
            updated[valid] = np.clip(prev_v[valid] + step, NDVI_PHYS_MIN, NDVI_PHYS_MAX)
            lag_ndvi[cur_k][constrained_mask] = updated


def run_nrt_single_weekend(
    m0_date: date,
    cube: Dict[str, np.ndarray],
    file_ords: np.ndarray,
    base_stats: Dict[str, np.ndarray],
    d0: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    lam: float,
    release_lag_days: int = DEFAULT_RELEASE_LAG_DAYS,
    min_obs: int = MIN_OBS_WINDOW,
    batch_size: int = 8192,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, date]]:
    """
    Execute causal NRT Whittaker filtering for upcoming Monday `M0`
    (processing weekend `t_proc = M0 - 1 day`).
    """
    m0_ord = m0_date.toordinal()
    t_proc_ord = m0_ord - 1
    win_start_ord = m0_ord - WINDOW_DAYS  # 175-day window: [M0 - 175, M0 - 1]
    grid_len = WINDOW_DAYS + 1            # 176 days: index 175 == M0

    target_mondays = {k: m0_date - timedelta(days=off) for k, off in LAG_OFFSETS_DAYS.items()}
    lag_indices = {k: WINDOW_DAYS - off for k, off in LAG_OFFSETS_DAYS.items()}

    # Strict causal composite availability cutoff
    max_nom_ord = t_proc_ord - release_lag_days
    min_nom_ord = win_start_ord - 20
    f_idx = np.where((file_ords >= min_nom_ord) & (file_ords <= max_nom_ord))[0]

    n_land = cube["ndvi_int"].shape[1]
    lag_ndvi = {k: np.full(n_land, np.nan, dtype=np.float32) for k in ALL_LAGS}
    fitted_mask = np.zeros(n_land, dtype=bool)
    nlm = np.full(n_land, WINDOW_DAYS, dtype=np.uint8)
    qlm = np.full(n_land, 15, dtype=np.uint8)
    nwm = np.zeros(n_land, dtype=np.uint8)
    qwm = np.full(n_land, 15.0, dtype=np.float32)

    if f_idx.size > 0:
        for b_start in range(0, n_land, batch_size):
            b_end = min(b_start + batch_size, n_land)
            b_len = b_end - b_start

            w_b = np.zeros((grid_len, b_len), dtype=np.float64)
            wy_b = np.zeros((grid_len, b_len), dtype=np.float64)
            n_obs_b = np.zeros(b_len, dtype=np.int32)
            viu_sum_b = np.zeros(b_len, dtype=np.float64)
            last_ord_b = np.full(b_len, -1, dtype=np.int32)
            last_viu_b = np.full(b_len, 15, dtype=np.int32)

            ndvi_f = cube["ndvi_int"][f_idx, b_start:b_end]
            ord_f = cube["acq_ord"][f_idx, b_start:b_end]
            viu_f = cube["vi_u"][f_idx, b_start:b_end]

            for r in range(len(f_idx)):
                ords = ord_f[r]
                in_win = (ords >= win_start_ord) & (ords <= t_proc_ord)
                if not np.any(in_win):
                    continue
                cols = np.where(in_win)[0]
                vius = viu_f[r, cols]
                ws = map_vi_usefulness_weights(vius).astype(np.float64)
                pos = ws > 0.0
                if not np.any(pos):
                    continue

                cols = cols[pos]
                vius = vius[pos].astype(np.int32)
                ws = ws[pos]
                ords_ok = ords[cols]
                rows = ords_ok - win_start_ord
                ys = ndvi_f[r, cols].astype(np.float64) * NDVI_SCALE

                np.add.at(w_b, (rows, cols), ws)
                np.add.at(wy_b, (rows, cols), ws * ys)
                np.add.at(n_obs_b, cols, 1)
                np.add.at(viu_sum_b, cols, vius)

                newer = ords_ok > last_ord_b[cols]
                tied_better = (ords_ok == last_ord_b[cols]) & (vius < last_viu_b[cols])
                upd = newer | tied_better
                if np.any(upd):
                    u_cols = cols[upd]
                    last_ord_b[u_cols] = ords_ok[upd]
                    last_viu_b[u_cols] = vius[upd]

            has_obs = n_obs_b > 0
            nwm[b_start:b_end] = np.clip(n_obs_b, 0, 255).astype(np.uint8)
            if np.any(has_obs):
                qwm[b_start:b_end][has_obs] = (viu_sum_b[has_obs] / n_obs_b[has_obs]).astype(np.float32)
                nlm[b_start:b_end][has_obs] = np.clip(t_proc_ord - last_ord_b[has_obs], 0, WINDOW_DAYS).astype(np.uint8)
                qlm[b_start:b_end][has_obs] = last_viu_b[has_obs].astype(np.uint8)

            distinct_days = np.sum(w_b > 0.0, axis=0)
            fit_local = (n_obs_b >= min_obs) & (distinct_days >= 2)
            if np.any(fit_local):
                z = solve_whittaker_d2_batch(
                    w_b[:, fit_local], wy_b[:, fit_local], lam, d0, d1, d2
                )
                z = np.clip(z, NDVI_PHYS_MIN, NDVI_PHYS_MAX).astype(np.float32)
                for k in ALL_LAGS:
                    lag_ndvi[k][b_start:b_end][fit_local] = z[lag_indices[k], :]
                fitted_mask[b_start:b_end][fit_local] = True

    apply_delta_ndvi_constraint(lag_ndvi, target_mondays, base_stats, fitted_mask)

    fallback = ~fitted_mask
    if np.any(fallback):
        for k in ALL_LAGS:
            wk_idx = week_bin_of_date(target_mondays[k]) - 1
            lag_ndvi[k][fallback] = base_stats["ndvi_mean"][wk_idx, fallback]

    quality = {"NLM": nlm, "QLM": qlm, "NWM": nwm, "QWM": qwm}
    return lag_ndvi, quality, target_mondays


# ==============================================================================
# Atomic NetCDF I/O Helpers (Memory-Safe & Non-Overwriting)
# ==============================================================================
def _atomic_to_netcdf(ds: xr.Dataset, path: Path, encoding: Dict[str, Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp.nc")
    ds.to_netcdf(tmp_path, encoding=encoding)
    os.replace(tmp_path, path)


def _save_annual_grid(
    out_dir: Path,
    year: int,
    var_name: str,
    dates: List[date],
    values_land: np.ndarray,
    land_mask: np.ndarray,
    grid: Dict[str, object],
    dtype: np.dtype = np.float32,
) -> None:
    if not dates:
        return
    arr_3d = scatter_land_to_grid(values_land, land_mask, grid["lat_flipped"], dtype=dtype)
    ds = xr.Dataset(
        {var_name: (("time", "lat", "lon"), arr_3d)},
        coords={
            "time": pd.DatetimeIndex([pd.Timestamp(d) for d in dates], name="time"),
            "lat": grid["lats_asc"],
            "lon": grid["lons"],
        },
        attrs={"crs": "EPSG:4326"},
    )
    fill_val = np.float32(np.nan) if dtype == np.float32 else np.uint8(255)
    enc = {var_name: {"zlib": True, "complevel": 4, "dtype": str(np.dtype(dtype)), "_FillValue": fill_val}}
    _atomic_to_netcdf(ds, out_dir / f"{year}.nc", enc)


def _upsert_date_slice(
    nc_path: Path,
    target_date: date,
    var_dict: Dict[str, np.ndarray],
    land_mask: np.ndarray,
    grid: Dict[str, object],
    dtype: np.dtype = np.float32,
    allow_overwrite: bool = False,
    attrs: Optional[Dict[str, object]] = None,
) -> None:
    """Insert or update a single date slice inside `nc_path` without altering other dates."""
    new_ts = pd.Timestamp(target_date)
    dvars = {
        k: (("time", "lat", "lon"), scatter_land_to_grid(v, land_mask, grid["lat_flipped"], dtype=dtype)[np.newaxis, :, :])
        for k, v in var_dict.items()
    }
    ds_new = xr.Dataset(
        dvars,
        coords={"time": pd.DatetimeIndex([new_ts], name="time"), "lat": grid["lats_asc"], "lon": grid["lons"]},
        attrs={"crs": "EPSG:4326", **(attrs or {})},
    )

    if nc_path.exists():
        with xr.open_dataset(nc_path) as existing:
            ds_old = existing.load()
        if new_ts in pd.DatetimeIndex(ds_old.time.values) and not allow_overwrite:
            return
        ds_old = ds_old.drop_sel(time=new_ts, errors="ignore")
        ds_merged = xr.concat([ds_old, ds_new], dim="time").sortby("time")
    else:
        ds_merged = ds_new

    fill_val = np.float32(np.nan) if dtype == np.float32 else np.uint8(255)
    enc = {k: {"zlib": True, "complevel": 4, "dtype": str(np.dtype(dtype)), "_FillValue": fill_val} for k in var_dict}
    _atomic_to_netcdf(ds_merged, nc_path, enc)


def _load_annual_land(
    folder: Path, years: Sequence[int], land_mask: np.ndarray, var_name: str, lat_flipped: bool
) -> Tuple[List[date], np.ndarray]:
    """Load annual NetCDF files over `years` into `(N_dates, N_land)`."""
    all_dates: List[date] = []
    chunks: List[np.ndarray] = []
    for yr in years:
        p = folder / f"{yr}.nc"
        if not p.exists():
            continue
        with xr.open_dataset(p) as ds:
            arr = ds[var_name].values
            if lat_flipped:
                arr = arr[:, ::-1, :]
            chunks.append(arr[:, land_mask])
            all_dates.extend([pd.Timestamp(t).date() for t in ds.time.values])
    if not chunks:
        return [], np.empty((0, int(land_mask.sum())), dtype=np.float32)
    return all_dates, np.concatenate(chunks, axis=0)


# ==============================================================================
# Streaming Uncertainty Calibration (Strictly 2003-2019), Validation & Monthly
# ==============================================================================
def _build_uncertainty_features(
    target_mondays: Sequence[date],
    nlm: np.ndarray,
    qlm: np.ndarray,
    nwm: np.ndarray,
    qwm: np.ndarray,
    std_col: np.ndarray,
) -> np.ndarray:
    """Design matrix `[NLM, QLM, NWM, QWM, sin(2pi*w/52), cos(2pi*w/52), ndvi_std]`."""
    wks = np.array([week_bin_of_date(d) for d in target_mondays], dtype=np.float64)
    ang = 2.0 * np.pi * wks / 52.0
    return np.column_stack([
        nlm.astype(np.float64),
        qlm.astype(np.float64),
        nwm.astype(np.float64),
        qwm.astype(np.float64),
        np.sin(ang),
        np.cos(ang),
        np.where(np.isfinite(std_col), std_col, 0.05).astype(np.float64),
    ])


def fit_uncertainty_models(
    weekly_dir: Path,
    base_stats: Dict[str, np.ndarray],
    land_mask: np.ndarray,
    lat_flipped: bool,
    calib_start_year: int = BASELINE_START_YEAR,
    calib_end_year: int = BASELINE_END_YEAR,
    coverage_target: float = 0.68,
    max_samples_per_lag: int = 250_000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Stream year-by-year over `2003-2019` ONLY to calibrate per-lag Ridge
    uncertainty models predicting `|y_nrt - y_ref|` from Table 2 quality flags.
    """
    rng = np.random.default_rng(seed)
    calib_years = list(range(calib_start_year, calib_end_year + 1))
    per_date_cap = max(50, int(np.ceil(max_samples_per_lag / max(1, len(calib_years) * 52))))

    models: Dict[str, Dict[str, object]] = {}
    print(
        f"\n=== Calibrating Uncertainty Models Strictly on {calib_start_year}-{calib_end_year} "
        f"(Target coverage: {coverage_target*100:.0f}%) ==="
    )

    for lag in NRT_LAGS:
        x_parts, e_parts = [], []
        for yr in calib_years:
            ref_d, ref_v = _load_annual_land(weekly_dir / "ndvi_ref", [yr], land_mask, "ndvi", lat_flipped)
            if not ref_d:
                continue
            ref_map = {d: i for i, d in enumerate(ref_d)}

            d_nrt, v_nrt = _load_annual_land(weekly_dir / f"ndvi_{lag}", [yr], land_mask, "ndvi", lat_flipped)
            if not d_nrt:
                continue
            _, v_nlm = _load_annual_land(weekly_dir / f"quality_{lag}" / "NLM", [yr], land_mask, "NLM", lat_flipped)
            _, v_qlm = _load_annual_land(weekly_dir / f"quality_{lag}" / "QLM", [yr], land_mask, "QLM", lat_flipped)
            _, v_nwm = _load_annual_land(weekly_dir / f"quality_{lag}" / "NWM", [yr], land_mask, "NWM", lat_flipped)
            _, v_qwm = _load_annual_land(weekly_dir / f"quality_{lag}" / "QWM", [yr], land_mask, "QWM", lat_flipped)

            for i_nrt, dt in enumerate(d_nrt):
                if dt not in ref_map:
                    continue
                yr_v = ref_v[ref_map[dt]]
                yn = v_nrt[i_nrt]
                ok = np.isfinite(yn) & np.isfinite(yr_v)
                if not np.any(ok):
                    continue
                cand = np.where(ok)[0]
                take = cand if cand.size <= per_date_cap else rng.choice(cand, size=per_date_cap, replace=False)
                wk_idx = week_bin_of_date(dt) - 1
                x_parts.append(_build_uncertainty_features(
                    [dt] * len(take),
                    v_nlm[i_nrt, take],
                    v_qlm[i_nrt, take],
                    v_nwm[i_nrt, take],
                    v_qwm[i_nrt, take],
                    base_stats["ndvi_std"][wk_idx, take],
                ))
                e_parts.append(np.abs(yn[take] - yr_v[take]).astype(np.float64))

        if not x_parts:
            raise RuntimeError(f"No overlapping target Mondays for {lag} vs ref in {calib_start_year}-{calib_end_year}.")

        X = np.concatenate(x_parts, axis=0)
        y_abs = np.concatenate(e_parts, axis=0)

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        reg = Ridge(alpha=10.0)
        reg.fit(Xs, y_abs)
        raw_pred = np.maximum(reg.predict(Xs), MIN_UNC_NDVI)
        scale_factor = max(float(np.quantile(y_abs / raw_pred, coverage_target)), 1.0e-3)

        models[lag] = {
            "scaler": scaler,
            "reg": reg,
            "scale_factor": scale_factor,
            "min_unc_ndvi": MIN_UNC_NDVI,
            "n_samples": int(len(y_abs)),
        }
        u_cal = np.maximum(raw_pred * scale_factor, MIN_UNC_NDVI)
        emp_cov = float(np.mean(y_abs <= u_cal) * 100.0)
        print(
            f"  {lag}: n={len(y_abs):,} | mean |e|={y_abs.mean():.4f} | "
            f"scale_factor={scale_factor:.3f} | calib coverage={emp_cov:.1f}%"
        )

    return {
        "calib_years": [calib_start_year, calib_end_year],
        "coverage_target": coverage_target,
        "feature_names": ["NLM", "QLM", "NWM", "QWM", "sin_w", "cos_w", "ndvi_std"],
        "models": models,
    }


def predict_lag_uncertainty(
    model_bundle: Dict[str, object],
    lag: str,
    target_date: date,
    nlm: np.ndarray,
    qlm: np.ndarray,
    nwm: np.ndarray,
    qwm: np.ndarray,
    base_stats: Dict[str, np.ndarray],
) -> np.ndarray:
    """Predict pixel-level uncertainty (NDVI units) for one target Monday and lag."""
    m = model_bundle["models"][lag]
    wk_idx = week_bin_of_date(target_date) - 1
    std_row = base_stats["ndvi_std"][wk_idx]
    valid = np.isfinite(std_row)
    out = np.full(nlm.shape, np.nan, dtype=np.float32)
    if not np.any(valid):
        return out

    X = _build_uncertainty_features(
        [target_date] * int(valid.sum()),
        nlm[valid],
        qlm[valid],
        nwm[valid],
        qwm[valid],
        std_row[valid],
    )
    Xs = m["scaler"].transform(X)
    raw = np.maximum(m["reg"].predict(Xs), m["min_unc_ndvi"])
    out[valid] = np.maximum(raw * m["scale_factor"], m["min_unc_ndvi"]).astype(np.float32)
    return out


def compute_weekly_vci(
    ndvi_land: np.ndarray,
    target_date: date,
    base_stats: Dict[str, np.ndarray],
    min_vci_range: float = DEFAULT_MIN_VCI_RANGE,
    unc_ndvi_land: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Klisch & Atzberger (2016) Eq. (1) pixel-level VCI1W with range guard."""
    wk_idx = week_bin_of_date(target_date) - 1
    ndvi_min = base_stats["ndvi_min"][wk_idx]
    ndvi_max = base_stats["ndvi_max"][wk_idx]
    rng = ndvi_max - ndvi_min

    valid = np.isfinite(ndvi_land) & np.isfinite(rng) & (rng >= min_vci_range)
    vci = np.full(ndvi_land.shape, np.nan, dtype=np.float32)
    vci[valid] = (100.0 * (ndvi_land[valid] - ndvi_min[valid]) / rng[valid]).astype(np.float32)

    if unc_ndvi_land is None:
        return vci, None
    vci_unc = np.full(ndvi_land.shape, np.nan, dtype=np.float32)
    v_u = valid & np.isfinite(unc_ndvi_land)
    vci_unc[v_u] = np.maximum(100.0 * unc_ndvi_land[v_u] / rng[v_u], MIN_UNC_VCI).astype(np.float32)
    return vci, vci_unc


def _inv_var_weighted_mean(
    values_list: List[np.ndarray],
    unc_list: List[np.ndarray],
    min_unc: float,
    min_valid_weeks: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse-variance weighted average across consolidation weeks."""
    stack_v = np.stack(values_list, axis=0).astype(np.float64)
    stack_u = np.stack(unc_list, axis=0).astype(np.float64)
    valid = np.isfinite(stack_v) & np.isfinite(stack_u)
    w = np.where(valid, 1.0 / np.maximum(stack_u, min_unc) ** 2, 0.0)
    w_sum = np.sum(w, axis=0)
    ok = (np.sum(valid, axis=0) >= min_valid_weeks) & (w_sum > 0.0)

    n_land = stack_v.shape[1]
    mean_out = np.full(n_land, np.nan, dtype=np.float32)
    unc_out = np.full(n_land, np.nan, dtype=np.float32)
    if np.any(ok):
        mean_out[ok] = (
            np.sum(w[:, ok] * np.where(valid[:, ok], stack_v[:, ok], 0.0), axis=0) / w_sum[ok]
        ).astype(np.float32)
        unc_out[ok] = (1.0 / np.sqrt(w_sum[ok])).astype(np.float32)
    return mean_out, unc_out


def _last_monday_of_month(year: int, month: int) -> date:
    last_day = date(year, month, calendar.monthrange(year, month)[1])
    return last_day - timedelta(days=last_day.weekday())


def build_monthly_products(
    output_root: Path,
    years: Sequence[int],
    land_mask: np.ndarray,
    grid: Dict[str, object],
    min_weeks_1m: int = 3,
    min_weeks_3m: int = 9,
    merge_existing: bool = False,
) -> None:
    """
    Stream year-by-year (low peak RAM) to build monthly NetCDFs aligned to
    month-start dates (`YYYY-MM-01`) and ascending latitudes for `engineer.py`:
      - VCI1M / NDVI : 4 Mondays ending at month's last Monday `[out3, out2, out1, out0]`
      - VCI3M        : 12 Mondays `[out4×8, out3, out2, out1, out0]`
    When `merge_existing=True` (live `--mode predict`), upserts only processed
    months without overwriting earlier years in `monthly/`.
    """
    weekly_dir = output_root / "weekly"
    monthly_dir = output_root / "monthly"
    lat_flipped = bool(grid["lat_flipped"])
    n_land = int(land_mask.sum())
    nan_v = np.full(n_land, np.nan, dtype=np.float32)

    lags_4w = ["out3", "out2", "out1", "out0"]
    lags_12w = ["out4"] * 8 + ["out3", "out2", "out1", "out0"]

    m_dates: List[date] = []
    out_buckets: Dict[str, List[np.ndarray]] = {
        k: [] for k in (
            "vci1m_nrt", "vci3m_nrt", "ndvi_nrt",
            "vci1m_unc", "vci3m_unc", "ndvi_unc",
            "vci1m_ref", "vci3m_ref", "ndvi_ref",
        )
    }

    for yr in sorted(years):
        # Load only (yr - 1, yr) so Jan/Feb 12-week lookbacks stay bounded in RAM
        load_yrs = [yr - 1, yr]

        def _idx_lag(folder: Path, var_name: str) -> Dict[date, np.ndarray]:
            ds_l, vals = _load_annual_land(folder, load_yrs, land_mask, var_name, lat_flipped)
            return {d: vals[i] for i, d in enumerate(ds_l)}

        vci_m = {l: _idx_lag(weekly_dir / f"vci1w_{l}", "vci1w") for l in ALL_LAGS}
        vci_u = {l: _idx_lag(weekly_dir / f"vci1w_unc_{l}", "vci1w_unc") for l in NRT_LAGS}
        ndvi_m = {l: _idx_lag(weekly_dir / f"ndvi_{l}", "ndvi") for l in ALL_LAGS}
        ndvi_u = {l: _idx_lag(weekly_dir / f"uncertainty_{l}", "uncertainty") for l in NRT_LAGS}

        for mo in range(1, 13):
            m_last = _last_monday_of_month(yr, mo)
            mon_4 = [m_last - timedelta(days=7 * j) for j in range(3, -1, -1)]
            mon_12 = [m_last - timedelta(days=7 * j) for j in range(11, -1, -1)]

            p4_v = [(vci_m[l][d], vci_u[l][d]) for d, l in zip(mon_4, lags_4w) if d in vci_m[l] and d in vci_u[l]]
            p4_n = [(ndvi_m[l][d], ndvi_u[l][d]) for d, l in zip(mon_4, lags_4w) if d in ndvi_m[l] and d in ndvi_u[l]]
            p12_v = [(vci_m[l][d], vci_u[l][d]) for d, l in zip(mon_12, lags_12w) if d in vci_m[l] and d in vci_u[l]]

            if not p4_v and not p4_n:
                continue

            m_dates.append(date(yr, mo, 1))
            mv, mu = _inv_var_weighted_mean([p[0] for p in p4_v], [p[1] for p in p4_v], MIN_UNC_VCI, min_weeks_1m) if p4_v else (nan_v.copy(), nan_v.copy())
            mn, mnu = _inv_var_weighted_mean([p[0] for p in p4_n], [p[1] for p in p4_n], MIN_UNC_NDVI, min_weeks_1m) if p4_n else (nan_v.copy(), nan_v.copy())
            mv3, mu3 = _inv_var_weighted_mean([p[0] for p in p12_v], [p[1] for p in p12_v], MIN_UNC_VCI, min_weeks_3m) if p12_v else (nan_v.copy(), nan_v.copy())

            out_buckets["vci1m_nrt"].append(mv)
            out_buckets["vci1m_unc"].append(mu)
            out_buckets["ndvi_nrt"].append(mn)
            out_buckets["ndvi_unc"].append(mnu)
            out_buckets["vci3m_nrt"].append(mv3)
            out_buckets["vci3m_unc"].append(mu3)

            r4_v = [vci_m["ref"][d] for d in mon_4 if d in vci_m["ref"]]
            r4_n = [ndvi_m["ref"][d] for d in mon_4 if d in ndvi_m["ref"]]
            r12_v = [vci_m["ref"][d] for d in mon_12 if d in vci_m["ref"]]
            out_buckets["vci1m_ref"].append(np.nanmean(np.stack(r4_v), axis=0).astype(np.float32) if len(r4_v) >= min_weeks_1m else nan_v.copy())
            out_buckets["ndvi_ref"].append(np.nanmean(np.stack(r4_n), axis=0).astype(np.float32) if len(r4_n) >= min_weeks_1m else nan_v.copy())
            out_buckets["vci3m_ref"].append(np.nanmean(np.stack(r12_v), axis=0).astype(np.float32) if len(r12_v) >= min_weeks_3m else nan_v.copy())

    if not m_dates:
        print("[Warn] No monthly composites built.")
        return

    specs = [
        ("modis_VCI/modis_VCI_nrt.nc", {"modis_VCI": out_buckets["vci1m_nrt"]}, "Operational NRT monthly VCI1M (4-wk out3..out0)"),
        ("modis_VCI3M/modis_VCI3M_nrt.nc", {"modis_VCI3M": out_buckets["vci3m_nrt"]}, "Operational NRT monthly VCI3M (12-wk out4x8 + out3..out0)"),
        ("ndvi/ndvi_nrt.nc", {"ndvi": out_buckets["ndvi_nrt"]}, "Operational NRT monthly NDVI (4-wk out3..out0)"),
        (
            "vci_uncertainty/vci_uncertainty_nrt.nc",
            {"vci1m_unc": out_buckets["vci1m_unc"], "vci3m_unc": out_buckets["vci3m_unc"], "ndvi_unc": out_buckets["ndvi_unc"]},
            "Propagated monthly NRT lower-bound uncertainty (sum(w)^-0.5)",
        ),
        ("ref_baseline/modis_VCI/modis_VCI_ref.nc", {"modis_VCI": out_buckets["vci1m_ref"]}, "13-wk lagged reference monthly VCI1M"),
        ("ref_baseline/modis_VCI3M/modis_VCI3M_ref.nc", {"modis_VCI3M": out_buckets["vci3m_ref"]}, "13-wk lagged reference monthly VCI3M"),
        ("ref_baseline/ndvi/ndvi_ref.nc", {"ndvi": out_buckets["ndvi_ref"]}, "13-wk lagged reference monthly NDVI"),
    ]

    time_idx = pd.DatetimeIndex([pd.Timestamp(d) for d in m_dates], name="time")
    for rel_path, vmap, desc in specs:
        out_p = monthly_dir / rel_path
        if merge_existing:
            for i_m, dt in enumerate(m_dates):
                _upsert_date_slice(
                    out_p,
                    dt,
                    {k: v[i_m] for k, v in vmap.items()},
                    land_mask,
                    grid,
                    dtype=np.float32,
                    allow_overwrite=True,
                    attrs={"description": desc},
                )
        else:
            dvars = {
                k: (("time", "lat", "lon"), scatter_land_to_grid(np.stack(v), land_mask, lat_flipped, np.float32))
                for k, v in vmap.items()
            }
            enc = {k: {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": np.float32(np.nan)} for k in dvars}
            ds = xr.Dataset(
                dvars,
                coords={"time": time_idx, "lat": grid["lats_asc"], "lon": grid["lons"]},
                attrs={"description": desc, "weighting": "inverse_variance_from_2003_2019_uncertainty", "crs": "EPSG:4326"},
            )
            _atomic_to_netcdf(ds, out_p, enc)
        print(f"Saved monthly product -> {out_p} ({len(m_dates)} month(s))")


def validate_nrt_vs_ref_and_derive_products(
    output_root: Path,
    model_bundle: Dict[str, object],
    base_stats: Dict[str, np.ndarray],
    land_mask: np.ndarray,
    grid: Dict[str, object],
    years: Sequence[int],
    min_vci_range: float = DEFAULT_MIN_VCI_RANGE,
    build_monthly: bool = True,
) -> pd.DataFrame:
    weekly_dir = output_root / "weekly"
    splits = {
        "train_2003_2019": (2003, 2019),
        "val_2020_2022": (2020, 2022),
        "test_2023_2025": (2023, 2025),
    }
    val_acc: Dict[Tuple[str, str], Dict[str, float]] = {}

    for yr in years:
        ref_dates, ref_vals = _load_annual_land(weekly_dir / "ndvi_ref", [yr], land_mask, "ndvi", grid["lat_flipped"])
        ref_map = {d: i for i, d in enumerate(ref_dates)}

        if ref_dates:
            vci_ref_list = [compute_weekly_vci(ref_vals[i], d, base_stats, min_vci_range)[0] for i, d in enumerate(ref_dates)]
            _save_annual_grid(weekly_dir / "vci1w_ref", yr, "vci1w", ref_dates, np.stack(vci_ref_list), land_mask, grid)

        for lag in NRT_LAGS:
            d_nrt, v_nrt = _load_annual_land(weekly_dir / f"ndvi_{lag}", [yr], land_mask, "ndvi", grid["lat_flipped"])
            if not d_nrt:
                continue
            _, v_nlm = _load_annual_land(weekly_dir / f"quality_{lag}" / "NLM", [yr], land_mask, "NLM", grid["lat_flipped"])
            _, v_qlm = _load_annual_land(weekly_dir / f"quality_{lag}" / "QLM", [yr], land_mask, "QLM", grid["lat_flipped"])
            _, v_nwm = _load_annual_land(weekly_dir / f"quality_{lag}" / "NWM", [yr], land_mask, "NWM", grid["lat_flipped"])
            _, v_qwm = _load_annual_land(weekly_dir / f"quality_{lag}" / "QWM", [yr], land_mask, "QWM", grid["lat_flipped"])

            unc_list, vci_list, vci_unc_list = [], [], []
            for i, dt in enumerate(d_nrt):
                u_ndvi = predict_lag_uncertainty(model_bundle, lag, dt, v_nlm[i], v_qlm[i], v_nwm[i], v_qwm[i], base_stats)
                vci_w, u_vci = compute_weekly_vci(v_nrt[i], dt, base_stats, min_vci_range, unc_ndvi_land=u_ndvi)
                unc_list.append(u_ndvi)
                vci_list.append(vci_w)
                vci_unc_list.append(u_vci)

                if dt in ref_map:
                    sp = next((s for s, (y0, y1) in splits.items() if y0 <= dt.year <= y1), "future")
                    yr_v = ref_vals[ref_map[dt]]
                    ok = np.isfinite(v_nrt[i]) & np.isfinite(yr_v) & np.isfinite(u_ndvi)
                    if np.any(ok):
                        err = (v_nrt[i, ok] - yr_v[ok]).astype(np.float64)
                        u_ok = u_ndvi[ok].astype(np.float64)
                        acc = val_acc.setdefault(
                            (sp, lag), {"n": 0, "se": 0.0, "ae": 0.0, "bias": 0.0, "u_sum": 0.0, "covered": 0}
                        )
                        acc["n"] += int(err.size)
                        acc["se"] += float(np.sum(err ** 2))
                        acc["ae"] += float(np.sum(np.abs(err)))
                        acc["bias"] += float(np.sum(err))
                        acc["u_sum"] += float(np.sum(u_ok))
                        acc["covered"] += int(np.sum(np.abs(err) <= u_ok))

            _save_annual_grid(weekly_dir / f"uncertainty_{lag}", yr, "uncertainty", d_nrt, np.stack(unc_list), land_mask, grid)
            _save_annual_grid(weekly_dir / f"vci1w_{lag}", yr, "vci1w", d_nrt, np.stack(vci_list), land_mask, grid)
            _save_annual_grid(weekly_dir / f"vci1w_unc_{lag}", yr, "vci1w_unc", d_nrt, np.stack(vci_unc_list), land_mask, grid)

    val_rows = []
    for (sp, lag), acc in sorted(val_acc.items()):
        n = max(1, acc["n"])
        val_rows.append({
            "Split": sp,
            "Lag": lag,
            "RMSE_NDVI": round(float(np.sqrt(acc["se"] / n)), 5),
            "MAE_NDVI": round(float(acc["ae"] / n), 5),
            "Bias_NDVI": round(float(acc["bias"] / n), 5),
            "Mean_Uncertainty": round(float(acc["u_sum"] / n), 5),
            "Ref_Inside_Unc%": round(float(100.0 * acc["covered"] / n), 1),
            "Pixel_Weeks": int(acc["n"]),
        })
    val_df = pd.DataFrame(val_rows)
    if not val_df.empty:
        val_path = output_root / "baseline_stats" / "validation_nrt_vs_ref.csv"
        val_df.to_csv(val_path, index=False)
        print("\n=== BOKU Validation: y_nrt (out0..out4) vs y_ref (13-week reference) ===")
        print(val_df.to_string(index=False))
        print(f"Saved validation summary -> {val_path}\n")

    if build_monthly:
        build_monthly_products(output_root, years, land_mask, grid, merge_existing=False)

    return val_df


# ==============================================================================
# CLI Modes: hindcast | calibrate | predict
# ==============================================================================
def run_hindcast(
    raw_dir: Path,
    output_root: Path,
    counties_path: Optional[Path] = None,
    start_year: int = 2003,
    end_year: int = 2025,
    release_lag_days: int = DEFAULT_RELEASE_LAG_DAYS,
    batch_size: int = 8192,
    coverage_target: float = 0.68,
    min_vci_range: float = DEFAULT_MIN_VCI_RANGE,
    overwrite: bool = False,
) -> None:
    stats_path = output_root / "baseline_stats" / f"weekly_stats_{BASELINE_START_YEAR}_{BASELINE_END_YEAR}.nc"
    if not stats_path.exists():
        raise FileNotFoundError(f"Frozen baseline stats missing: {stats_path}. Run whittaker_baseline.py first.")

    files = parse_modis_files(raw_dir, start_date=date(start_year - 1, 1, 1), end_date=date(end_year + 1, 5, 1))
    if not files:
        raise FileNotFoundError(f"No raw MODIS GeoTIFFs found in {raw_dir}")

    grid = get_reference_grid(files[0]["path"])
    land_mask = build_kenya_land_mask(grid, counties_path)
    base_stats = load_baseline_stats(stats_path, land_mask, grid["lat_flipped"])
    lam = float(base_stats["lambda"])

    cube = load_raw_modis_land_cube(files, land_mask)
    file_ords = np.array([e["nominal_ord"] for e in files], dtype=np.int32)
    d0, d1, d2 = build_d2_dtd_diags(WINDOW_DAYS + 1)

    weekly_dir = output_root / "weekly"
    all_target_years = list(range(start_year, end_year + 1))
    buffers: Dict[Tuple[int, str], Dict[str, List]] = {}

    def _flush_year(yr_done: int) -> None:
        keys = [k for k in list(buffers.keys()) if k[0] == yr_done]
        for yr, slot in sorted(keys):
            b = buffers.pop((yr, slot))
            order = np.argsort([d.toordinal() for d in b["dates"]])
            s_dates = [b["dates"][i] for i in order]
            s_vals = np.stack([b["vals"][i] for i in order], axis=0)
            if slot.startswith("ndvi_"):
                vname, dt_out = "ndvi", np.float32
            else:
                qk = slot.split("/")[-1]
                vname, dt_out = qk, (np.float32 if qk == "QWM" else np.uint8)
            _save_annual_grid(weekly_dir / slot, yr, vname, s_dates, s_vals, land_mask, grid, dtype=dt_out)
        if keys:
            print(f"  [Flushed] Completed weekly archive for year {yr_done} -> {weekly_dir}")

    proc_mondays = get_mondays_between(date(start_year, 1, 1), date(end_year, 12, 31) + timedelta(days=98))
    print(
        f"=== Step 2 (Hindcast): {start_year}-{end_year} | lambda={lam:.1f} | "
        f"release_lag={release_lag_days}d | {len(proc_mondays)} weekends ==="
    )

    flushed_up_to = start_year - 1
    for idx, m0 in enumerate(proc_mondays):
        if not overwrite:
            cand_yrs = {(m0 - timedelta(days=off)).year for off in LAG_OFFSETS_DAYS.values()}
            if all(
                (weekly_dir / f"ndvi_{k}" / f"{yr}.nc").exists()
                for yr in cand_yrs
                if start_year <= yr <= end_year
                for k in ALL_LAGS
            ):
                continue

        lag_ndvi, quality, target_mondays = run_nrt_single_weekend(
            m0_date=m0,
            cube=cube,
            file_ords=file_ords,
            base_stats=base_stats,
            d0=d0,
            d1=d1,
            d2=d2,
            lam=lam,
            release_lag_days=release_lag_days,
            batch_size=batch_size,
        )

        for k in ALL_LAGS:
            td = target_mondays[k]
            if start_year <= td.year <= end_year:
                b = buffers.setdefault((td.year, f"ndvi_{k}"), {"dates": [], "vals": []})
                b["dates"].append(td)
                b["vals"].append(lag_ndvi[k])
                if k in NRT_LAGS:
                    for qk in ("NLM", "QLM", "NWM", "QWM"):
                        bq = buffers.setdefault((td.year, f"quality_{k}/{qk}"), {"dates": [], "vals": []})
                        bq["dates"].append(td)
                        bq["vals"].append(quality[qk])

        # Flush any target year completely finalized (ref Monday has passed Dec 31)
        ref_year_done = target_mondays["ref"].year - 1
        while flushed_up_to < ref_year_done and flushed_up_to < end_year:
            flushed_up_to += 1
            _flush_year(flushed_up_to)

        if (idx + 1) % 52 == 0 or (idx + 1) == len(proc_mondays):
            print(f"  Processed {idx + 1:4d}/{len(proc_mondays)} weekends (current M0={m0}).")

    for yr_rem in sorted({k[0] for k in buffers}):
        _flush_year(yr_rem)

    model_bundle = fit_uncertainty_models(
        weekly_dir=weekly_dir,
        base_stats=base_stats,
        land_mask=land_mask,
        lat_flipped=grid["lat_flipped"],
        calib_start_year=BASELINE_START_YEAR,
        calib_end_year=BASELINE_END_YEAR,
        coverage_target=coverage_target,
    )
    model_path = output_root / "baseline_stats" / "uncertainty_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(model_bundle, f)
    print(f"Saved frozen uncertainty model -> {model_path}")

    validate_nrt_vs_ref_and_derive_products(
        output_root=output_root,
        model_bundle=model_bundle,
        base_stats=base_stats,
        land_mask=land_mask,
        grid=grid,
        years=all_target_years,
        min_vci_range=min_vci_range,
        build_monthly=True,
    )


def run_calibrate_only(
    raw_dir: Path,
    output_root: Path,
    counties_path: Optional[Path] = None,
    start_year: int = 2003,
    end_year: int = 2025,
    coverage_target: float = 0.68,
    min_vci_range: float = DEFAULT_MIN_VCI_RANGE,
) -> None:
    files = parse_modis_files(raw_dir)
    grid = get_reference_grid(files[0]["path"])
    land_mask = build_kenya_land_mask(grid, counties_path)
    stats_path = output_root / "baseline_stats" / f"weekly_stats_{BASELINE_START_YEAR}_{BASELINE_END_YEAR}.nc"
    base_stats = load_baseline_stats(stats_path, land_mask, grid["lat_flipped"])

    model_bundle = fit_uncertainty_models(
        weekly_dir=output_root / "weekly",
        base_stats=base_stats,
        land_mask=land_mask,
        lat_flipped=grid["lat_flipped"],
        calib_start_year=BASELINE_START_YEAR,
        calib_end_year=BASELINE_END_YEAR,
        coverage_target=coverage_target,
    )
    with (output_root / "baseline_stats" / "uncertainty_model.pkl").open("wb") as f:
        pickle.dump(model_bundle, f)

    validate_nrt_vs_ref_and_derive_products(
        output_root=output_root,
        model_bundle=model_bundle,
        base_stats=base_stats,
        land_mask=land_mask,
        grid=grid,
        years=list(range(start_year, end_year + 1)),
        min_vci_range=min_vci_range,
        build_monthly=True,
    )


def run_predict_live(
    raw_dir: Path,
    output_root: Path,
    proc_date: date,
    counties_path: Optional[Path] = None,
    release_lag_days: int = DEFAULT_RELEASE_LAG_DAYS,
    min_vci_range: float = DEFAULT_MIN_VCI_RANGE,
    build_monthly: bool = False,
) -> None:
    """
    Operational single-weekend NRT run.
    Snaps `proc_date` to upcoming Monday `M0`, reads only the newest ~200 days
    of raw GeoTIFFs, writes non-overwritten `out0..out4` + `ref` + quality +
    uncertainty + VCI1W into `weekly/`, and safely upserts that month into
    `monthly/` (preserving all earlier months/years).
    """
    days_to_monday = (0 - proc_date.weekday()) % 7
    m0 = proc_date + timedelta(days=days_to_monday)

    files = parse_modis_files(
        raw_dir,
        start_date=m0 - timedelta(days=WINDOW_DAYS + 30),
        end_date=m0 - timedelta(days=1),
    )
    if not files:
        raise FileNotFoundError(f"No raw MODIS GeoTIFFs found for window ending {m0 - timedelta(days=1)}.")

    stats_path = output_root / "baseline_stats" / f"weekly_stats_{BASELINE_START_YEAR}_{BASELINE_END_YEAR}.nc"
    model_path = output_root / "baseline_stats" / "uncertainty_model.pkl"
    with model_path.open("rb") as f:
        model_bundle = pickle.load(f)

    grid = get_reference_grid(files[0]["path"])
    land_mask = build_kenya_land_mask(grid, counties_path)
    base_stats = load_baseline_stats(stats_path, land_mask, grid["lat_flipped"])
    lam = float(base_stats["lambda"])

    cube = load_raw_modis_land_cube(files, land_mask)
    file_ords = np.array([e["nominal_ord"] for e in files], dtype=np.int32)
    d0, d1, d2 = build_d2_dtd_diags(WINDOW_DAYS + 1)

    lag_ndvi, quality, target_mondays = run_nrt_single_weekend(
        m0_date=m0,
        cube=cube,
        file_ords=file_ords,
        base_stats=base_stats,
        d0=d0,
        d1=d1,
        d2=d2,
        lam=lam,
        release_lag_days=release_lag_days,
    )

    weekly_dir = output_root / "weekly"
    for k in ALL_LAGS:
        td = target_mondays[k]
        _upsert_date_slice(weekly_dir / f"ndvi_{k}" / f"{td.year}.nc", td, {"ndvi": lag_ndvi[k]}, land_mask, grid, np.float32)
        if k in NRT_LAGS:
            for qk in ("NLM", "QLM", "NWM", "QWM"):
                dt_out = np.float32 if qk == "QWM" else np.uint8
                _upsert_date_slice(weekly_dir / f"quality_{k}/{qk}" / f"{td.year}.nc", td, {qk: quality[qk]}, land_mask, grid, dt_out)
            u_ndvi = predict_lag_uncertainty(model_bundle, k, td, quality["NLM"], quality["QLM"], quality["NWM"], quality["QWM"], base_stats)
            vci_w, u_vci = compute_weekly_vci(lag_ndvi[k], td, base_stats, min_vci_range, unc_ndvi_land=u_ndvi)
            _upsert_date_slice(weekly_dir / f"uncertainty_{k}" / f"{td.year}.nc", td, {"uncertainty": u_ndvi}, land_mask, grid, np.float32)
            _upsert_date_slice(weekly_dir / f"vci1w_{k}" / f"{td.year}.nc", td, {"vci1w": vci_w}, land_mask, grid, np.float32)
            _upsert_date_slice(weekly_dir / f"vci1w_unc_{k}" / f"{td.year}.nc", td, {"vci1w_unc": u_vci}, land_mask, grid, np.float32)
        else:
            vci_ref, _ = compute_weekly_vci(lag_ndvi[k], td, base_stats, min_vci_range)
            _upsert_date_slice(weekly_dir / "vci1w_ref" / f"{td.year}.nc", td, {"vci1w": vci_ref}, land_mask, grid, np.float32)

    print(f"Live NRT update complete for upcoming Monday {m0} (targets: { {k: str(v) for k, v in target_mondays.items()} })")

    if build_monthly or (m0 == _last_monday_of_month(m0.year, m0.month)):
        build_monthly_products(output_root, [m0.year], land_mask, grid, merge_existing=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="BOKU-faithful NRT Whittaker filtering (hindcast / calibrate / predict).")
    parser.add_argument("--mode", choices=["hindcast", "calibrate", "predict"], required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--counties-path", type=Path, default=None)
    parser.add_argument("--start-year", type=int, default=2003)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--proc-date", type=str, default=None, help="YYYY-MM-DD weekend date for --mode predict")
    parser.add_argument("--release-lag-days", type=int, default=DEFAULT_RELEASE_LAG_DAYS)
    parser.add_argument("--coverage-target", type=float, default=0.68)
    parser.add_argument("--min-vci-range", type=float, default=DEFAULT_MIN_VCI_RANGE)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--build-monthly", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.mode == "hindcast":
        run_hindcast(
            raw_dir=args.raw_dir,
            output_root=args.output_root,
            counties_path=args.counties_path,
            start_year=args.start_year,
            end_year=args.end_year,
            release_lag_days=args.release_lag_days,
            batch_size=args.batch_size,
            coverage_target=args.coverage_target,
            min_vci_range=args.min_vci_range,
            overwrite=args.overwrite,
        )
    elif args.mode == "calibrate":
        run_calibrate_only(
            raw_dir=args.raw_dir,
            output_root=args.output_root,
            counties_path=args.counties_path,
            start_year=args.start_year,
            end_year=args.end_year,
            coverage_target=args.coverage_target,
            min_vci_range=args.min_vci_range,
        )
    else:
        if not args.proc_date:
            raise ValueError("--proc-date YYYY-MM-DD is required for --mode predict.")
        run_predict_live(
            raw_dir=args.raw_dir,
            output_root=args.output_root,
            proc_date=date.fromisoformat(args.proc_date),
            counties_path=args.counties_path,
            release_lag_days=args.release_lag_days,
            min_vci_range=args.min_vci_range,
            build_monthly=args.build_monthly,
        )


if __name__ == "__main__":
    main()