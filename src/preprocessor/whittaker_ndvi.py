"""
src/preprocess/whittaker_ndvi.py

BOKU-style Whittaker smoother & Near Real-Time (NRT) filter for MODIS
MOD13Q1/MYD13Q1 v061 grounded in Klisch & Atzberger (2016, Remote Sens. 8, 267),
Eilers (2003), and Atzberger & Eilers (2011).

Ingests annual Terra+Aqua GeoTIFF stacks exported from GEE with 250m-computed
quality weights (`NDVI`, `Weight`, `DayOfYear`) and writes monthly mean NDVI
NetCDF files (`ndvi_modis_kenya_YYYYMM.nc`) in MODIS integer DN scale
(-2000..10000) directly compatible with `MODISNDVIPreprocessor`.
"""

from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import solveh_banded
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve
import xarray as xr


def gee_modis_qa_to_weights(
    detailed_qa: np.ndarray,
    summary_qa: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Fallback bitmask decoder if raw DetailedQA is passed instead of precomputed
    250m `Weight` bands (Klisch & Atzberger, 2016, Table 1; GEE v061 Bits 2-5).
    """
    valid_qa = np.isfinite(detailed_qa) & (detailed_qa >= 0)
    qa = np.where(valid_qa, detailed_qa, 65535).astype(np.uint16)

    vi_usefulness = (qa >> 2) & 0b1111
    aerosol = (qa >> 6) & 0b11
    adj_cloud = (qa >> 8) & 0b1
    mixed_cloud = (qa >> 10) & 0b1
    land_water = (qa >> 11) & 0b111
    snow_ice = (qa >> 14) & 0b1
    shadow = (qa >> 15) & 0b1

    w = np.zeros(qa.shape, dtype=np.float64)
    w[vi_usefulness <= 3] = 1.0
    w[vi_usefulness == 4] = 0.8
    w[vi_usefulness == 5] = 0.6
    w[vi_usefulness == 6] = 0.4
    w[vi_usefulness == 7] = 0.2

    bad_flags = (
        (~valid_qa)
        | (aerosol == 3)
        | (adj_cloud == 1)
        | (mixed_cloud == 1)
        | (land_water != 1)
        | (snow_ice == 1)
        | (shadow == 1)
    )
    if summary_qa is not None:
        bad_flags = (
            bad_flags
            | (~np.isfinite(summary_qa))
            | (summary_qa >= 2)
            | (summary_qa < 0)
        )

    w[bad_flags] = 0.0
    return w


def build_dtd_matrix(n: int, d: int = 2) -> sparse.csc_matrix:
    """Build sparse d-th order finite-difference penalty matrix D_d^T @ D_d."""
    D = sparse.eye(n, format="csc")
    for _ in range(d):
        D = D[1:] - D[:-1]
    return (D.T @ D).tocsc()


def build_banded_penalty(n: int, lmbd: float = 2500.0) -> np.ndarray:
    """
    Build upper-triangular pentadiagonal banded storage (3, n) of lmbd * D_2^T D_2
    for O(n) LAPACK `solveh_banded` (~12x faster than general sparse LU).
    """
    dtd = build_dtd_matrix(n, d=2)
    ab = np.zeros((3, n), dtype=np.float64)
    ab[2, :] = lmbd * dtd.diagonal(0)
    ab[1, 1:] = lmbd * dtd.diagonal(1)
    ab[0, 2:] = lmbd * dtd.diagonal(2)
    return ab


def whittaker_smooth_1d(
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    lmbd: float = 2500.0,
    d: int = 2,
    n_iter: int = 3,
    asym_factor: float = 0.2,
    dtd: Optional[sparse.csc_matrix] = None,
    ab_penalty: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Solve (W + lmbd * D_d^T D_d) z = W y with iterative upper-envelope
    adjustment (Atzberger & Eilers, 2011; Klisch & Atzberger, 2016).
    """
    n = len(y)
    valid = np.isfinite(y)
    if weights is None:
        w0 = valid.astype(np.float64)
    else:
        w0 = np.where(valid & np.isfinite(weights), weights, 0.0).astype(np.float64)

    if np.count_nonzero(w0 > 0) <= d:
        return np.full(n, np.nan, dtype=np.float64)

    use_banded = d == 2 and n >= 5
    if use_banded and ab_penalty is None:
        ab_penalty = build_banded_penalty(n, lmbd=lmbd)
    elif not use_banded and dtd is None:
        dtd = build_dtd_matrix(n, d=d)

    y_clean = np.where(w0 > 0, y, 0.0).astype(np.float64)
    w = w0.copy()
    z = y_clean

    for it in range(max(1, n_iter)):
        if use_banded:
            ab = ab_penalty.copy()
            ab[2, :] += w
            z = solveh_banded(ab, w * y_clean, lower=False, check_finite=False)
        else:
            W = sparse.diags(w, format="csc")
            z = spsolve(W + lmbd * dtd, w * y_clean)

        # Asymmetric upper-envelope weighting: down-weight observations depressed
        # below the initial curve by undetected sub-pixel cloud/haze
        if it < n_iter - 1:
            below = (w0 > 0) & (y_clean < z)
            w = np.where(below, w0 * asym_factor, w0)

    return np.clip(z, -0.2, 1.0)


def build_daily_climatology_bounds(
    daily_train: np.ndarray,
    daily_index: pd.DatetimeIndex,
    buffer: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute DOY (1..366) median, lower envelope, and upper envelope from the
    offline-smoothed training archive (2002-2019) to constrain NRT
    right-edge extrapolation (Klisch & Atzberger, 2016, Section 2.2.3 & Fig. 3).
    """
    _, n_lat, n_lon = daily_train.shape
    doy = daily_index.dayofyear.values
    clim_med = np.full((366, n_lat, n_lon), np.nan, dtype=np.float32)
    clim_low = np.full((366, n_lat, n_lon), np.nan, dtype=np.float32)
    clim_high = np.full((366, n_lat, n_lon), np.nan, dtype=np.float32)

    for d_idx in range(1, 367):
        mask = doy == d_idx
        if not mask.any():
            continue
        sub = daily_train[mask]
        clim_med[d_idx - 1] = np.nanmedian(sub, axis=0)
        clim_low[d_idx - 1] = np.nanmin(sub, axis=0) - buffer
        clim_high[d_idx - 1] = np.nanmax(sub, axis=0) + buffer

    return clim_med, np.clip(clim_low, -0.2, 1.0), np.clip(clim_high, -0.2, 1.0)


def nrt_filter_1d_window(
    y_win: np.ndarray,
    w_win: np.ndarray,
    doy_win: np.ndarray,
    clim_med_pix: np.ndarray,
    clim_low_pix: np.ndarray,
    clim_high_pix: np.ndarray,
    lmbd: float = 2500.0,
    min_valid_obs: int = 10,
    ab_penalty: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Causal Near Real-Time (NRT) Whittaker filter over a trailing 175-day window
    (Klisch & Atzberger, 2016, Section 2.2.3 & Fig. 3).
    """
    n_valid = int(np.count_nonzero((w_win > 0) & np.isfinite(y_win)))
    doy_idx = np.clip(doy_win - 1, 0, 365)

    if n_valid < min_valid_obs:
        return clim_med_pix[doy_idx].astype(np.float64)

    z = whittaker_smooth_1d(
        y_win,
        weights=w_win,
        lmbd=lmbd,
        d=2,
        n_iter=2,
        asym_factor=0.2,
        ab_penalty=ab_penalty,
    )
    if not np.isfinite(z).any():
        return clim_med_pix[doy_idx].astype(np.float64)

    # Constrain right-edge extrapolation (trailing 35 days) using offline DOY bounds
    tail = slice(-35, None)
    z[tail] = np.clip(z[tail], clim_low_pix[doy_idx[tail]], clim_high_pix[doy_idx[tail]])
    return z


def parse_gee_annual_stacks(
    gee_folder: Path,
    start_year: int = 2002,
    end_year: int = 2025,
) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, xr.DataArray]:
    """
    Load annual GEE GeoTIFF stacks (`modis_terra_aqua_qa_doy_YYYY.tif`)
    exported with 250m-evaluated quality weights (`*_NDVI`, `*_Weight`, `*_DayOfYear`).
    """
    import rioxarray

    tif_files = sorted(gee_folder.glob("modis_terra_aqua_qa_doy_*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"No annual GEE GeoTIFF stacks found in {gee_folder}")

    daily_index = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    n_days = len(daily_index)
    day_to_idx = pd.Series(np.arange(n_days), index=daily_index)

    template_da = None
    y_daily = None
    w_daily = None

    for tif_path in tif_files:
        yr_match = re.search(r"(\d{4})\.tif$", tif_path.name)
        if not yr_match:
            continue
        file_year = int(yr_match.group(1))
        if file_year < start_year or file_year > end_year:
            continue

        print(f"Reading {tif_path.name}...")
        da = rioxarray.open_rasterio(tif_path)
        if template_da is None:
            template_da = da.isel(band=0, drop=True).copy()
            n_y, n_x = template_da.shape
            y_daily = np.full((n_days, n_y, n_x), np.nan, dtype=np.float32)
            w_daily = np.zeros((n_days, n_y, n_x), dtype=np.float32)

        long_names = list(da.attrs.get("long_name", []))
        if len(long_names) != da.sizes["band"]:
            raise ValueError(
                f"Expected band names in `long_name` attribute of {tif_path.name}; "
                f"found {len(long_names)} names for {da.sizes['band']} bands."
            )

        groups: Dict[str, Dict[str, int]] = {}
        for b_idx, b_name in enumerate(long_names):
            for suffix in ("_NDVI", "_Weight", "_DetailedQA", "_SummaryQA", "_DayOfYear"):
                if str(b_name).endswith(suffix):
                    prefix = str(b_name)[: -len(suffix)]
                    groups.setdefault(prefix, {})[suffix[1:]] = b_idx
                    break

        arr_all = da.values
        da.close()

        for prefix, bmap in groups.items():
            if "NDVI" not in bmap:
                continue

            ndvi_dn = arr_all[bmap["NDVI"]].astype(np.float64)
            # Exclude -32768 nodata sentinel and out-of-range DN values
            valid_dn = (ndvi_dn >= -2000) & (ndvi_dn <= 10000)
            ndvi_float = np.where(valid_dn, ndvi_dn * 0.0001, np.nan)

            if "Weight" in bmap:
                w_raw = arr_all[bmap["Weight"]].astype(np.float64)
                weights = np.where(
                    (w_raw > 0) & (w_raw <= 1000), w_raw / 1000.0, 0.0
                )
            elif "DetailedQA" in bmap:
                det_qa = arr_all[bmap["DetailedQA"]].astype(np.float64)
                sum_qa = (
                    arr_all[bmap["SummaryQA"]].astype(np.float64)
                    if "SummaryQA" in bmap
                    else None
                )
                weights = gee_modis_qa_to_weights(det_qa, sum_qa)
            else:
                weights = valid_dn.astype(np.float64)

            weights[~valid_dn] = 0.0

            doy_arr = (
                arr_all[bmap["DayOfYear"]].astype(np.float64)
                if "DayOfYear" in bmap
                else None
            )

            dt_match = re.search(r"(\d{4})_(\d{2})_(\d{2})", prefix)
            nom_dt = (
                pd.Timestamp(
                    year=int(dt_match.group(1)),
                    month=int(dt_match.group(2)),
                    day=int(dt_match.group(3)),
                )
                if dt_match
                else pd.Timestamp(year=file_year, month=1, day=1)
            )
            nom_doy = int(nom_dt.dayofyear)

            if doy_arr is not None:
                doy_int = np.where(
                    np.isfinite(doy_arr) & (doy_arr >= 1) & (doy_arr <= 366),
                    doy_arr.astype(np.int32),
                    nom_doy,
                )
            else:
                doy_int = np.full(ndvi_float.shape, nom_doy, dtype=np.int32)

            for unique_doy in np.unique(doy_int):
                dt = pd.Timestamp(year=file_year, month=1, day=1) + pd.Timedelta(
                    days=int(unique_doy) - 1
                )
                if dt not in day_to_idx.index:
                    continue
                di = int(day_to_idx.loc[dt])
                sel = (doy_int == unique_doy) & (weights > 0) & np.isfinite(ndvi_float)
                better = sel & (weights >= w_daily[di])
                y_daily[di][better] = ndvi_float[better].astype(np.float32)
                w_daily[di][better] = weights[better].astype(np.float32)

    return y_daily, w_daily, daily_index, template_da


def generate_smoothed_monthly_netcdfs(
    gee_folder: Path,
    raw_modis_out_dir: Path,
    start_year: int = 2002,
    end_year: int = 2025,
    train_end_year: int = 2019,
    val_end_year: int = 2022,
    mode: str = "causal_nrt",
    lmbd_daily: float = 2500.0,
) -> List[Path]:
    """
    Run BOKU Whittaker smoothing and write monthly mean NDVI NetCDF files
    (`ndvi_modis_kenya_YYYYMM.nc`) in MODIS integer DN scale (-2000..10000)
    ready for `MODISNDVIPreprocessor`.
    """
    raw_modis_out_dir.mkdir(parents=True, exist_ok=True)
    y_daily, w_daily, daily_index, template_da = parse_gee_annual_stacks(
        gee_folder, start_year=start_year, end_year=end_year
    )
    n_days, n_y, n_x = y_daily.shape
    z_daily = np.full((n_days, n_y, n_x), np.nan, dtype=np.float32)

    tr_mask = daily_index.year <= train_end_year
    tr_idx = np.where(tr_mask)[0]
    ab_tr = build_banded_penalty(len(tr_idx), lmbd=lmbd_daily)

    valid_land_pixels = np.argwhere(np.count_nonzero(w_daily[tr_idx] > 0, axis=0) > 3)
    print(f"Smoothing {len(valid_land_pixels):,} terrestrial pixels (mode='{mode}')...")

    # Step 1: Offline smoothing on 2002-2019 training period
    for r, c in valid_land_pixels:
        z_tr = whittaker_smooth_1d(
            y_daily[tr_idx, r, c],
            weights=w_daily[tr_idx, r, c],
            lmbd=lmbd_daily,
            d=2,
            n_iter=3,
            asym_factor=0.2,
            ab_penalty=ab_tr,
        )
        z_daily[tr_idx, r, c] = z_tr.astype(np.float32)

    # Step 2: Validation (2020-2022) & Test (2023-2025)
    if mode == "split_offline":
        for split_mask in [
            (daily_index.year > train_end_year) & (daily_index.year <= val_end_year),
            daily_index.year > val_end_year,
        ]:
            s_idx = np.where(split_mask)[0]
            if len(s_idx) == 0:
                continue
            ab_s = build_banded_penalty(len(s_idx), lmbd=lmbd_daily)
            for r, c in valid_land_pixels:
                z_s = whittaker_smooth_1d(
                    y_daily[s_idx, r, c],
                    weights=w_daily[s_idx, r, c],
                    lmbd=lmbd_daily,
                    d=2,
                    n_iter=3,
                    asym_factor=0.2,
                    ab_penalty=ab_s,
                )
                z_daily[s_idx, r, c] = z_s.astype(np.float32)

    elif mode == "causal_nrt":
        clim_med, clim_low, clim_high = build_daily_climatology_bounds(
            z_daily[tr_idx], daily_index[tr_idx], buffer=0.05
        )
        win_len = 175
        ab_win = build_banded_penalty(win_len, lmbd=lmbd_daily)
        doy_all = daily_index.dayofyear.values

        post_months = pd.period_range(
            f"{train_end_year + 1}-01", f"{end_year}-12", freq="M"
        )
        for per in post_months:
            m_start = per.to_timestamp(how="start")
            m_end = per.to_timestamp(how="end").normalize()
            end_i = int(np.where(daily_index == m_end)[0][0])
            start_i = max(0, end_i - win_len + 1)
            cur_len = end_i - start_i + 1
            ab_cur = (
                ab_win
                if cur_len == win_len
                else build_banded_penalty(cur_len, lmbd=lmbd_daily)
            )

            m_days_rel = np.where(
                (daily_index[start_i : end_i + 1] >= m_start)
                & (daily_index[start_i : end_i + 1] <= m_end)
            )[0]

            for r, c in valid_land_pixels:
                z_win = nrt_filter_1d_window(
                    y_win=y_daily[start_i : end_i + 1, r, c],
                    w_win=w_daily[start_i : end_i + 1, r, c],
                    doy_win=doy_all[start_i : end_i + 1],
                    clim_med_pix=clim_med[:, r, c],
                    clim_low_pix=clim_low[:, r, c],
                    clim_high_pix=clim_high[:, r, c],
                    lmbd=lmbd_daily,
                    min_valid_obs=10,
                    ab_penalty=ab_cur,
                )
                z_daily[start_i + m_days_rel, r, c] = z_win[m_days_rel].astype(np.float32)
    else:
        raise ValueError(f"Unknown mode '{mode}'. Choose 'causal_nrt' or 'split_offline'.")

    # Step 3: Aggregate daily smoothed NDVI into monthly means & scale to MODIS DN (*10000)
    written_paths: List[Path] = []
    all_months = pd.period_range(f"{start_year}-01", f"{end_year}-12", freq="M")
    y_coords = template_da.coords["y"].values
    x_coords = template_da.coords["x"].values
    crs_wkt = template_da.rio.crs.to_wkt() if template_da.rio.crs is not None else None

    for per in all_months:
        m_mask = (daily_index.year == per.year) & (daily_index.month == per.month)
        month_mean_float = np.nanmean(z_daily[m_mask], axis=0)
        month_dn = np.where(
            np.isfinite(month_mean_float),
            np.round(month_mean_float * 10000.0),
            np.nan,
        ).astype(np.float32)

        da_out = xr.DataArray(
            month_dn[np.newaxis, :, :],
            coords={"band": [1], "y": y_coords, "x": x_coords},
            dims=("band", "y", "x"),
            name="ndvi",
        )
        ds_out = da_out.to_dataset(name="ndvi")
        ds_out.attrs["time_period"] = f"{per.year:04d}-{per.month:02d}"
        ds_out.attrs["whittaker_mode"] = mode
        if crs_wkt:
            ds_out = ds_out.rio.write_crs(crs_wkt)

        out_file = raw_modis_out_dir / f"ndvi_modis_kenya_{per.year:04d}{per.month:02d}.nc"
        ds_out.to_netcdf(
            out_file,
            encoding={
                "ndvi": {
                    "dtype": "float32",
                    "zlib": True,
                    "complevel": 4,
                    "_FillValue": np.float32(np.nan),
                }
            },
        )
        written_paths.append(out_file)

    print(f"Wrote {len(written_paths)} smoothed monthly DN NetCDFs to {raw_modis_out_dir}")
    return written_paths