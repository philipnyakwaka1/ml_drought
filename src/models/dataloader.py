"""
src/models/dataloader.py

PyTorch DataLoader with month one-hot encoding, configurable teleconnection
selection (e.g., DMI-only, Niño 3.4-only, both, or none), flexible dynamic and
static predictor subsetting for ablation studies, strict vegetation-index
mutual exclusion, optional NDMA drought-stratified sampling (`stratified_oversample`
with replacement or `stratified_undersample` without replacement), and safe file handling.
"""

from dataclasses import dataclass
import fnmatch
from pathlib import Path
import pickle
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler
import xarray as xr


DYNAMIC_VAR_ALIASES: Dict[str, List[str]] = {
    "vci3m": ["modis_VCI3M"],
    "modis_vci3m": ["modis_VCI3M"],
    "vci1m": ["modis_VCI"],
    "vci": ["modis_VCI"],
    "modis_vci": ["modis_VCI"],
    "ndvi": ["ndvi"],
    "precipitation": ["chirps", "precipitation"],
    "precip": ["chirps", "precipitation"],
    "chirps": ["chirps"],
    "lst": ["lst_day"],
    "lst_day": ["lst_day"],
    "pet": ["potential_evaporation", "pev"],
    "potential_evaporation": ["potential_evaporation", "pev"],
    "pev": ["potential_evaporation", "pev"],
    "evaporation": ["total_evaporation", "e"],
    "soil_moisture": ["*soil_water*", "swvl*"],
}

STATIC_VAR_ALIASES: Dict[str, List[str]] = {
    "srtm": ["elevation", "slope", "aspect", "curvature", "srtm", "dem", "*srtm*", "*dem*"],
    "dem": ["elevation", "slope", "aspect", "srtm", "dem", "*dem*"],
    "terrain": ["elevation", "slope", "aspect", "curvature", "*srtm*"],
    "pixel_means": ["*_pixel_mean"],
    "climatology": ["*_pixel_mean", "*_global_mean"],
    "soil": ["*soil*", "*clay*", "*sand*", "*silt*", "*soc*", "*bdod*", "*cec*", "*phh2o*"],
    "soilgrids": ["*soil*", "*clay*", "*sand*", "*silt*", "*soc*", "*bdod*", "*cec*", "*phh2o*"],
}

DYNAMIC_DISPLAY_NAMES: Dict[str, str] = {
    "modis_VCI3M": "VCI3M",
    "modis_VCI": "VCI1M",
    "ndvi": "NDVI",
    "chirps": "Precipitation",
    "precipitation": "Precipitation",
    "lst_day": "Daytime LST",
    "lst_night": "Nighttime LST",
    "total_evaporation": "Evaporation",
    "e": "Evaporation",
    "potential_evaporation": "Potential Evaporation",
    "pev": "Potential Evaporation",
    "volumetric_soil_water_layer_1": "Soil Moisture L1",
    "swvl1": "Soil Moisture L1",
    "volumetric_soil_water_layer_2": "Soil Moisture L2",
    "swvl2": "Soil Moisture L2",
    "volumetric_soil_water_layer_3": "Soil Moisture L3",
    "swvl3": "Soil Moisture L3",
    "volumetric_soil_water_layer_4": "Soil Moisture L4",
    "swvl4": "Soil Moisture L4",
}

TELECONN_DISPLAY_NAMES: Dict[str, str] = {
    "nino34": "Niño 3.4",
    "dmi": "DMI",
}


def resolve_selected_variables(
    available: List[str],
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    aliases: Optional[Dict[str, List[str]]] = None,
    source_map: Optional[Dict[str, str]] = None,
    kind: str = "variable",
) -> List[str]:
    """
    Filter `available` variable names using optional `include` and `exclude`
    selectors (supporting exact names, source dataset tags, case-insensitive
    aliases, and fnmatch wildcards).
    """
    aliases = aliases or {}
    source_map = source_map or {}
    avail_lower = {v.lower(): v for v in available}

    def _expand(patterns: Sequence[str], strict: bool) -> List[str]:
        matched: List[str] = []
        for pat in patterns:
            pat_clean = str(pat).strip()
            pat_low = pat_clean.lower()
            hits: List[str] = []

            if pat_clean in available:
                hits = [pat_clean]
            elif pat_low in avail_lower:
                hits = [avail_lower[pat_low]]
            elif any(source_map.get(v, "").lower() == pat_low for v in available):
                hits = [v for v in available if source_map.get(v, "").lower() == pat_low]
            elif pat_low in aliases:
                alias_pats = aliases[pat_low]
                hits = [
                    v
                    for v in available
                    if any(
                        v == ap
                        or v.lower() == ap.lower()
                        or fnmatch.fnmatch(v.lower(), ap.lower())
                        for ap in alias_pats
                    )
                ]
            elif any(ch in pat_clean for ch in ("*", "?", "[")):
                hits = [
                    v
                    for v in available
                    if fnmatch.fnmatch(v, pat_clean)
                    or fnmatch.fnmatch(v.lower(), pat_low)
                ]

            if not hits and strict:
                raise ValueError(
                    f"Requested {kind} '{pat_clean}' not found in available {kind}s: {available}"
                )
            for h in hits:
                if h not in matched:
                    matched.append(h)
        return matched

    if include is not None:
        selected = _expand(include, strict=True)
    else:
        selected = list(available)

    if exclude is not None:
        drop_set = set(_expand(exclude, strict=False))
        selected = [v for v in selected if v not in drop_set]

    return selected


def normalize_teleconnection_vars(
    use_teleconnections: bool = False,
    teleconnection_vars: Optional[Sequence[str]] = None,
) -> List[str]:
    """Resolve active teleconnection keys (e.g., ['dmi'], ['nino34', 'dmi'], or [])."""
    alias_map = {
        "nino": "nino34",
        "nino34": "nino34",
        "nino3.4": "nino34",
        "niño34": "nino34",
        "niño 3.4": "nino34",
        "dmi": "dmi",
        "iod": "dmi",
    }
    if teleconnection_vars is not None:
        resolved: List[str] = []
        for item in teleconnection_vars:
            key = alias_map.get(str(item).strip().lower(), str(item).strip().lower())
            if key and key not in resolved:
                resolved.append(key)
        return resolved

    if use_teleconnections:
        return ["nino34", "dmi"]
    return []


@dataclass
class EALSTMTrainData:
    historical: Union[np.ndarray, torch.Tensor]  # (N, seq_len, dynamic_dim)
    static: Union[np.ndarray, torch.Tensor]  # (N, static_dim)
    pred_months: Union[np.ndarray, torch.Tensor]  # (N,) month integers
    latlons: Union[np.ndarray, torch.Tensor]  # (N, 2)
    y: Optional[Union[np.ndarray, torch.Tensor]] = None  # (N, 1)

    def to_device(self, device: torch.device) -> "EALSTMTrainData":
        def _cvt(t):
            if t is None:
                return None
            if isinstance(t, np.ndarray):
                return torch.from_numpy(t).float().to(device)
            return t.float().to(device)

        return EALSTMTrainData(
            historical=_cvt(self.historical),
            static=_cvt(self.static),
            pred_months=_cvt(self.pred_months),
            latlons=_cvt(self.latlons),
            y=_cvt(self.y) if self.y is not None else None,
        )


def load_teleconnection_series(
    csv_path: Union[str, Path],
    name: str,
    ref_start: str = "2002-01",
    ref_end: str = "2019-12",
    normalize: bool = True,
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    Loads a monthly NOAA PSL teleconnection CSV (Niño 3.4 or DMI),
    masks sentinel missing values (<= -50 or >= 50, such as -99.99 / -9999),
    and optionally standardizes using strictly the training reference period.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Teleconnection CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    dates = pd.to_datetime(df.iloc[:, 0].astype(str).str.strip(), errors="coerce")
    vals = pd.to_numeric(df.iloc[:, 1], errors="coerce").astype(np.float64)

    vals = vals.where((vals > -50.0) & (vals < 50.0), np.nan)

    periods = dates.dt.to_period("M")
    series = pd.Series(vals.to_numpy(), index=periods, name=name).dropna()
    series = series[~series.index.duplicated(keep="last")].sort_index()

    ref_slice = series.loc[pd.Period(ref_start, "M") : pd.Period(ref_end, "M")]
    mean_val = float(ref_slice.mean())
    std_val = float(ref_slice.std())
    if std_val == 0.0 or np.isnan(std_val):
        std_val = 1.0

    if normalize:
        series = (series - mean_val) / std_val

    return series, {"mean": mean_val, "std": std_val}


class EALSTMDataLoader:
    VALID_SAMPLING_STRATEGIES = (
        "none",
        "stratified_oversample",
        "stratified_undersample",
    )

    def __init__(
        self,
        data_path: Union[str, Path] = Path("data"),
        mode: str = "train",
        experiment: str = "one_month_forecast_VCI3M",
        batch_size: int = 256,
        shuffle: bool = True,
        normalize: bool = True,
        monthly_aggs: bool = True,
        pred_months: Optional[List[int]] = None,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        use_static: bool = True,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
        dummy_static_ones: bool = False,
        use_teleconnections: bool = False,
        teleconnection_vars: Optional[Sequence[str]] = None,
        nino_path: Optional[Union[str, Path]] = None,
        dmi_path: Optional[Union[str, Path]] = None,
        teleconnection_paths: Optional[Dict[str, Union[str, Path]]] = None,
        teleconn_ref_period: Tuple[str, str] = ("2002-01", "2019-12"),
        sampling_strategy: str = "none",
        sampling_power: float = 0.5,
        majority_cap_ratio: float = 1.2,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.data_path = Path(data_path)
        self.mode = mode
        self.experiment = experiment
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.monthly_aggs = monthly_aggs
        self.include_dynamic_vars = (
            list(include_dynamic_vars) if include_dynamic_vars is not None else None
        )
        self.exclude_dynamic_vars = (
            list(exclude_dynamic_vars) if exclude_dynamic_vars is not None else None
        )
        self.use_static = use_static
        self.include_static_vars = (
            list(include_static_vars) if include_static_vars is not None else None
        )
        self.exclude_static_vars = (
            list(exclude_static_vars) if exclude_static_vars is not None else None
        )
        self.dummy_static_ones = dummy_static_ones

        strat = str(sampling_strategy or "none").strip().lower()
        if strat not in self.VALID_SAMPLING_STRATEGIES:
            raise ValueError(
                f"Invalid sampling_strategy '{sampling_strategy}'. "
                f"Choose from {self.VALID_SAMPLING_STRATEGIES}."
            )
        # Never resample validation or test holdout sets
        self.sampling_strategy: str = strat if mode == "train" else "none"
        self.sampling_power: float = float(sampling_power)
        self.majority_cap_ratio: float = float(majority_cap_ratio)
        self._pooled_cache: Optional[Dict[str, torch.Tensor]] = None

        self.teleconnection_vars: List[str] = normalize_teleconnection_vars(
            use_teleconnections=use_teleconnections,
            teleconnection_vars=teleconnection_vars,
        )
        self.use_teleconnections: bool = len(self.teleconnection_vars) > 0
        self.device = torch.device(device)

        self.features_dir = self.data_path / "features" / experiment / mode
        assert self.features_dir.exists(), (
            f"Features directory does not exist: {self.features_dir}"
        )

        self.data_folders = sorted([
            f
            for f in self.features_dir.iterdir()
            if (f / "x.nc").exists() and (f / "y.nc").exists()
        ])
        assert len(self.data_folders) > 0, (
            f"No (x.nc, y.nc) sample folders found in {self.features_dir}"
        )

        if pred_months is not None:
            self.data_folders = [
                f
                for f in self.data_folders
                if int(f.name.split("_")[1]) in pred_months
            ]

        self.normalize = normalize
        self.dynamic_norm: Dict[str, Dict[str, float]] = {}
        self.static_norm: Dict[str, Dict[str, float]] = {}

        if normalize:
            with (
                self.data_path / f"features/{experiment}/normalizing_dict.pkl"
            ).open("rb") as f:
                self.dynamic_norm = pickle.load(f)

            static_norm_path = (
                self.data_path / "features/static/normalizing_dict.pkl"
            )
            if static_norm_path.exists():
                with static_norm_path.open("rb") as f:
                    self.static_norm = pickle.load(f)

        self.teleconn_series: Dict[str, pd.Series] = {}
        if self.use_teleconnections:
            default_paths: Dict[str, Path] = {
                "nino34": Path(nino_path)
                if nino_path is not None
                else self.data_path / "raw/nino/nino34.long.anom.csv",
                "dmi": Path(dmi_path)
                if dmi_path is not None
                else self.data_path / "raw/dmi/dmi.had.long.csv",
            }
            if teleconnection_paths:
                for k, p in teleconnection_paths.items():
                    default_paths[k.strip().lower()] = Path(p)

            for key in self.teleconnection_vars:
                if key not in default_paths:
                    raise ValueError(
                        f"No CSV path configured for teleconnection '{key}'. "
                        f"Provide it via `teleconnection_paths={{'{key}': Path(...)}}`."
                    )
                series, stats = load_teleconnection_series(
                    default_paths[key],
                    name=key,
                    ref_start=teleconn_ref_period[0],
                    ref_end=teleconn_ref_period[1],
                    normalize=self.normalize,
                )
                self.teleconn_series[key] = series
                self.dynamic_norm[key] = stats

        self.nino_series: Optional[pd.Series] = self.teleconn_series.get("nino34")
        self.dmi_series: Optional[pd.Series] = self.teleconn_series.get("dmi")

        with xr.open_dataset(self.data_folders[0] / "x.nc") as sample_x, xr.open_dataset(
            self.data_folders[0] / "y.nc"
        ) as sample_y:
            raw_dyn = [v for v in sample_x.data_vars if v != "spatial_ref"]
            dyn_source_map = {
                str(v): str(sample_x[v].attrs.get("source_dataset", ""))
                for v in raw_dyn
            }
            y_var = list(sample_y.data_vars)[0]

        self.target_variable = y_var
        competing_vi = self._competing_vegetation_indices(y_var)
        combined_dyn_exclude = list(self.exclude_dynamic_vars or [])
        for vi in competing_vi:
            if vi not in combined_dyn_exclude:
                combined_dyn_exclude.append(vi)

        self.active_dynamic_vars: List[str] = resolve_selected_variables(
            available=raw_dyn,
            include=self.include_dynamic_vars,
            exclude=combined_dyn_exclude,
            aliases=DYNAMIC_VAR_ALIASES,
            source_map=dyn_source_map,
            kind="dynamic predictor",
        )
        if not self.active_dynamic_vars:
            raise ValueError(
                f"All dynamic predictors were excluded (available: {raw_dyn}). "
                "At least one dynamic predictor is required."
            )

        self.static_ds: Optional[xr.Dataset] = None
        self.active_static_vars: List[str] = []
        static_file = self.data_path / "features/static/data.nc"

        if self.use_static and static_file.exists():
            with xr.open_dataset(static_file) as s_ds:
                avail_static = [v for v in s_ds.data_vars if v != "spatial_ref"]
                static_source_map = {
                    str(v): str(s_ds[v].attrs.get("source_dataset", ""))
                    for v in avail_static
                }
                self.active_static_vars = resolve_selected_variables(
                    available=avail_static,
                    include=self.include_static_vars,
                    exclude=self.exclude_static_vars,
                    aliases=STATIC_VAR_ALIASES,
                    source_map=static_source_map,
                    kind="static feature",
                )
                if self.active_static_vars:
                    self.static_ds = s_ds[self.active_static_vars].load()
                else:
                    self.use_static = False
        elif not self.use_static:
            self.active_static_vars = []

    @staticmethod
    def _competing_vegetation_indices(target_var: str) -> List[str]:
        t_low = target_var.lower().strip()
        if t_low == "modis_vci3m":
            return ["modis_VCI", "ndvi"]
        if t_low == "modis_vci":
            return ["modis_VCI3M", "ndvi"]
        if t_low == "ndvi":
            return ["modis_VCI3M", "modis_VCI"]
        return []

    def get_dynamic_feature_names(
        self, include_month_onehot: bool = True
    ) -> Tuple[List[str], np.ndarray]:
        """
        Return the exact ordered channel names for `data.historical` along with
        a boolean mask indicating month-of-year one-hot channels.
        """
        names: List[str] = []
        is_month: List[bool] = []

        for v in self.active_dynamic_vars:
            label = DYNAMIC_DISPLAY_NAMES.get(v, v)
            names.append(label)
            is_month.append(False)
            if self.monthly_aggs:
                names.append(f"Spatial Mean {label}")
                is_month.append(False)

        for key in self.teleconnection_vars:
            names.append(TELECONN_DISPLAY_NAMES.get(key, key.upper()))
            is_month.append(False)

        if include_month_onehot:
            for m in range(1, 12):
                names.append(f"Month {m}")
                is_month.append(True)

        return names, np.array(is_month, dtype=bool)

    def __len__(self) -> int:
        return len(self.data_folders)

    def _extract_pairs(self, folder: Path) -> EALSTMTrainData:
        with xr.open_dataset(folder / "x.nc") as x_ds, xr.open_dataset(folder / "y.nc") as y_ds:
            y_var = list(y_ds.data_vars)[0]
            target_month = int(folder.name.split("_")[1])

            lats = x_ds.lat.values
            lons = x_ds.lon.values
            n_lat, n_lon = len(lats), len(lons)

            dyn_list = []
            for v in self.active_dynamic_vars:
                da = x_ds[v].values
                if self.normalize and v in self.dynamic_norm:
                    da = (
                        da - self.dynamic_norm[v]["mean"]
                    ) / self.dynamic_norm[v]["std"]
                dyn_list.append(da)

                if self.monthly_aggs:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)
                        sp_mean = np.nanmean(da, axis=(1, 2), keepdims=True)
                    sp_broadcast = np.broadcast_to(sp_mean, da.shape)
                    dyn_list.append(sp_broadcast)

            dyn_arr = np.stack(dyn_list, axis=-1)

            if self.use_teleconnections:
                seq_periods = pd.DatetimeIndex(x_ds.time.values).to_period("M")
                tele_cols = []
                for key in self.teleconnection_vars:
                    vals = (
                        self.teleconn_series[key]
                        .reindex(seq_periods)
                        .to_numpy(dtype=np.float32)
                    )
                    if np.isnan(vals).any():
                        raise ValueError(
                            f"Missing '{key}' values for lookback months {list(seq_periods)} "
                            f"in folder {folder.name}."
                        )
                    tele_cols.append(vals)

                tele_vec = np.stack(tele_cols, axis=-1)  # (T, K)
                tele_grid = np.broadcast_to(
                    tele_vec[:, np.newaxis, np.newaxis, :],
                    (len(seq_periods), n_lat, n_lon, tele_vec.shape[-1]),
                )
                dyn_arr = np.concatenate([dyn_arr, tele_grid], axis=-1)

            months = x_ds.time.dt.month.values
            month_oh = np.eye(12, dtype=np.float32)[months - 1][:, :11]
            month_oh_grid = np.broadcast_to(
                month_oh[:, np.newaxis, np.newaxis, :],
                (len(months), n_lat, n_lon, month_oh.shape[-1]),
            )
            dyn_arr = np.concatenate([dyn_arr, month_oh_grid], axis=-1)

            time_len, _, _, n_feats = dyn_arr.shape
            dyn_flat = dyn_arr.transpose(1, 2, 0, 3).reshape(
                n_lat * n_lon, time_len, n_feats
            )

            lon_grid, lat_grid = np.meshgrid(lons, lats)
            latlon_flat = np.stack(
                [lat_grid.flatten(), lon_grid.flatten()], axis=-1
            )

            if self.use_static and self.static_ds is not None and self.active_static_vars:
                static_aligned = self.static_ds.sel(lat=x_ds.lat, lon=x_ds.lon)
                static_list = []
                for v in self.active_static_vars:
                    s_da = static_aligned[v].values
                    if self.normalize and v in self.static_norm:
                        s_da = (
                            s_da - self.static_norm[v]["mean"]
                        ) / self.static_norm[v]["std"]
                    static_list.append(s_da)
                static_flat = np.stack(static_list, axis=-1).reshape(
                    n_lat * n_lon, -1
                )
            elif self.dummy_static_ones:
                static_flat = np.ones((n_lat * n_lon, 1), dtype=np.float32)
            else:
                static_flat = np.zeros((n_lat * n_lon, 0), dtype=np.float32)

            y_vals = y_ds[y_var].values.squeeze()
            if self.normalize and y_var in self.dynamic_norm:
                y_vals = (
                    y_vals - self.dynamic_norm[y_var]["mean"]
                ) / self.dynamic_norm[y_var]["std"]
            y_flat = y_vals.flatten()[:, np.newaxis]

            valid = np.isfinite(y_flat.squeeze()) & np.isfinite(dyn_flat).all(
                axis=(1, 2)
            )
            if static_flat.shape[-1] > 0:
                valid = valid & np.isfinite(static_flat).all(axis=1)

            pred_months_arr = np.full(
                (n_lat * n_lon,), target_month, dtype=np.int64
            )

            return EALSTMTrainData(
                historical=dyn_flat[valid],
                static=static_flat[valid],
                pred_months=pred_months_arr[valid],
                latlons=latlon_flat[valid],
                y=y_flat[valid],
            )

    def _ensure_pooled_train_cache(self) -> Dict[str, torch.Tensor]:
        """
        Preload all valid (x_d, x_s, pred_months, y) samples into CPU tensors once
        and compute NDMA 5-tier drought class labels (0..4) for global stratified sampling.
        """
        if self._pooled_cache is not None:
            return self._pooled_cache

        if "vci" not in self.target_variable.lower():
            raise ValueError(
                f"Stratified NDMA drought sampling requires a VCI target, got '{self.target_variable}'."
            )

        xd_list, xs_list, pm_list, y_list = [], [], [], []
        for folder in self.data_folders:
            pair = self._extract_pairs(folder)
            if pair.historical.shape[0] == 0:
                continue
            xd_list.append(torch.from_numpy(pair.historical).float())
            xs_list.append(torch.from_numpy(pair.static).float())
            pm_list.append(torch.from_numpy(pair.pred_months).long())
            y_list.append(torch.from_numpy(pair.y).float())

        x_d = torch.cat(xd_list, dim=0)
        x_s = torch.cat(xs_list, dim=0)
        pred_m = torch.cat(pm_list, dim=0)
        y = torch.cat(y_list, dim=0)

        y_np = y.squeeze(-1).numpy()
        if self.normalize and self.target_variable in self.dynamic_norm:
            mean_v = float(self.dynamic_norm[self.target_variable]["mean"])
            std_v = float(self.dynamic_norm[self.target_variable]["std"])
            y_vci = y_np * std_v + mean_v
        else:
            y_vci = y_np

        cls_arr = np.full(y_vci.shape, 4, dtype=np.int64)  # >= 50: Wet
        cls_arr[y_vci < 50.0] = 3                          # 35-50: Normal
        cls_arr[y_vci < 35.0] = 2                          # 21-34: Moderate
        cls_arr[y_vci < 20.0] = 1                          # 10-20: Severe
        cls_arr[y_vci < 10.0] = 0                          # < 10 : Extreme

        counts = np.bincount(cls_arr, minlength=5)
        self._pooled_cache = {
            "x_d": x_d,
            "x_s": x_s,
            "pred_months": pred_m,
            "y": y,
            "classes": torch.from_numpy(cls_arr).long(),
            "class_counts": torch.from_numpy(counts).long(),
        }
        return self._pooled_cache

    def _get_stratified_batches(
        self,
    ) -> Iterator[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        cache = self._ensure_pooled_train_cache()
        x_d = cache["x_d"]
        x_s = cache["x_s"]
        pred_m = cache["pred_months"]
        y = cache["y"]
        cls_np = cache["classes"].numpy()
        counts = cache["class_counts"].numpy()
        n_total = len(cls_np)

        if self.sampling_strategy == "stratified_oversample":
            # Smoothed inverse-frequency weights w_c = (1 / N_c) ** sampling_power
            # replacement=True -> oversamples rare Extreme/Severe/Moderate pixels within each epoch
            inv_w = np.zeros(5, dtype=np.float64)
            nonzero = counts > 0
            inv_w[nonzero] = (1.0 / counts[nonzero]) ** self.sampling_power
            sample_w = torch.from_numpy(inv_w[cls_np]).double()
            sampler = WeightedRandomSampler(
                weights=sample_w,
                num_samples=n_total,
                replacement=True,
            )
            indices = np.fromiter(sampler, dtype=np.int64, count=n_total)

        elif self.sampling_strategy == "stratified_undersample":
            # Keep 100% of Extreme (0), Severe (1), and Moderate (2) samples once (zero duplicates),
            # and draw a fresh random subset without replacement from Normal (3) and Wet (4) each epoch.
            rng = np.random.default_rng()
            drought_indices = [np.where(cls_np == c)[0] for c in (0, 1, 2)]
            n_moderate = max(1, len(drought_indices[2]))
            maj_cap = max(n_moderate, int(round(n_moderate * self.majority_cap_ratio)))

            maj_indices = []
            for c in (3, 4):
                c_idx = np.where(cls_np == c)[0]
                if len(c_idx) > maj_cap:
                    c_idx = rng.choice(c_idx, size=maj_cap, replace=False)
                maj_indices.append(c_idx)

            indices = np.concatenate(drought_indices + maj_indices)
            if self.shuffle:
                rng.shuffle(indices)
        else:
            indices = np.arange(n_total)
            if self.shuffle:
                np.random.shuffle(indices)

        n_epoch = len(indices)
        for start in range(0, n_epoch, self.batch_size):
            end = min(start + self.batch_size, n_epoch)
            b_idx = torch.from_numpy(indices[start:end]).long()
            yield (
                x_d[b_idx].to(self.device, non_blocking=True),
                x_s[b_idx].to(self.device, non_blocking=True),
                pred_m[b_idx].to(self.device, non_blocking=True),
                y[b_idx].to(self.device, non_blocking=True),
            )

    def get_batches(
        self,
    ) -> Iterator[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        if self.sampling_strategy != "none":
            yield from self._get_stratified_batches()
            return

        folders = list(self.data_folders)
        if self.shuffle:
            np.random.shuffle(folders)

        for folder in folders:
            data = self._extract_pairs(folder).to_device(self.device)
            n_samples = data.historical.shape[0]
            if n_samples == 0:
                continue

            indices = np.arange(n_samples)
            if self.shuffle:
                np.random.shuffle(indices)

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_idx = indices[start:end]
                yield (
                    data.historical[batch_idx],
                    data.static[batch_idx],
                    data.pred_months[batch_idx],
                    data.y[batch_idx],
                )