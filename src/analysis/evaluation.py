"""
src/analysis/evaluation.py

Comprehensive holdout evaluation suite for Vanilla LSTM and BiLSTM models
trained on VCI targets (`modis_VCI` & `modis_VCI3M`).

Metrics reported (no NSE duplication — R² equals sample-mean NSE):
- RMSE : Root Mean Squared Error (%)
- R²   : Coefficient of determination relative to each subset's observed mean
         (equivalent to sample-mean Nash–Sutcliffe Efficiency; negative when
         error exceeds predicting that subset's constant mean)
- MAE  : Mean Absolute Error (%)
- EVS  : Explained Variance Score (bias-removed variance agreement)
- Bias : Mean error `mean(pred - obs)` (%)
- r    : Pearson correlation coefficient

Evaluation levels included:
1. County-Aggregated Monthly Spatial-Mean Time Series (PRIMARY — NDMA unit):
   - Per-county metrics (`county_metrics.csv`, `county_timeseries.csv`,
     `county_timeseries.png`, `county_metrics_summary.png`)
   - Summary aggregations across counties (`county_summary_metrics.csv` &
     `global_metrics.csv`):
       * County Macro Mean (Unweighted mean of individual county metrics) — PRIMARY
       * County Macro Median (robust to small-county outliers)
       * County Pixel-Weighted Mean (area-weighted mean of per-county metrics,
         no cross-county error cancellation)
       * Pooled County-Months (matches `scatter_county_mean.png`)
   - County-level scatter (`scatter_county_mean.png`) colored by county with
     both 1:1 reference line and OLS regression line
   - County-level 5-tier NDMA drought confusion matrix, per-class table, and
     binary drought contingency triggers <35 and <20
     (`county_confusion_matrix.png`, `county_ndma_class_metrics.csv`,
     `county_drought_triggers.csv`)
2. All Valid Pixel-Months (Pooled, no spatial aggregation — diagnostic):
   - Hexbin scatter plot (`scatter_obs_pred.png`) with RMSE, MAE, R², EVS
   - Pixel-level 5-tier NDMA drought confusion matrix & per-class table
     (`pixel_confusion_matrix.png`, `pixel_ndma_class_metrics.csv`)
3. Domain Spatial-Mean Monthly Time Series (secondary cross-county context):
   - `global_timeseries.png` & final row of `global_metrics.csv`
4. Explainability (cuDNN-safe SHAP GradientExplainer):
   - Full Shapley importance table (printed + `shap_dynamic_ranking.csv`),
     per-lag breakdown (`shap_dynamic_by_lag.csv`), and horizontal bar plot
     (`shap_importance_ranking.png`)
"""

from contextlib import nullcontext
from pathlib import Path
import pickle
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
import torch
import torch.nn as nn
import xarray as xr

try:
    import shap
except ImportError:
    shap = None

from src.engineer.engineer import ALLOWED_TARGETS, KENYA_COUNTY_SPLIT
from src.models.dataloader import EALSTMDataLoader, normalize_teleconnection_vars


COUNTY_AEZ_MAP: Dict[str, str] = {
    "Marsabit": "Arid",
    "Mandera": "Arid",
    "Turkana": "Arid",
    "Wajir": "Arid",
    "Garissa": "Arid",
    "Samburu": "Arid",
    "Tana River": "Arid",
    "Isiolo": "Arid",
    "Baringo": "Semi-Arid",
    "Kitui": "Semi-Arid",
    "Kwale": "Semi-Arid",
    "Kajiado": "Semi-Arid",
    "Laikipia": "Semi-Arid",
    "Kilifi": "Semi-Arid",
    "Embu": "Semi-Arid",
    "Lamu": "Semi-Arid",
    "Makueni": "Semi-Arid",
    "Meru": "Semi-Arid",
    "Narok": "Semi-Arid",
    "Nyeri": "Semi-Arid",
    "Taita Taveta": "Semi-Arid",
    "Tharaka Nithi": "Semi-Arid",
    "West Pokot": "Semi-Arid",
}

NDMA_LABELS = [
    "Extreme (<10)",
    "Severe [10–20)",
    "Moderate [20–35)",
    "Normal [35–50)",
    "Wet (>=50)",
]

_VAR_EPS = 1e-12


def classify_ndma_vci(vci: np.ndarray) -> np.ndarray:
    """Map continuous VCI values to NDMA 5-tier drought classes (0..4)."""
    classes = np.full(vci.shape, 4, dtype=np.int64)  # >= 50: Wet
    classes[vci < 50.0] = 3  # 35 to <50: Normal
    classes[vci < 35.0] = 2  # 20 to <35: Moderate
    classes[vci < 20.0] = 1  # 10 to <20: Severe
    classes[vci < 10.0] = 0  # < 10: Extreme
    return classes


def _finalize_figure(fig: plt.Figure, save_path: Path, show_plots: bool) -> None:
    """Save figure before optional inline display in Colab, then close."""
    fig.savefig(save_path, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    if show_plots:
        plt.show()
    plt.close(fig)


def compute_core_metrics(obs: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    """
    Compute RMSE, R², MAE, EVS, Bias, Pearson r, observed/predicted means,
    and valid sample count on aligned 1D arrays.
    """
    valid = np.isfinite(obs) & np.isfinite(pred)
    y = obs[valid].astype(np.float64)
    yhat = pred[valid].astype(np.float64)
    n = y.size

    if n == 0:
        return {
            "RMSE": np.nan,
            "R2": np.nan,
            "MAE": np.nan,
            "EVS": np.nan,
            "Bias": np.nan,
            "r": np.nan,
            "Obs_Mean": np.nan,
            "Pred_Mean": np.nan,
            "N": 0,
        }

    rmse = float(np.sqrt(mean_squared_error(y, yhat)))
    mae = float(mean_absolute_error(y, yhat))
    bias = float(np.mean(yhat - y))
    obs_mean = float(np.mean(y))
    pred_mean = float(np.mean(yhat))

    var_y = float(np.var(y))
    var_yhat = float(np.var(yhat))
    if n >= 2 and var_y > _VAR_EPS:
        r2 = float(r2_score(y, yhat))
        evs = float(explained_variance_score(y, yhat))
        r = float(np.corrcoef(y, yhat)[0, 1]) if var_yhat > _VAR_EPS else np.nan
    else:
        r2 = np.nan
        evs = np.nan
        r = np.nan

    return {
        "RMSE": rmse,
        "R2": r2,
        "MAE": mae,
        "EVS": evs,
        "Bias": bias,
        "r": r,
        "Obs_Mean": obs_mean,
        "Pred_Mean": pred_mean,
        "N": int(n),
    }


def compute_spatial_mean_series(
    obs_2d: np.ndarray, pred_2d: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Average valid pixel pairs per month across space (`obs_2d`, `pred_2d`: `(T, N_px)`).
    Uses identical valid masks for observed and predicted pixels in each month.
    """
    valid = np.isfinite(obs_2d) & np.isfinite(pred_2d)
    counts = valid.sum(axis=1)
    obs_sum = np.where(valid, obs_2d, 0.0).sum(axis=1)
    pred_sum = np.where(valid, pred_2d, 0.0).sum(axis=1)

    obs_ts = np.full(obs_2d.shape[0], np.nan, dtype=np.float64)
    pred_ts = np.full(pred_2d.shape[0], np.nan, dtype=np.float64)
    ok = counts > 0
    obs_ts[ok] = obs_sum[ok] / counts[ok]
    pred_ts[ok] = pred_sum[ok] / counts[ok]
    return obs_ts, pred_ts, counts


def _weighted_nanmean(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted mean ignoring non-finite values."""
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(ok):
        return float("nan")
    return float(np.sum(values[ok] * weights[ok]) / np.sum(weights[ok]))


def summarize_county_metrics(
    metrics_raw_df: pd.DataFrame,
    county_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build standardized county-level aggregate summaries from UNROUNDED
    per-county metrics (`metrics_raw_df`) and county-month pairs (`county_df`).

    Returns `(summary_df, summary_dict)`:
      - County Macro Mean (Unweighted): arithmetic mean of per-county metrics (PRIMARY)
      - County Macro Median           : median across counties (robust to outliers)
      - County Macro Std              : spread (sample std, ddof=1) across counties
      - County Pixel-Weighted Mean    : weighted by each county's pixel-months
                                        (no cross-county error cancellation)
      - Pooled County-Months          : computed over all `(county, month)` pairs together
                                        (matches `scatter_county_mean.png`)
    """
    metric_cols = ("RMSE", "R2", "MAE", "EVS", "Bias", "r")
    n_counties = int(len(metrics_raw_df))
    if n_counties == 0 or county_df.empty:
        return pd.DataFrame(), {}

    w_px = metrics_raw_df["Total_Pixel_Months"].to_numpy(dtype=np.float64)
    pooled = compute_core_metrics(
        county_df["obs"].to_numpy(dtype=np.float64),
        county_df["pred"].to_numpy(dtype=np.float64),
    )

    macro_mean = {c: float(np.nanmean(metrics_raw_df[c].to_numpy(dtype=np.float64))) for c in metric_cols}
    macro_median = {c: float(np.nanmedian(metrics_raw_df[c].to_numpy(dtype=np.float64))) for c in metric_cols}
    macro_std = {
        c: float(np.nanstd(metrics_raw_df[c].to_numpy(dtype=np.float64), ddof=1)) if n_counties >= 2 else np.nan
        for c in metric_cols
    }
    px_weighted = {
        c: _weighted_nanmean(metrics_raw_df[c].to_numpy(dtype=np.float64), w_px)
        for c in metric_cols
    }

    rows = [
        {
            "Aggregation": "County Macro Mean (Unweighted — PRIMARY)",
            **{c: round(macro_mean[c], 3) for c in metric_cols},
            "N_Units": n_counties,
        },
        {
            "Aggregation": "County Macro Median",
            **{c: round(macro_median[c], 3) for c in metric_cols},
            "N_Units": n_counties,
        },
        {
            "Aggregation": "County Macro Std (Across Counties)",
            **{c: round(macro_std[c], 3) for c in metric_cols},
            "N_Units": n_counties,
        },
        {
            "Aggregation": "County Pixel-Weighted Mean (Area-Weighted)",
            **{c: round(px_weighted[c], 3) for c in metric_cols},
            "N_Units": n_counties,
        },
        {
            "Aggregation": "Pooled County-Months (Scatter Plot)",
            **{c: round(pooled[c], 3) for c in metric_cols},
            "N_Units": pooled["N"],
        },
    ]
    summary_df = pd.DataFrame(rows)
    summary_dict = {
        "macro_mean": macro_mean,
        "macro_median": macro_median,
        "macro_std": macro_std,
        "px_weighted": px_weighted,
        "pooled": pooled,
        "n_counties": n_counties,
    }
    return summary_df, summary_dict


class DynamicSHAPWrapper(nn.Module):
    """Hold static inputs fixed so GradientExplainer attributes to dynamic inputs `x_d`."""

    def __init__(self, model: nn.Module, x_static_fixed: torch.Tensor):
        super().__init__()
        self.model = model
        self.x_static_fixed = x_static_fixed

    def forward(self, x_d: torch.Tensor) -> torch.Tensor:
        b = x_d.shape[0]
        if self.x_static_fixed.shape[1] == 0:
            x_s = self.x_static_fixed.new_empty((b, 0))
        elif b == self.x_static_fixed.shape[0]:
            x_s = self.x_static_fixed
        elif b < self.x_static_fixed.shape[0]:
            x_s = self.x_static_fixed[:b]
        else:
            reps = (b + self.x_static_fixed.shape[0] - 1) // self.x_static_fixed.shape[0]
            x_s = self.x_static_fixed.repeat(reps, 1)[:b]
        return self.model(x_d, x_s)


class ModelEvaluator:
    VALID_MODELS = ("lstm", "bilstm")

    def __init__(
        self,
        data_path: Union[str, Path] = Path("data"),
        target_variable: Optional[str] = None,
        device: str = "cpu",
        counties_path: Optional[Union[str, Path]] = None,
        county_name_col: Optional[str] = None,
        target_counties: Optional[List[str]] = None,
        experiment: str = "spatiotemporal_bilstm_VCI3M",
        feature_experiment: Optional[str] = None,
        model_type: str = "bilstm",
        forecast_horizon: Optional[int] = None,
        monthly_aggs: Optional[bool] = None,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        use_static: Optional[bool] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
        use_teleconnections: Optional[bool] = None,
        teleconnection_vars: Optional[Sequence[str]] = None,
        nino_path: Optional[Union[str, Path]] = None,
        dmi_path: Optional[Union[str, Path]] = None,
        teleconnection_paths: Optional[Dict[str, Union[str, Path]]] = None,
        teleconn_ref_period: Optional[Tuple[str, str]] = None,
        model_config: Optional[Dict[str, Any]] = None,
    ):
        self.data_path = Path(data_path)
        self.experiment = experiment
        self.model_type = model_type.lower().strip()
        if self.model_type not in self.VALID_MODELS:
            raise ValueError(
                f"Invalid model_type '{self.model_type}'. Choose from {self.VALID_MODELS}."
            )

        cfg = dict(model_config or {})
        self.feature_experiment = (
            feature_experiment or cfg.get("feature_experiment") or experiment
        )

        if forecast_horizon is not None:
            self.forecast_horizon = int(forecast_horizon)
        elif "forecast_horizon" in cfg:
            self.forecast_horizon = int(cfg["forecast_horizon"])
        else:
            m = re.search(r"(?:^|_)h(\d+)(?:_|$)", self.feature_experiment.lower())
            self.forecast_horizon = int(m.group(1)) if m else 1

        resolved_target = target_variable or cfg.get("target_variable") or "modis_VCI3M"
        if resolved_target not in ALLOWED_TARGETS:
            raise ValueError(
                f"Unsupported target_variable '{resolved_target}'. "
                f"Choose from {list(ALLOWED_TARGETS)}."
            )
        self.target_variable = resolved_target
        self.vci_short_name = "VCI3M" if self.target_variable == "modis_VCI3M" else "VCI1M"
        self.target_display = f"{self.vci_short_name} (%)"

        self.use_class_weights = bool(cfg.get("use_class_weights", False))
        self.drought_class_weights = cfg.get("drought_class_weights", [1.0, 1.0, 1.0, 1.0, 1.0])

        self.monthly_aggs: bool = (
            bool(monthly_aggs) if monthly_aggs is not None else bool(cfg.get("monthly_aggs", True))
        )
        self.include_dynamic_vars = (
            list(include_dynamic_vars)
            if include_dynamic_vars is not None
            else cfg.get("include_dynamic_vars")
        )
        self.exclude_dynamic_vars = (
            list(exclude_dynamic_vars)
            if exclude_dynamic_vars is not None
            else cfg.get("exclude_dynamic_vars")
        )

        self.use_static: bool = (
            bool(use_static) if use_static is not None else bool(cfg.get("use_static", True))
        )
        self.include_static_vars = (
            list(include_static_vars)
            if include_static_vars is not None
            else cfg.get("include_static_vars")
        )
        self.exclude_static_vars = (
            list(exclude_static_vars)
            if exclude_static_vars is not None
            else cfg.get("exclude_static_vars")
        )

        resolved_tele_vars = (
            teleconnection_vars
            if teleconnection_vars is not None
            else cfg.get("teleconnection_vars")
        )
        resolved_use_tele = (
            use_teleconnections
            if use_teleconnections is not None
            else bool(cfg.get("use_teleconnections", False))
        )
        self.teleconnection_vars: List[str] = normalize_teleconnection_vars(
            use_teleconnections=resolved_use_tele,
            teleconnection_vars=resolved_tele_vars,
        )
        self.use_teleconnections: bool = len(self.teleconnection_vars) > 0

        self.nino_path = nino_path
        self.dmi_path = dmi_path
        self.teleconnection_paths = teleconnection_paths
        ref_p = teleconn_ref_period or cfg.get("teleconn_ref_period") or ("2002-01", "2019-12")
        self.teleconn_ref_period = tuple(ref_p)

        self.device = torch.device(device)
        self.counties_path = (
            Path(counties_path)
            if counties_path is not None
            else self.data_path / "boundaries/kenya_counties.gpkg"
        )
        self.county_name_col = county_name_col
        self._explicit_target_counties = (
            list(target_counties) if target_counties is not None else None
        )
        self.target_counties: List[str] = (
            list(target_counties)
            if target_counties is not None
            else list(KENYA_COUNTY_SPLIT["test"])
        )

        self.analysis_dir = (
            self.data_path / "models" / self.experiment / self.model_type / "analysis"
        )
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        self._all_counties_gdf, self._county_col = self._load_counties_gdf()

        norm_path = (
            self.data_path / "features" / self.feature_experiment / "normalizing_dict.pkl"
        )
        with norm_path.open("rb") as f:
            self.norm_dict = pickle.load(f)

    def _get_out_dir(self, split: str) -> Path:
        out_dir = self.analysis_dir if split == "test" else self.analysis_dir / split
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _build_dataloader(self, split: str, batch_size: int = 1024) -> EALSTMDataLoader:
        return EALSTMDataLoader(
            data_path=self.data_path,
            mode=split,
            experiment=self.feature_experiment,
            batch_size=batch_size,
            shuffle=False,
            monthly_aggs=self.monthly_aggs,
            include_dynamic_vars=self.include_dynamic_vars,
            exclude_dynamic_vars=self.exclude_dynamic_vars,
            use_static=self.use_static,
            include_static_vars=self.include_static_vars,
            exclude_static_vars=self.exclude_static_vars,
            dummy_static_ones=False,
            use_teleconnections=self.use_teleconnections,
            teleconnection_vars=self.teleconnection_vars,
            nino_path=self.nino_path,
            dmi_path=self.dmi_path,
            teleconnection_paths=self.teleconnection_paths,
            teleconn_ref_period=self.teleconn_ref_period,
            device=str(self.device),
        )

    def _load_counties_gdf(self) -> Tuple[Optional[gpd.GeoDataFrame], Optional[str]]:
        if self.counties_path is None or not self.counties_path.exists():
            print(f"[Warning] County boundary file not found: {self.counties_path}")
            return None, None

        gdf = gpd.read_file(self.counties_path)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)

        col = self.county_name_col
        if col is None or col not in gdf.columns:
            candidates = [
                "adm1_name",
                "ADM1_EN",
                "NAME_1",
                "COUNTY",
                "County",
                "county",
                "NAME",
                "name",
            ]
            col = next((c for c in candidates if c in gdf.columns), gdf.columns[0])
            self.county_name_col = col

        gdf[col] = gdf[col].astype(str).str.strip()
        print(f"Loaded {len(gdf)} county polygon(s) from {self.counties_path} (column: '{col}').")
        return gdf, col

    def _match_county_geometries(self, county_names: List[str]) -> Dict[str, shapely.Geometry]:
        if self._all_counties_gdf is None or self._county_col is None:
            return {}

        def _norm(s: str) -> str:
            return "".join(ch.lower() for ch in str(s) if ch.isalnum())

        lookup = {_norm(val): idx for idx, val in self._all_counties_gdf[self._county_col].items()}
        matched: Dict[str, shapely.Geometry] = {}
        for req_name in county_names:
            key = _norm(req_name)
            if key in lookup:
                matched[req_name] = self._all_counties_gdf.loc[lookup[key]].geometry
            else:
                print(
                    f"[Warning] County '{req_name}' not found in {self.counties_path.name}."
                )
        return matched

    def _denormalize_target(self, arr: np.ndarray) -> np.ndarray:
        if self.target_variable in self.norm_dict:
            mean = self.norm_dict[self.target_variable]["mean"]
            std = self.norm_dict[self.target_variable]["std"]
            return arr * std + mean
        return arr

    def evaluate_test_set(
        self,
        model: nn.Module,
        split: str = "test",
        save_predictions: bool = True,
        show_plots: bool = False,
        run_shap: bool = False,
        shap_num_samples: int = 200,
        shap_include_month_onehot: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate on `split` ('test', 'val', or 'train').
        Saves county-level macro summaries (PRIMARY — NDMA administrative unit),
        pooled county-month metrics, pooled pixel-month diagnostics, and
        domain spatial-mean TS context together in `global_metrics.csv`.
        """
        model.eval()
        out_dir = self._get_out_dir(split)
        eval_dir = self.data_path / "features" / self.feature_experiment / split
        if not eval_dir.exists():
            raise FileNotFoundError(
                f"Split directory '{split}' does not exist at {eval_dir}."
            )

        eval_folders = sorted(
            [
                f
                for f in eval_dir.iterdir()
                if (f / "x.nc").exists() and (f / "y.nc").exists()
            ],
            key=lambda p: tuple(map(int, p.name.split("_"))),
        )
        if not eval_folders:
            raise FileNotFoundError(f"No (x.nc, y.nc) folders found in {eval_dir}")

        active_counties = (
            self._explicit_target_counties
            if self._explicit_target_counties is not None
            else list(KENYA_COUNTY_SPLIT.get(split, KENYA_COUNTY_SPLIT["test"]))
        )
        county_geoms = self._match_county_geometries(active_counties)
        loader = self._build_dataloader(split=split, batch_size=1024)

        with xr.open_dataset(eval_folders[0] / "x.nc") as ref_x:
            if "forecast_horizon" in ref_x.attrs:
                self.forecast_horizon = int(ref_x.attrs["forecast_horizon"])
            lats = ref_x.lat.values
            lons = ref_x.lon.values

        n_t = len(eval_folders)
        n_lat, n_lon = len(lats), len(lons)
        lon_grid, lat_grid = np.meshgrid(lons, lats)
        flat_lons = lon_grid.flatten()
        flat_lats = lat_grid.flatten()

        county_masks_2d: Dict[str, np.ndarray] = {}
        for cname, geom in county_geoms.items():
            if hasattr(shapely, "contains_xy"):
                mask_flat = shapely.contains_xy(geom, flat_lons, flat_lats)
            else:
                pts = gpd.GeoSeries(
                    gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
                )
                mask_flat = pts.within(geom).to_numpy()
            county_masks_2d[cname] = mask_flat.reshape(n_lat, n_lon)

        obs_grid_3d = np.full((n_t, n_lat, n_lon), np.nan, dtype=np.float64)
        pred_grid_3d = np.full((n_t, n_lat, n_lon), np.nan, dtype=np.float64)
        eval_times: List[pd.Timestamp] = []

        with torch.no_grad():
            for t_idx, folder in enumerate(eval_folders):
                yr, mo = map(int, folder.name.split("_"))
                eval_times.append(pd.Timestamp(year=yr, month=mo, day=1))

                data = loader._extract_pairs(folder)
                if data.historical.shape[0] == 0:
                    continue

                x_d = torch.from_numpy(data.historical).float().to(self.device)
                x_s = torch.from_numpy(data.static).float().to(self.device)
                preds_norm = model(x_d, x_s).cpu().numpy().squeeze(-1)

                obs = self._denormalize_target(data.y.squeeze(-1))
                pred = self._denormalize_target(preds_norm)

                lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
                lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
                obs_grid_3d[t_idx, lat_idx, lon_idx] = obs
                pred_grid_3d[t_idx, lat_idx, lon_idx] = pred

        time_index = pd.DatetimeIndex(eval_times, name="time")
        obs_2d = obs_grid_3d.reshape(n_t, -1)
        pred_2d = pred_grid_3d.reshape(n_t, -1)

        # ------------------------------------------------------------------
        # 1. Domain & Pooled Pixel Metrics
        # ------------------------------------------------------------------
        valid_global = np.isfinite(obs_2d) & np.isfinite(pred_2d)
        obs_vec = obs_2d[valid_global]
        pred_vec = pred_2d[valid_global]
        px_metrics = compute_core_metrics(obs_vec, pred_vec)

        obs_ts, pred_ts, _ = compute_spatial_mean_series(obs_2d, pred_2d)
        ts_metrics = compute_core_metrics(obs_ts, pred_ts)

        # ------------------------------------------------------------------
        # 2. County-Level Monthly Spatial-Mean Metrics & Aggregations (PRIMARY)
        # ------------------------------------------------------------------
        county_metrics_df, county_df, county_summary_df, cty_sum = self.evaluate_counties(
            obs_grid_3d=obs_grid_3d,
            pred_grid_3d=pred_grid_3d,
            eval_times=time_index,
            county_masks_2d=county_masks_2d,
            target_counties=active_counties,
            global_rmse=ts_metrics["RMSE"],
            out_dir=out_dir,
            show_plots=show_plots,
        )

        # ------------------------------------------------------------------
        # 3. Unified Summary Table (`global_metrics.csv`)
        # ------------------------------------------------------------------
        summary_rows: List[Dict[str, Any]] = []
        if cty_sum:
            for key, label, n_units in [
                ("macro_mean", f"County Macro Mean — Unweighted PRIMARY ({split.upper()})", cty_sum["n_counties"]),
                ("macro_median", f"County Macro Median ({split.upper()})", cty_sum["n_counties"]),
                ("px_weighted", f"County Pixel-Weighted Mean ({split.upper()})", cty_sum["n_counties"]),
                ("pooled", f"County-Months — Pooled Scatter ({split.upper()})", cty_sum["pooled"]["N"]),
            ]:
                m = cty_sum[key]
                summary_rows.append({
                    "Scope": label,
                    "RMSE": round(m["RMSE"], 3),
                    "R2": round(m["R2"], 3),
                    "MAE": round(m["MAE"], 3),
                    "EVS": round(m["EVS"], 3),
                    "Bias": round(m["Bias"], 3),
                    "r": round(m["r"], 3),
                    "N_Units": int(n_units),
                })

        summary_rows.extend([
            {
                "Scope": f"All Pixel-Months — Pooled ({split.upper()})",
                "RMSE": round(px_metrics["RMSE"], 3),
                "R2": round(px_metrics["R2"], 3),
                "MAE": round(px_metrics["MAE"], 3),
                "EVS": round(px_metrics["EVS"], 3),
                "Bias": round(px_metrics["Bias"], 3),
                "r": round(px_metrics["r"], 3),
                "N_Units": px_metrics["N"],
            },
            {
                "Scope": f"Domain Spatial-Mean TS — Cross-County Avg ({split.upper()})",
                "RMSE": round(ts_metrics["RMSE"], 3),
                "R2": round(ts_metrics["R2"], 3),
                "MAE": round(ts_metrics["MAE"], 3),
                "EVS": round(ts_metrics["EVS"], 3),
                "Bias": round(ts_metrics["Bias"], 3),
                "r": round(ts_metrics["r"], 3),
                "N_Units": ts_metrics["N"],
            },
        ])
        global_metrics_df = pd.DataFrame(summary_rows)
        global_metrics_df.to_csv(out_dir / "global_metrics.csv", index=False)

        print(
            f"\n=== [{self.model_type.upper()} - {self.vci_short_name} "
            f"({split.upper()}, Lead {self.forecast_horizon}m)] "
            f"Summary Metrics (County Macro Mean = PRIMARY NDMA Headline) ==="
        )
        print(global_metrics_df.to_string(index=False))
        print(
            "(R² is relative to each scope's observed mean and equals sample-mean NSE. "
            "Domain Spatial-Mean TS cancels errors across counties.)\n"
        )

        # ------------------------------------------------------------------
        # 4. Pixel-Level Scatter Plot & NDMA 5-Tier Drought Classification
        # ------------------------------------------------------------------
        px_class_metrics_df = pd.DataFrame()
        px_exact_acc = np.nan
        px_within_one_acc = np.nan
        if obs_vec.size > 0:
            self._plot_pixel_scatter(obs_vec, pred_vec, px_metrics, split, out_dir, show_plots)
            px_exact_acc, px_within_one_acc, px_class_metrics_df = (
                self._evaluate_ndma_classes(
                    obs_vals=obs_vec,
                    pred_vals=pred_vec,
                    level="pixel",
                    unit_col="Pixel_Months",
                    split=split,
                    out_dir=out_dir,
                    show_plots=show_plots,
                    include_triggers=False,
                )[0:3]
            )

        self._plot_global_timeseries(
            time_index, obs_ts, pred_ts, ts_metrics, split, out_dir, show_plots
        )

        # ------------------------------------------------------------------
        # 5. County-Aggregated Monthly NDMA Classification & Scatter Plot
        # ------------------------------------------------------------------
        cty_class_metrics_df = pd.DataFrame()
        trigger_df = pd.DataFrame()
        cty_exact_acc = np.nan
        cty_within_one_acc = np.nan
        if not county_df.empty:
            cty_exact_acc, cty_within_one_acc, cty_class_metrics_df, trigger_df = (
                self._evaluate_ndma_classes(
                    obs_vals=county_df["obs"].to_numpy(dtype=np.float64),
                    pred_vals=county_df["pred"].to_numpy(dtype=np.float64),
                    level="county",
                    unit_col="County_Months",
                    split=split,
                    out_dir=out_dir,
                    show_plots=show_plots,
                    include_triggers=True,
                )
            )
            self._plot_county_scatter(county_df, cty_sum, out_dir, split, show_plots)

        # ------------------------------------------------------------------
        # 6. Optional One-Call SHAP Attribution & Table
        # ------------------------------------------------------------------
        shap_df = None
        if run_shap:
            shap_df = self.compute_shap_ranking(
                model=model,
                num_samples=shap_num_samples,
                include_month_onehot=shap_include_month_onehot,
                split=split,
                show_plots=show_plots,
            )

        obs_da = xr.DataArray(
            obs_grid_3d,
            coords={"time": time_index, "lat": lats, "lon": lons},
            dims=("time", "lat", "lon"),
            name=f"obs_{self.target_variable}",
        )
        pred_da = xr.DataArray(
            pred_grid_3d,
            coords={"time": time_index, "lat": lats, "lon": lons},
            dims=("time", "lat", "lon"),
            name=f"pred_{self.target_variable}",
        )
        if save_predictions:
            xr.Dataset({"obs": obs_da, "pred": pred_da}).to_netcdf(
                out_dir / "eval_predictions.nc"
            )

        print(f"Saved evaluation outputs & figures -> {out_dir}")

        mm = cty_sum.get("macro_mean", {})
        md = cty_sum.get("macro_median", {})
        pw = cty_sum.get("px_weighted", {})
        cp = cty_sum.get("pooled", {})

        return {
            "model_type": self.model_type,
            "experiment": self.experiment,
            "feature_experiment": self.feature_experiment,
            "split": split,
            "forecast_horizon": self.forecast_horizon,
            "target_variable": self.target_variable,
            "use_class_weights": self.use_class_weights,
            "drought_class_weights": self.drought_class_weights,
            "active_dynamic_vars": loader.active_dynamic_vars,
            "active_static_vars": loader.active_static_vars,
            "teleconnection_vars": loader.teleconnection_vars,
            # PRIMARY: Unweighted county macro-mean metrics (mean of county spatial-mean metrics)
            "county_macro_rmse": mm.get("RMSE", np.nan),
            "county_macro_r2": mm.get("R2", np.nan),
            "county_macro_mae": mm.get("MAE", np.nan),
            "county_macro_evs": mm.get("EVS", np.nan),
            "county_macro_bias": mm.get("Bias", np.nan),
            "county_macro_r": mm.get("r", np.nan),
            "county_macro_median_rmse": md.get("RMSE", np.nan),
            "county_px_weighted_rmse": pw.get("RMSE", np.nan),
            "county_px_weighted_r2": pw.get("R2", np.nan),
            "county_px_weighted_mae": pw.get("MAE", np.nan),
            # Pooled county-month metrics — exact match to scatter_county_mean.png
            "county_pooled_rmse": cp.get("RMSE", np.nan),
            "county_pooled_r2": cp.get("R2", np.nan),
            "county_pooled_mae": cp.get("MAE", np.nan),
            "county_pooled_evs": cp.get("EVS", np.nan),
            "county_pooled_bias": cp.get("Bias", np.nan),
            # Legacy keys preserved: Domain spatial-mean TS metrics (cross-county avg)
            "rmse": ts_metrics["RMSE"],
            "r2": ts_metrics["R2"],
            "mae": ts_metrics["MAE"],
            "evs": ts_metrics["EVS"],
            # All pixel-months (pooled) metrics — matches pixel scatter plot
            "pixel_rmse": px_metrics["RMSE"],
            "pixel_r2": px_metrics["R2"],
            "pixel_mae": px_metrics["MAE"],
            "pixel_evs": px_metrics["EVS"],
            "n_pixel_months": px_metrics["N"],
            # Classification accuracies (pixel vs county explicitly separated)
            "pixel_class_acc": px_exact_acc,
            "pixel_within_one_acc": px_within_one_acc,
            "county_class_acc": cty_exact_acc,
            "county_within_one_acc": cty_within_one_acc,
            # DataFrames & arrays
            "global_metrics": global_metrics_df,
            "county_summary_metrics": county_summary_df,
            "county_metrics": county_metrics_df,
            "county_df": county_df,
            "pixel_class_metrics": px_class_metrics_df,
            "county_class_metrics": cty_class_metrics_df,
            "drought_triggers": trigger_df,
            "shap_df": shap_df,
            "obs_grid": obs_da,
            "pred_grid": pred_da,
            "analysis_dir": out_dir,
        }

    def evaluate_counties(
        self,
        obs_grid_3d: np.ndarray,
        pred_grid_3d: np.ndarray,
        eval_times: pd.DatetimeIndex,
        county_masks_2d: Dict[str, np.ndarray],
        target_counties: List[str],
        global_rmse: float,
        out_dir: Path,
        show_plots: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        counties = [c for c in target_counties if c in county_masks_2d]
        if not counties:
            print("[Warning] No matching county masks available for evaluation.")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}

        ts_records: List[Dict[str, Any]] = []
        raw_rows: List[Dict[str, Any]] = []
        disp_rows: List[Dict[str, Any]] = []

        for cname in counties:
            mask_2d = county_masks_2d[cname]
            c_obs_2d = obs_grid_3d[:, mask_2d]
            c_pred_2d = pred_grid_3d[:, mask_2d]
            c_obs_ts, c_pred_ts, n_px = compute_spatial_mean_series(c_obs_2d, c_pred_2d)
            active = n_px > 0
            if not active.any():
                continue

            for t_idx in np.where(active)[0]:
                ts_records.append({
                    "county": cname,
                    "date": eval_times[t_idx],
                    "obs": float(c_obs_ts[t_idx]),
                    "pred": float(c_pred_ts[t_idx]),
                    "n_pixels": int(n_px[t_idx]),
                })

            m = compute_core_metrics(c_obs_ts, c_pred_ts)
            zone = COUNTY_AEZ_MAP.get(cname, "Sub-Humid/Humid")
            avg_px = float(n_px[active].mean())
            tot_px_mo = int(n_px[active].sum())

            raw_rows.append({
                "County": cname,
                "Zone": zone,
                "RMSE": m["RMSE"],
                "R2": m["R2"],
                "MAE": m["MAE"],
                "EVS": m["EVS"],
                "Bias": m["Bias"],
                "r": m["r"],
                "Obs_Mean": m["Obs_Mean"],
                "Pred_Mean": m["Pred_Mean"],
                "Avg_Pixels": avg_px,
                "Total_Pixel_Months": tot_px_mo,
                "Months": m["N"],
            })
            disp_rows.append({
                "County": cname,
                "Zone": zone,
                "RMSE": round(m["RMSE"], 3),
                "R2": round(m["R2"], 3),
                "MAE": round(m["MAE"], 3),
                "EVS": round(m["EVS"], 3),
                "Bias": round(m["Bias"], 3),
                "r": round(m["r"], 3),
                "Obs_Mean": round(m["Obs_Mean"], 3),
                "Pred_Mean": round(m["Pred_Mean"], 3),
                "Avg_Pixels": round(avg_px, 1),
                "Months": m["N"],
            })

        county_df = pd.DataFrame(ts_records)
        metrics_raw_df = pd.DataFrame(raw_rows)
        metrics_df = pd.DataFrame(disp_rows)
        if metrics_df.empty:
            print("[Warning] Counties had zero finite pixel-month pairs in this split.")
            return metrics_df, county_df, pd.DataFrame(), {}

        # Compute exact unrounded macro mean, median, std, pixel-weighted mean, and pooled county-months
        summary_df, summary_dict = summarize_county_metrics(metrics_raw_df, county_df)

        county_df.to_csv(out_dir / "county_timeseries.csv", index=False)
        metrics_df.to_csv(out_dir / "county_metrics.csv", index=False)
        summary_df.to_csv(out_dir / "county_summary_metrics.csv", index=False)

        print(
            f"=== [{self.model_type.upper()} - {self.vci_short_name} (Lead {self.forecast_horizon}m)] "
            f"County Spatial-Mean Time-Series Metrics ==="
        )
        print(metrics_df.to_string(index=False))
        print("\n--- County Summary Aggregations ---")
        print(summary_df.to_string(index=False))
        print()

        self._plot_county_timeseries(county_df, metrics_df, out_dir, show_plots)
        self._plot_county_metrics_summary(
            macro_rmse=summary_dict["macro_mean"]["RMSE"],
            px_weighted_rmse=summary_dict["px_weighted"]["RMSE"],
            global_rmse=global_rmse,
            county_metrics_df=metrics_raw_df,
            out_dir=out_dir,
            show_plots=show_plots,
        )
        return metrics_df, county_df, summary_df, summary_dict

    def _evaluate_ndma_classes(
        self,
        obs_vals: np.ndarray,
        pred_vals: np.ndarray,
        level: str,
        unit_col: str,
        split: str,
        out_dir: Path,
        show_plots: bool = False,
        include_triggers: bool = False,
    ) -> Tuple[float, float, pd.DataFrame, pd.DataFrame]:
        obs_cls = classify_ndma_vci(obs_vals)
        pred_cls = classify_ndma_vci(pred_vals)

        exact_acc = float(accuracy_score(obs_cls, pred_cls) * 100.0)
        within_one_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)

        prec, rec, f1, supp = precision_recall_fscore_support(
            obs_cls, pred_cls, labels=[0, 1, 2, 3, 4], zero_division=0
        )
        total = max(1, len(obs_cls))
        class_df = pd.DataFrame({
            "NDMA_Class": NDMA_LABELS,
            "Precision%": np.round(prec * 100.0, 1),
            "Recall%": np.round(rec * 100.0, 1),
            "F1_Score%": np.round(f1 * 100.0, 1),
            unit_col: supp.astype(int),
            "Obs_Share%": np.round(supp / total * 100.0, 1),
        })
        csv_name = (
            "pixel_ndma_class_metrics.csv"
            if level == "pixel"
            else "county_ndma_class_metrics.csv"
        )
        class_df.to_csv(out_dir / csv_name, index=False)

        title_lvl = "Pixel-Level" if level == "pixel" else "County-Level"
        unit_lbl = "pixel-months" if level == "pixel" else "county-months"
        print(
            f"=== [{self.model_type.upper()} - {self.vci_short_name} ({split.upper()}, "
            f"N={len(obs_cls):,} {unit_lbl})] {title_lvl} NDMA Classification ===\n"
            f"Exact Acc: {exact_acc:.1f}% | Within +/-1 Class: {within_one_acc:.1f}%"
        )
        print(class_df.to_string(index=False))

        trigger_df = pd.DataFrame()
        if include_triggers:
            trig_rows = []
            for label, thr in [
                ("Drought Trigger (<35: Mod/Sev/Ext)", 35.0),
                ("Severe+ Trigger (<20: Sev/Ext)", 20.0),
            ]:
                ot, pt = obs_vals < thr, pred_vals < thr
                tp = int((ot & pt).sum())
                fn = int((ot & ~pt).sum())
                fp = int((~ot & pt).sum())
                tn = int((~ot & ~pt).sum())
                trig_rows.append({
                    "Trigger": label,
                    "TP": tp,
                    "FN": fn,
                    "FP": fp,
                    "TN": tn,
                    "Recall%": round(tp / max(1, tp + fn) * 100.0, 1),
                    "Precision%": round(tp / max(1, tp + fp) * 100.0, 1),
                    "FAR%": round(fp / max(1, tp + fp) * 100.0, 1),
                    "F1%": round(2 * tp / max(1, 2 * tp + fp + fn) * 100.0, 1),
                })
            trigger_df = pd.DataFrame(trig_rows)
            trigger_df.to_csv(out_dir / "county_drought_triggers.csv", index=False)
            print("\nAdministrative Drought Contingency Triggers:")
            print(trigger_df.to_string(index=False))
        print()

        self._plot_confusion_matrix(
            obs_cls=obs_cls,
            pred_cls=pred_cls,
            exact_acc=exact_acc,
            within_one_acc=within_one_acc,
            level=level,
            split=split,
            out_dir=out_dir,
            show_plots=show_plots,
        )
        return exact_acc, within_one_acc, class_df, trigger_df

    def compute_shap_ranking(
        self,
        model: nn.Module,
        feature_names: Optional[List[str]] = None,
        num_samples: int = 200,
        include_month_onehot: bool = False,
        split: str = "test",
        show_plots: bool = False,
    ) -> pd.DataFrame:
        if shap is None:
            raise ImportError("Install `shap` (`pip install shap`) to run SHAP attribution.")

        out_dir = self._get_out_dir(split)
        eval_dir = self.data_path / "features" / self.feature_experiment / split
        eval_folders = sorted([
            f
            for f in eval_dir.iterdir()
            if (f / "x.nc").exists() and (f / "y.nc").exists()
        ])

        loader = self._build_dataloader(split=split, batch_size=512)

        target_pool = max(num_samples * 2, 400)
        per_month_cap = max(12, int(np.ceil(target_pool / max(1, len(eval_folders)))))
        rng = np.random.default_rng(42)

        xd_chunks, xs_chunks = [], []
        for folder in eval_folders:
            data = loader._extract_pairs(folder)
            n_avail = data.historical.shape[0]
            if n_avail == 0:
                continue
            take = min(per_month_cap, n_avail)
            idx = rng.choice(n_avail, size=take, replace=False)
            xd_chunks.append(torch.from_numpy(data.historical[idx]).float())
            xs_chunks.append(torch.from_numpy(data.static[idx]).float())

        xd_all = torch.cat(xd_chunks, dim=0)
        xs_all = torch.cat(xs_chunks, dim=0)

        perm = rng.choice(
            xd_all.shape[0], size=min(target_pool, xd_all.shape[0]), replace=False
        )
        n_bg = min(100, len(perm) // 2)
        n_eval = min(num_samples, len(perm) - n_bg)

        xd_bg = xd_all[perm[:n_bg]].to(self.device)
        xs_bg = xs_all[perm[:n_bg]].to(self.device)
        xd_ev = xd_all[perm[n_bg : n_bg + n_eval]].to(self.device)
        xs_ev = xs_all[perm[n_bg : n_bg + n_eval]].to(self.device)

        seq_len = xd_ev.shape[1]
        dynamic_dim = xd_ev.shape[-1]
        if feature_names is not None and len(feature_names) >= dynamic_dim:
            dyn_names = list(feature_names[:dynamic_dim])
            is_month = np.array([n.lower().startswith("month") for n in dyn_names], dtype=bool)
        else:
            dyn_names, is_month = loader.get_dynamic_feature_names(include_month_onehot=True)
            dyn_names = dyn_names[:dynamic_dim]
            is_month = is_month[:dynamic_dim]

        model.eval()
        wrapper_bg = DynamicSHAPWrapper(model, xs_bg)
        explainer = shap.GradientExplainer(wrapper_bg, xd_bg)
        wrapper_bg.x_static_fixed = xs_ev

        cudnn_ctx = (
            torch.backends.cudnn.flags(enabled=False)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with cudnn_ctx:
            shap_vals = explainer.shap_values(xd_ev)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        if shap_vals.ndim == 4:
            shap_vals = shap_vals.squeeze(-1)

        abs_by_lag = np.mean(np.abs(shap_vals), axis=0)
        mean_abs_shap = np.mean(abs_by_lag, axis=0)

        df = pd.DataFrame({
            "feature": dyn_names,
            "mean_abs_shap": mean_abs_shap,
            "is_month_onehot": is_month,
        })
        if not include_month_onehot:
            keep_mask = ~df["is_month_onehot"].to_numpy()
            df = df.loc[keep_mask].copy()
            abs_by_lag_filt = abs_by_lag[:, keep_mask]
        else:
            abs_by_lag_filt = abs_by_lag

        order = np.argsort(-df["mean_abs_shap"].to_numpy())
        df = df.iloc[order].reset_index(drop=True)
        abs_by_lag_filt = abs_by_lag_filt[:, order]

        total_shap = max(float(df["mean_abs_shap"].sum()), _VAR_EPS)
        df["share_pct"] = np.round(df["mean_abs_shap"] / total_shap * 100.0, 2)
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        df.to_csv(out_dir / "shap_dynamic_ranking.csv", index=False)

        lag_cols = [f"lag_t-{seq_len - i}" for i in range(seq_len)]
        lag_df = pd.DataFrame(abs_by_lag_filt.T, columns=lag_cols)
        lag_df.insert(0, "feature", df["feature"].values)
        lag_df.insert(0, "rank", df["rank"].values)
        lag_df["mean_abs_shap"] = df["mean_abs_shap"].values
        lag_df.to_csv(out_dir / "shap_dynamic_by_lag.csv", index=False)

        print(
            f"\n=== [{self.model_type.upper()} - {self.vci_short_name} ({split.upper()}, "
            f"Lead {self.forecast_horizon}m)] Dynamic SHAP Feature Importance Table "
            f"(n_bg={n_bg}, n_eval={n_eval}, lags={seq_len}) ==="
        )
        disp_df = df[["rank", "feature", "mean_abs_shap", "share_pct"]].copy()
        disp_df["mean_abs_shap"] = disp_df["mean_abs_shap"].map(lambda v: round(float(v), 5))
        print(disp_df.to_string(index=False))
        print()

        plot_df = df.iloc[::-1]
        colors = [
            "#D97706" if f in ("Niño 3.4", "DMI")
            else "#0D9488" if "Spatial Mean" in f
            else "#1D4ED8"
            for f in plot_df["feature"]
        ]
        fig, ax = plt.subplots(figsize=(9.8, max(4.8, 0.44 * len(plot_df))), dpi=220)
        bars = ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color=colors, height=0.72)
        ax.set_xlabel(
            f"Mean |SHAP Value| Across {seq_len} Antecedent Timesteps (Lead {self.forecast_horizon}m)",
            fontsize=10,
        )
        ax.set_title(
            f"Dynamic Feature Importance ({self.model_type.upper()} — {self.vci_short_name}, "
            f"{split.upper()}, {self.forecast_horizon}-Mo Lead SHAP)",
            fontsize=11.6,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)

        max_val = max(float(plot_df["mean_abs_shap"].max()), 1e-8)
        for bar, pct in zip(bars, plot_df["share_pct"]):
            w = bar.get_width()
            ax.text(
                w + max_val * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.4f} ({pct:.1f}%)",
                va="center",
                fontsize=8.1,
                color="#1F2937",
            )
        ax.set_xlim(0, max_val * 1.24)
        fig.tight_layout()
        _finalize_figure(fig, out_dir / "shap_importance_ranking.png", show_plots)
        return df

    def _plot_global_timeseries(
        self,
        eval_times: pd.DatetimeIndex,
        obs_ts: np.ndarray,
        pred_ts: np.ndarray,
        metrics: Dict[str, Any],
        split: str,
        out_dir: Path,
        show_plots: bool = False,
    ) -> None:
        fig, ax = plt.subplots(figsize=(11.5, 4.4), dpi=220)
        ax.axhspan(0, 10, color="#991B1B", alpha=0.10)
        ax.axhspan(10, 20, color="#DC2626", alpha=0.08)
        ax.axhspan(20, 35, color="#F59E0B", alpha=0.08)
        ax.axhline(35, color="#B45309", linestyle=":", linewidth=0.9, alpha=0.75)

        ax.plot(
            eval_times, obs_ts,
            color="#0F172A", linewidth=2.0, marker="o", markersize=3.8,
            label=f"Observed {self.target_display}",
        )
        ax.plot(
            eval_times, pred_ts,
            color="#2563EB", linewidth=1.9, linestyle="--", marker="s", markersize=3.3,
            label=f"{self.model_type.upper()} Forecast ({self.forecast_horizon}-mo lead)",
        )
        ax.set_title(
            f"Domain Spatial-Mean TS — Cross-County Avg ({split.upper()})  |  RMSE = {metrics['RMSE']:.2f}%  |  "
            f"R² = {metrics['R2']:.3f}  |  MAE = {metrics['MAE']:.2f}%  |  EVS = {metrics['EVS']:.3f}",
            fontsize=10.4,
            fontweight="bold",
        )
        ax.set_ylabel(self.target_display)
        ax.set_xlabel("Month")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", fontsize=8.5, frameon=True)
        fig.tight_layout()
        _finalize_figure(fig, out_dir / "global_timeseries.png", show_plots)

    def _plot_county_timeseries(
        self,
        county_df: pd.DataFrame,
        metrics_df: pd.DataFrame,
        out_dir: Path,
        show_plots: bool = False,
    ) -> None:
        counties = metrics_df["County"].tolist()
        n_c = len(counties)
        ncols = 2 if n_c > 1 else 1
        nrows = int(np.ceil(n_c / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(15, 3.6 * nrows), dpi=200, sharex=True
        )
        axes_flat = np.atleast_1d(axes).flatten()

        for idx, cname in enumerate(counties):
            ax = axes_flat[idx]
            sub = county_df[county_df["county"] == cname].sort_values("date")
            row_m = metrics_df[metrics_df["County"] == cname].iloc[0]

            ax.axhspan(0, 10, color="#991B1B", alpha=0.10)
            ax.axhspan(10, 20, color="#DC2626", alpha=0.08)
            ax.axhspan(20, 35, color="#F59E0B", alpha=0.08)
            ax.axhline(35, color="#B45309", linestyle=":", linewidth=0.9, alpha=0.7)

            ax.plot(
                sub["date"], sub["obs"],
                color="#0F172A", linewidth=1.8, marker="o", markersize=3.2,
                label=f"Observed {self.target_display}",
            )
            ax.plot(
                sub["date"], sub["pred"],
                color="#2563EB", linewidth=1.8, linestyle="--", marker="s", markersize=3.0,
                label=f"{self.model_type.upper()} Forecast ({self.forecast_horizon}-mo)",
            )
            ax.set_title(
                f"{cname} ({row_m['Zone']})  |  RMSE = {row_m['RMSE']:.2f}%  |  "
                f"R² = {row_m['R2']:.3f}  |  MAE = {row_m['MAE']:.2f}%  |  "
                f"Bias = {row_m['Bias']:+.2f}%",
                fontsize=9.2,
                fontweight="bold",
            )
            ax.set_ylabel(self.target_display)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.spines[["top", "right"]].set_visible(False)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            if idx == 0:
                ax.legend(loc="best", fontsize=8.2, frameon=True)

        for extra_ax in axes_flat[n_c:]:
            extra_ax.set_visible(False)

        fig.suptitle(
            f"[{self.model_type.upper()} | {self.forecast_horizon}-Mo Lead] "
            f"County Spatial-Mean {self.target_display} Forecasts vs. Observations",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        _finalize_figure(fig, out_dir / "county_timeseries.png", show_plots)

    def _plot_county_metrics_summary(
        self,
        macro_rmse: float,
        px_weighted_rmse: float,
        global_rmse: float,
        county_metrics_df: pd.DataFrame,
        out_dir: Path,
        show_plots: bool = False,
    ) -> None:
        if county_metrics_df.empty:
            return

        cdf = county_metrics_df.sort_values("RMSE", ascending=False).reset_index(drop=True)
        y_pos = np.arange(len(cdf))
        h = 0.36

        fig, axes = plt.subplots(
            1, 2, figsize=(14.6, max(4.9, 0.56 * len(cdf))), dpi=220,
            gridspec_kw={"width_ratios": [1.18, 1.0]},
        )

        # Panel A: County Spatial-Mean RMSE & MAE with County Mean reference lines
        ax = axes[0]
        ax.barh(y_pos + h / 2, cdf["RMSE"], height=h, color="#1D4ED8", label="RMSE (%)", zorder=3)
        ax.barh(y_pos - h / 2, cdf["MAE"], height=h, color="#60A5FA", label="MAE (%)", zorder=3)
        if np.isfinite(macro_rmse):
            ax.axvline(
                macro_rmse, color="#0F172A", linestyle="--", linewidth=1.35,
                label=f"County Macro Mean RMSE ({macro_rmse:.2f}%)", zorder=4,
            )
        if np.isfinite(px_weighted_rmse):
            ax.axvline(
                px_weighted_rmse, color="#0D9488", linestyle=":", linewidth=1.35,
                label=f"Pixel-Weighted County RMSE ({px_weighted_rmse:.2f}%)", zorder=4,
            )

        max_err = max(float(cdf["RMSE"].max()), 1.0)
        for i, row in cdf.iterrows():
            ax.text(
                row["RMSE"] + max_err * 0.015, i + h / 2, f"{row['RMSE']:.2f}",
                va="center", ha="left", fontsize=7.6, color="#0F172A", fontweight="bold",
                zorder=5, bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.9),
            )
            ax.text(
                row["MAE"] + max_err * 0.015, i - h / 2, f"{row['MAE']:.2f}",
                va="center", ha="left", fontsize=7.2, color="#334155",
                zorder=5, bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.9),
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(
            [f"{r.County} ({r.Zone}, {r.Avg_Pixels:.0f} px)" for r in cdf.itertuples()],
            fontsize=8.2,
        )
        ax.set_xlim(0, max_err * 1.18)
        ax.set_xlabel(f"Error ({self.target_display})", fontsize=9.2, fontweight="bold")
        ax.set_title("A. County Spatial-Mean RMSE & MAE", fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.48, -0.15),
            ncol=2, fontsize=7.6, frameon=True, edgecolor="#CBD5E1",
        )

        # Panel B: County Spatial-Mean R² vs. EVS
        ax = axes[1]
        for i, row in cdf.iterrows():
            if np.isfinite(row["R2"]) and np.isfinite(row["EVS"]):
                ax.plot([row["R2"], row["EVS"]], [i, i], color="#94A3B8", linewidth=2.0, zorder=2)
        ax.scatter(cdf["R2"], y_pos, s=60, color="#DC2626", zorder=4, label="R²")
        ax.scatter(cdf["EVS"], y_pos, s=60, color="#059669", marker="s", zorder=4, label="EVS")
        ax.axvline(0.0, color="#0F172A", linewidth=0.9, zorder=1)
        ax.axvline(0.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)

        finite_r2 = cdf["R2"].dropna()
        x_lo = min(-0.15, float(finite_r2.min()) - 0.18) if not finite_r2.empty else -0.15
        for i, row in cdf.iterrows():
            if not (np.isfinite(row["R2"]) and np.isfinite(row["EVS"])):
                continue
            if abs(row["EVS"] - row["R2"]) > 0.06:
                ax.text(
                    row["R2"] - 0.03, i, f"{row['R2']:.2f}", va="center", ha="right",
                    fontsize=7.3, color="#B91C1C", fontweight="bold",
                )
                ax.text(
                    row["EVS"] + 0.03, i, f"{row['EVS']:.2f}", va="center", ha="left",
                    fontsize=7.3, color="#047857", fontweight="bold",
                )
            else:
                ax.text(
                    max(row["R2"], row["EVS"]) + 0.03, i, f"{row['R2']:.2f}",
                    va="center", ha="left", fontsize=7.3, color="#1E293B", fontweight="bold",
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels([""] * len(cdf))
        ax.set_xlim(x_lo, 1.15)
        ax.set_xlabel("Score (1.0 = perfect; < 0 = worse than mean)", fontsize=9.2, fontweight="bold")
        ax.set_title("B. County Spatial-Mean R² vs. EVS", fontsize=10.5, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.50, -0.15),
            ncol=2, fontsize=8.0, frameon=True, edgecolor="#CBD5E1",
        )

        domain_note = (
            f"  |  (Ref: Cross-county Domain TS RMSE = {global_rmse:.2f}%)"
            if np.isfinite(global_rmse) else ""
        )
        fig.suptitle(
            f"[{self.model_type.upper()} — {self.vci_short_name} | {self.forecast_horizon}-Mo Lead] "
            f"County Spatial-Mean Time-Series Metrics{domain_note}",
            fontsize=11.4, fontweight="bold", y=0.98,
        )
        plt.subplots_adjust(wspace=0.14, bottom=0.23, top=0.86)
        _finalize_figure(fig, out_dir / "county_metrics_summary.png", show_plots)

    def _plot_pixel_scatter(
        self,
        obs: np.ndarray,
        pred: np.ndarray,
        px_metrics: Dict[str, Any],
        split: str,
        out_dir: Path,
        show_plots: bool = False,
    ) -> None:
        """Hexbin scatter of all valid pixel-months (stats computed on ALL valid pairs)."""
        lo, hi = -10.0, 120.0
        in_bounds = (obs >= lo) & (obs <= hi) & (pred >= lo) & (pred <= hi)
        ox, py = obs[in_bounds], pred[in_bounds]
        n_oob = int((~in_bounds).sum())

        fig, ax = plt.subplots(figsize=(7.4, 6.5), dpi=220)
        if ox.size > 0:
            hb = ax.hexbin(
                ox, py,
                gridsize=55,
                extent=(lo, hi, lo, hi),
                cmap="viridis",
                mincnt=1,
                bins="log",
            )
            plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="log10(Pixel-Month Count)")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.4, label="1:1 Line")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Observed {self.target_display}")
        ax.set_ylabel(f"Predicted {self.target_display}")

        oob_note = f" | {n_oob:,} pts outside axis range" if n_oob > 0 else ""
        ax.set_title(
            f"[{self.model_type.upper()} | {self.forecast_horizon}-Mo Lead] "
            f"All Pixels Scatter ({split.upper()}, N={px_metrics['N']:,}){oob_note}\n"
            f"RMSE = {px_metrics['RMSE']:.2f}% | MAE = {px_metrics['MAE']:.2f}% | "
            f"R² = {px_metrics['R2']:.3f} | EVS = {px_metrics['EVS']:.3f}",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        _finalize_figure(fig, out_dir / "scatter_obs_pred.png", show_plots)

    def _plot_county_scatter(
        self,
        county_df: pd.DataFrame,
        cty_sum: Dict[str, Any],
        out_dir: Path,
        split: str,
        show_plots: bool = False,
    ) -> None:
        """
        Scatter of pooled `(county, month)` spatial-mean pairs colored by county,
        showing BOTH the 1:1 reference line and an OLS linear fit, and printing
        both Pooled County-Month metrics and Macro Mean/Median County RMSE.
        """
        obs = county_df["obs"].to_numpy(dtype=np.float64)
        pred = county_df["pred"].to_numpy(dtype=np.float64)
        m = cty_sum.get("pooled") if cty_sum else compute_core_metrics(obs, pred)
        mm = cty_sum.get("macro_mean", {}) if cty_sum else {}
        md = cty_sum.get("macro_median", {}) if cty_sum else {}

        lo = min(0.0, float(np.nanmin(obs)), float(np.nanmin(pred))) - 2.0
        hi = max(100.0, float(np.nanmax(obs)), float(np.nanmax(pred))) + 2.0

        fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=220)
        counties = county_df["county"].unique().tolist()
        cmap = plt.get_cmap("tab10" if len(counties) <= 10 else "tab20")
        for idx, cname in enumerate(counties):
            sub = county_df[county_df["county"] == cname]
            ax.scatter(
                sub["obs"], sub["pred"],
                s=26, alpha=0.72, color=cmap(idx),
                edgecolors="#FFFFFF", linewidths=0.35, label=cname,
            )

        # 1:1 reference line
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.3, label="1:1 Line (y = x)")

        # OLS regression line (clearly distinguished from 1:1 line)
        valid = np.isfinite(obs) & np.isfinite(pred)
        if np.sum(valid) >= 2 and np.var(obs[valid]) > _VAR_EPS:
            slope, intercept = np.polyfit(obs[valid], pred[valid], 1)
            xs = np.array([lo, hi])
            ax.plot(
                xs, slope * xs + intercept,
                color="#0F172A", linewidth=1.5, linestyle="-",
                label=f"OLS Fit (y = {slope:.2f}x {intercept:+.2f})",
            )

        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Observed County-Mean {self.target_display}")
        ax.set_ylabel(f"Predicted County-Mean {self.target_display}")

        macro_line = ""
        if mm:
            macro_line = (
                f"\nMacro County Mean RMSE = {mm['RMSE']:.2f}% (Median {md['RMSE']:.2f}%, R² = {mm['R2']:.3f})"
            )
        ax.set_title(
            f"[{self.model_type.upper()} | {self.forecast_horizon}-Mo Lead] "
            f"County-Month Scatter ({split.upper()}, N={m['N']})\n"
            f"Pooled: RMSE = {m['RMSE']:.2f}% | MAE = {m['MAE']:.2f}% | "
            f"R² = {m['R2']:.3f} | EVS = {m['EVS']:.3f} | Bias = {m['Bias']:+.2f}%"
            f"{macro_line}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax.legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5),
            fontsize=7.6, frameon=True, edgecolor="#CBD5E1",
        )
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        _finalize_figure(fig, out_dir / "scatter_county_mean.png", show_plots)

    def _plot_confusion_matrix(
        self,
        obs_cls: np.ndarray,
        pred_cls: np.ndarray,
        exact_acc: float,
        within_one_acc: float,
        level: str,
        split: str,
        out_dir: Path,
        show_plots: bool = False,
    ) -> None:
        cm_cnt = confusion_matrix(obs_cls, pred_cls, labels=[0, 1, 2, 3, 4])
        row_sums = cm_cnt.sum(axis=1, keepdims=True)
        cm_pct = np.divide(
            cm_cnt * 100.0,
            row_sums,
            out=np.zeros_like(cm_cnt, dtype=np.float64),
            where=row_sums > 0,
        )

        unit_title = "Pixel-Month" if level == "pixel" else "County-Month"
        full_title = "Pixel-Level" if level == "pixel" else "County-Level"
        fname = "pixel_confusion_matrix.png" if level == "pixel" else "county_confusion_matrix.png"

        fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), dpi=220)

        ax = axes[0]
        vmax_sqrt = max(1.0, float(np.sqrt(cm_cnt.max())))
        ax.imshow(np.sqrt(cm_cnt), cmap="Blues", aspect="auto", vmin=0.0, vmax=vmax_sqrt)
        for i in range(5):
            for j in range(5):
                val = int(cm_cnt[i, j])
                color = "#FFFFFF" if np.sqrt(val) > 0.52 * vmax_sqrt else ("#94A3B8" if val == 0 else "#0F172A")
                weight = "bold" if (i == j and val > 0) else "normal"
                lbl = f"{val:,}" if level == "pixel" else f"{val}"
                fs = 9.0 if level == "pixel" else 10.5
                ax.text(j, i, lbl, ha="center", va="center", color=color, fontweight=weight, fontsize=fs)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(NDMA_LABELS, rotation=28, ha="right", fontsize=8.4)
        ax.set_yticklabels(NDMA_LABELS, fontsize=8.4)
        ax.set_xlabel("Predicted NDMA Class", fontweight="bold")
        ax.set_ylabel("Observed NDMA Class", fontweight="bold")
        ax.set_title(f"{unit_title} Counts (N = {cm_cnt.sum():,})", fontweight="bold")

        ax = axes[1]
        im = ax.imshow(cm_pct, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=100.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row Share (%)")
        for i in range(5):
            for j in range(5):
                if row_sums[i, 0] == 0:
                    ax.text(j, i, "—", ha="center", va="center", color="#94A3B8", fontsize=10.0)
                    continue
                val = float(cm_pct[i, j])
                color = "#FFFFFF" if val > 55 else ("#94A3B8" if cm_cnt[i, j] == 0 else "#0F172A")
                weight = "bold" if i == j else "normal"
                cnt_lbl = f"({int(cm_cnt[i, j]):,})" if level == "pixel" else f"({int(cm_cnt[i, j])})"
                ax.text(
                    j, i, f"{val:.1f}%\n{cnt_lbl}",
                    ha="center", va="center", color=color, fontweight=weight, fontsize=7.9,
                )
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(NDMA_LABELS, rotation=28, ha="right", fontsize=8.4)
        ax.set_yticklabels(NDMA_LABELS, fontsize=8.4)
        ax.set_xlabel("Predicted NDMA Class", fontweight="bold")
        ax.set_ylabel("Observed NDMA Class", fontweight="bold")
        ax.set_title("Row-Normalized Recall (%)  (— = 0 obs)", fontweight="bold")

        fig.suptitle(
            f"[{self.model_type.upper()} — {self.vci_short_name} ({split.upper()}, "
            f"{self.forecast_horizon}-Mo Lead)] {full_title} NDMA Confusion Matrix\n"
            f"Exact Acc: {exact_acc:.1f}%  |  Within ±1 Class: {within_one_acc:.1f}%",
            fontsize=11.8,
            fontweight="bold",
        )
        fig.tight_layout()
        _finalize_figure(fig, out_dir / fname, show_plots)
