


# """
# src/analysis/evaluation.py

# Modular holdout evaluation suite for Vanilla LSTM and BiLSTM models trained on
# VCI targets (`modis_VCI` & `modis_VCI3M`).

# Matches the refactored `engineer.py`, `dataloader.py`, and `lstm.py`:
# - Supports `modis_VCI3M` and `modis_VCI` only (mandatory validation split setup)
# - Preserves the previous county-level monthly spatial-mean time-series metrics
#   (`RMSE_Spatial_Mean_TS`, `MAE_Spatial_Mean_TS`, `Bias_Spatial_Mean_TS`,
#   `NSE_Spatial_Mean_TS` [= R²], `EVS_Spatial_Mean_TS`, `r_Spatial_Mean_TS`)
#   alongside Pooled, Per-Pixel Mean/Median, and Per-Month Mean aggregations
# - Adds side-by-side NSE, MAE, EVS, Bias, and Pearson r at Global and County levels
# - Produces NDMA 5-tier drought classification metrics (Precision/Recall/F1 and
#   confusion matrix)
# - Saves all diagnostic plots to Drive and optionally displays them inline in
#   Colab via `show_plots=True` (plus cuDNN-safe SHAP dynamic feature attribution)
# """

# from contextlib import nullcontext
# from pathlib import Path
# import pickle
# import re
# from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
# import warnings

# import geopandas as gpd
# import matplotlib.dates as mdates
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import shapely
# from sklearn.metrics import (
#     accuracy_score,
#     confusion_matrix,
#     explained_variance_score,
#     mean_absolute_error,
#     mean_squared_error,
#     precision_recall_fscore_support,
#     r2_score,
# )
# import torch
# import torch.nn as nn
# import xarray as xr

# try:
#     import shap
# except ImportError:
#     shap = None

# from src.engineer.engineer import ALLOWED_TARGETS, KENYA_COUNTY_SPLIT
# from src.models.dataloader import EALSTMDataLoader, normalize_teleconnection_vars


# COUNTY_AEZ_MAP: Dict[str, str] = {
#     "Marsabit": "Arid",
#     "Mandera": "Arid",
#     "Turkana": "Arid",
#     "Wajir": "Arid",
#     "Garissa": "Arid",
#     "Samburu": "Arid",
#     "Tana River": "Arid",
#     "Isiolo": "Arid",
#     "Baringo": "Semi-Arid",
#     "Kitui": "Semi-Arid",
#     "Kwale": "Semi-Arid",
#     "Kajiado": "Semi-Arid",
#     "Laikipia": "Semi-Arid",
#     "Kilifi": "Semi-Arid",
#     "Embu": "Semi-Arid",
#     "Lamu": "Semi-Arid",
#     "Makueni": "Semi-Arid",
#     "Meru": "Semi-Arid",
#     "Narok": "Semi-Arid",
#     "Nyeri": "Semi-Arid",
#     "Taita Taveta": "Semi-Arid",
#     "Tharaka Nithi": "Semi-Arid",
#     "West Pokot": "Semi-Arid",
# }

# NDMA_LABELS = [
#     "Extreme (<10)",
#     "Severe (10-20)",
#     "Moderate (21-34)",
#     "Normal (35-50)",
#     "Wet (>=50)",
# ]

# _VAR_EPS = 1e-12


# def classify_ndma_vci(vci: np.ndarray) -> np.ndarray:
#     """Map continuous VCI values to NDMA 5-tier drought classes (0..4)."""
#     classes = np.full(vci.shape, 4, dtype=np.int64)  # >= 50: Wet
#     classes[vci < 50.0] = 3  # 35 to <50: Normal
#     classes[vci < 35.0] = 2  # 20 to <35: Moderate
#     classes[vci < 20.0] = 1  # 10 to <20: Severe
#     classes[vci < 10.0] = 0  # < 10: Extreme
#     return classes


# def _finalize_figure(fig: plt.Figure, save_path: Path, show_plots: bool) -> None:
#     """Save figure before optional inline rendering in Colab, then close."""
#     fig.savefig(save_path, dpi=220, bbox_inches="tight")
#     if show_plots:
#         plt.show()
#     plt.close(fig)


# def _safe_1d_metrics(obs: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
#     """Compute RMSE, MAE, Bias (pred - obs), NSE (= R²), EVS, and Pearson r."""
#     valid = np.isfinite(obs) & np.isfinite(pred)
#     y = obs[valid].astype(np.float64)
#     yhat = pred[valid].astype(np.float64)
#     n = y.size

#     if n == 0:
#         return {
#             "RMSE": np.nan,
#             "MAE": np.nan,
#             "Bias": np.nan,
#             "Obs_Mean": np.nan,
#             "Pred_Mean": np.nan,
#             "NSE": np.nan,
#             "EVS": np.nan,
#             "r": np.nan,
#             "N": 0,
#         }

#     err = yhat - y
#     rmse = float(np.sqrt(mean_squared_error(y, yhat)))
#     mae = float(mean_absolute_error(y, yhat))
#     bias = float(np.mean(err))
#     obs_mean = float(np.mean(y))
#     pred_mean = float(np.mean(yhat))

#     if n >= 2 and float(np.var(y)) > _VAR_EPS:
#         # Standard NSE relative to the evaluation sample mean equals R²
#         nse = float(r2_score(y, yhat))
#         evs = float(explained_variance_score(y, yhat))
#     else:
#         nse = np.nan
#         evs = np.nan

#     if n >= 2 and float(np.std(y)) > _VAR_EPS and float(np.std(yhat)) > _VAR_EPS:
#         r = float(np.corrcoef(y, yhat)[0, 1])
#     else:
#         r = np.nan

#     return {
#         "RMSE": rmse,
#         "MAE": mae,
#         "Bias": bias,
#         "Obs_Mean": obs_mean,
#         "Pred_Mean": pred_mean,
#         "NSE": nse,
#         "EVS": evs,
#         "r": r,
#         "N": int(n),
#     }


# def _vectorized_axis_metrics(
#     obs_2d: np.ndarray, pred_2d: np.ndarray, axis: int
# ) -> Dict[str, np.ndarray]:
#     """
#     Compute per-slice RMSE, MAE, Bias, NSE, EVS, Pearson r, and valid count
#     along `axis` of aligned 2D arrays `(T, N_pixels)`:
#       - `axis=0`: per-pixel temporal metrics (shape `(N_pixels,)`)
#       - `axis=1`: per-month spatial metrics  (shape `(T,)`)
#     """
#     valid = np.isfinite(obs_2d) & np.isfinite(pred_2d)
#     y = np.where(valid, obs_2d, np.nan).astype(np.float64)
#     yhat = np.where(valid, pred_2d, np.nan).astype(np.float64)
#     counts = valid.sum(axis=axis)

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=RuntimeWarning)
#         err = yhat - y
#         sq_err = err ** 2

#         rmse = np.sqrt(np.nanmean(sq_err, axis=axis))
#         mae = np.nanmean(np.abs(err), axis=axis)
#         bias = np.nanmean(err, axis=axis)

#         y_mean = np.nanmean(y, axis=axis, keepdims=True)
#         yhat_mean = np.nanmean(yhat, axis=axis, keepdims=True)
#         err_mean = np.nanmean(err, axis=axis, keepdims=True)

#         sse = np.nansum(sq_err, axis=axis)
#         sst = np.nansum((y - y_mean) ** 2, axis=axis)
#         var_y = np.nanmean((y - y_mean) ** 2, axis=axis)
#         var_err = np.nanmean((err - err_mean) ** 2, axis=axis)

#         valid_var = (counts >= 2) & np.isfinite(var_y) & (var_y > _VAR_EPS) & (sst > _VAR_EPS)
#         nse = np.full(counts.shape, np.nan, dtype=np.float64)
#         evs = np.full(counts.shape, np.nan, dtype=np.float64)
#         nse[valid_var] = 1.0 - (sse[valid_var] / sst[valid_var])
#         evs[valid_var] = 1.0 - (var_err[valid_var] / var_y[valid_var])

#         dy = y - y_mean
#         dyhat = yhat - yhat_mean
#         cov = np.nansum(dy * dyhat, axis=axis)
#         denom = np.sqrt(np.nansum(dy ** 2, axis=axis) * np.nansum(dyhat ** 2, axis=axis))
#         valid_r = (counts >= 2) & np.isfinite(denom) & (denom > _VAR_EPS)
#         r = np.full(counts.shape, np.nan, dtype=np.float64)
#         r[valid_r] = np.clip(cov[valid_r] / denom[valid_r], -1.0, 1.0)

#     return {
#         "rmse": rmse,
#         "mae": mae,
#         "bias": bias,
#         "nse": nse,
#         "evs": evs,
#         "r": r,
#         "n": counts,
#     }


# def _nan_stat(arr: np.ndarray, fn_name: str = "mean") -> float:
#     finite = arr[np.isfinite(arr)]
#     if finite.size == 0:
#         return np.nan
#     return float(np.median(finite) if fn_name == "median" else np.mean(finite))


# def compute_metric_suite(
#     obs_2d: np.ndarray, pred_2d: np.ndarray
# ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
#     """
#     Compute all five evaluation aggregations for an aligned `(T, N_pixels)` pair:
#       1. `pooled`          : All valid `(pixel, month)` pairs flattened together
#       2. `pixel_mean`      : Mean across pixels of each pixel's temporal metrics
#                              (Lees et al., 2022 Table 2 / Fig. 4 & Fig. 6 style)
#       3. `pixel_median`    : Median across pixels of each pixel's temporal metrics
#       4. `time_mean`       : Mean across months of each month's spatial metrics
#       5. `spatial_mean_ts` : Metrics on monthly spatially averaged obs vs pred
#                              (exact match to the previous `evaluation_vci.py` county formula)

#     Returns `(summary_by_mode, per_pixel_arrays, per_month_arrays)`.
#     """
#     valid = np.isfinite(obs_2d) & np.isfinite(pred_2d)
#     pooled = _safe_1d_metrics(obs_2d[valid], pred_2d[valid])

#     px = _vectorized_axis_metrics(obs_2d, pred_2d, axis=0)
#     tm = _vectorized_axis_metrics(obs_2d, pred_2d, axis=1)

#     with warnings.catch_warnings():
#         warnings.simplefilter("ignore", category=RuntimeWarning)
#         y_clean = np.where(valid, obs_2d, np.nan)
#         yhat_clean = np.where(valid, pred_2d, np.nan)
#         obs_ts = np.nanmean(y_clean, axis=1)
#         pred_ts = np.nanmean(yhat_clean, axis=1)
#     spatial_ts = _safe_1d_metrics(obs_ts, pred_ts)

#     summary = {
#         "pooled": pooled,
#         "pixel_mean": {
#             "RMSE": _nan_stat(px["rmse"], "mean"),
#             "MAE": _nan_stat(px["mae"], "mean"),
#             "Bias": _nan_stat(px["bias"], "mean"),
#             "NSE": _nan_stat(px["nse"], "mean"),
#             "EVS": _nan_stat(px["evs"], "mean"),
#             "r": _nan_stat(px["r"], "mean"),
#             "N": int(np.isfinite(px["rmse"]).sum()),
#             "N_Var_Valid": int(np.isfinite(px["nse"]).sum()),
#         },
#         "pixel_median": {
#             "RMSE": _nan_stat(px["rmse"], "median"),
#             "MAE": _nan_stat(px["mae"], "median"),
#             "Bias": _nan_stat(px["bias"], "median"),
#             "NSE": _nan_stat(px["nse"], "median"),
#             "EVS": _nan_stat(px["evs"], "median"),
#             "r": _nan_stat(px["r"], "median"),
#             "N": int(np.isfinite(px["rmse"]).sum()),
#             "N_Var_Valid": int(np.isfinite(px["nse"]).sum()),
#         },
#         "time_mean": {
#             "RMSE": _nan_stat(tm["rmse"], "mean"),
#             "MAE": _nan_stat(tm["mae"], "mean"),
#             "Bias": _nan_stat(tm["bias"], "mean"),
#             "NSE": _nan_stat(tm["nse"], "mean"),
#             "EVS": _nan_stat(tm["evs"], "mean"),
#             "r": _nan_stat(tm["r"], "mean"),
#             "N": int(np.isfinite(tm["rmse"]).sum()),
#             "N_Var_Valid": int(np.isfinite(tm["nse"]).sum()),
#         },
#         "spatial_mean_ts": spatial_ts,
#     }
#     return summary, px, tm


# class DynamicSHAPWrapper(nn.Module):
#     """
#     Wraps `forward(x_d, x_s)` so SHAP GradientExplainer attributes predictions
#     exclusively to dynamic inputs `x_d` while holding static attributes `x_s` fixed.
#     """

#     def __init__(self, model: nn.Module, x_static_fixed: torch.Tensor):
#         super().__init__()
#         self.model = model
#         self.x_static_fixed = x_static_fixed

#     def forward(self, x_d: torch.Tensor) -> torch.Tensor:
#         x_s = (
#             self.x_static_fixed[: x_d.shape[0]]
#             if x_d.shape[0] != self.x_static_fixed.shape[0]
#             else self.x_static_fixed
#         )
#         return self.model(x_d, x_s)


# class ModelEvaluator:
#     VALID_MODELS = ("lstm", "bilstm")

#     def __init__(
#         self,
#         data_path: Union[str, Path] = Path("data"),
#         target_variable: Optional[str] = None,
#         device: str = "cpu",
#         counties_path: Optional[Union[str, Path]] = None,
#         county_name_col: Optional[str] = None,
#         target_counties: Optional[List[str]] = None,
#         experiment: str = "spatiotemporal_bilstm_VCI3M",
#         feature_experiment: Optional[str] = None,
#         model_type: str = "bilstm",
#         forecast_horizon: Optional[int] = None,
#         monthly_aggs: Optional[bool] = None,
#         include_dynamic_vars: Optional[Sequence[str]] = None,
#         exclude_dynamic_vars: Optional[Sequence[str]] = None,
#         use_static: Optional[bool] = None,
#         include_static_vars: Optional[Sequence[str]] = None,
#         exclude_static_vars: Optional[Sequence[str]] = None,
#         use_teleconnections: Optional[bool] = None,
#         teleconnection_vars: Optional[Sequence[str]] = None,
#         nino_path: Optional[Union[str, Path]] = None,
#         dmi_path: Optional[Union[str, Path]] = None,
#         teleconnection_paths: Optional[Dict[str, Union[str, Path]]] = None,
#         teleconn_ref_period: Optional[Tuple[str, str]] = None,
#         model_config: Optional[Dict[str, Any]] = None,
#     ):
#         self.data_path = Path(data_path)
#         self.experiment = experiment
#         self.model_type = model_type.lower().strip()
#         if self.model_type not in self.VALID_MODELS:
#             raise ValueError(
#                 f"Invalid model_type '{self.model_type}'. Choose from {self.VALID_MODELS}."
#             )

#         cfg = dict(model_config or {})
#         self.feature_experiment = (
#             feature_experiment or cfg.get("feature_experiment") or experiment
#         )

#         if forecast_horizon is not None:
#             self.forecast_horizon = int(forecast_horizon)
#         elif "forecast_horizon" in cfg:
#             self.forecast_horizon = int(cfg["forecast_horizon"])
#         else:
#             m = re.search(r"(?:^|_)h(\d+)(?:_|$)", self.feature_experiment.lower())
#             self.forecast_horizon = int(m.group(1)) if m else 1

#         resolved_target = target_variable or cfg.get("target_variable") or "modis_VCI3M"
#         if resolved_target not in ALLOWED_TARGETS:
#             raise ValueError(
#                 f"Unsupported target_variable '{resolved_target}'. "
#                 f"Choose from {list(ALLOWED_TARGETS)}."
#             )
#         self.target_variable = resolved_target
#         self.vci_short_name = "VCI3M" if self.target_variable == "modis_VCI3M" else "VCI1M"
#         self.target_display = f"{self.vci_short_name} (%)"

#         self.use_class_weights = bool(cfg.get("use_class_weights", False))
#         self.drought_class_weights = cfg.get("drought_class_weights", [1.0, 1.0, 1.0, 1.0, 1.0])

#         self.monthly_aggs: bool = (
#             bool(monthly_aggs) if monthly_aggs is not None else bool(cfg.get("monthly_aggs", True))
#         )
#         self.include_dynamic_vars = (
#             list(include_dynamic_vars)
#             if include_dynamic_vars is not None
#             else cfg.get("include_dynamic_vars")
#         )
#         self.exclude_dynamic_vars = (
#             list(exclude_dynamic_vars)
#             if exclude_dynamic_vars is not None
#             else cfg.get("exclude_dynamic_vars")
#         )

#         self.use_static: bool = (
#             bool(use_static) if use_static is not None else bool(cfg.get("use_static", True))
#         )
#         self.include_static_vars = (
#             list(include_static_vars)
#             if include_static_vars is not None
#             else cfg.get("include_static_vars")
#         )
#         self.exclude_static_vars = (
#             list(exclude_static_vars)
#             if exclude_static_vars is not None
#             else cfg.get("exclude_static_vars")
#         )

#         resolved_tele_vars = (
#             teleconnection_vars
#             if teleconnection_vars is not None
#             else cfg.get("teleconnection_vars")
#         )
#         resolved_use_tele = (
#             use_teleconnections
#             if use_teleconnections is not None
#             else bool(cfg.get("use_teleconnections", False))
#         )
#         self.teleconnection_vars: List[str] = normalize_teleconnection_vars(
#             use_teleconnections=resolved_use_tele,
#             teleconnection_vars=resolved_tele_vars,
#         )
#         self.use_teleconnections: bool = len(self.teleconnection_vars) > 0

#         self.nino_path = nino_path
#         self.dmi_path = dmi_path
#         self.teleconnection_paths = teleconnection_paths
#         ref_p = teleconn_ref_period or cfg.get("teleconn_ref_period") or ("2002-01", "2019-12")
#         self.teleconn_ref_period = tuple(ref_p)

#         self.device = torch.device(device)
#         self.counties_path = (
#             Path(counties_path)
#             if counties_path is not None
#             else self.data_path / "boundaries/kenya_counties.gpkg"
#         )
#         self.county_name_col = county_name_col
#         self._explicit_target_counties = (
#             list(target_counties) if target_counties is not None else None
#         )
#         self.target_counties: List[str] = (
#             list(target_counties)
#             if target_counties is not None
#             else list(KENYA_COUNTY_SPLIT["test"])
#         )

#         self.analysis_dir = (
#             self.data_path / "models" / self.experiment / self.model_type / "analysis"
#         )
#         self.analysis_dir.mkdir(parents=True, exist_ok=True)
#         self._all_counties_gdf, self._county_col = self._load_counties_gdf()

#         norm_path = (
#             self.data_path / "features" / self.feature_experiment / "normalizing_dict.pkl"
#         )
#         with norm_path.open("rb") as f:
#             self.norm_dict = pickle.load(f)

#     def _get_out_dir(self, split: str) -> Path:
#         out_dir = self.analysis_dir if split == "test" else self.analysis_dir / split
#         out_dir.mkdir(parents=True, exist_ok=True)
#         return out_dir

#     def _build_dataloader(self, split: str, batch_size: int = 1024) -> EALSTMDataLoader:
#         return EALSTMDataLoader(
#             data_path=self.data_path,
#             mode=split,
#             experiment=self.feature_experiment,
#             batch_size=batch_size,
#             shuffle=False,
#             monthly_aggs=self.monthly_aggs,
#             include_dynamic_vars=self.include_dynamic_vars,
#             exclude_dynamic_vars=self.exclude_dynamic_vars,
#             use_static=self.use_static,
#             include_static_vars=self.include_static_vars,
#             exclude_static_vars=self.exclude_static_vars,
#             dummy_static_ones=False,
#             use_teleconnections=self.use_teleconnections,
#             teleconnection_vars=self.teleconnection_vars,
#             nino_path=self.nino_path,
#             dmi_path=self.dmi_path,
#             teleconnection_paths=self.teleconnection_paths,
#             teleconn_ref_period=self.teleconn_ref_period,
#             device=str(self.device),
#         )

#     def _load_counties_gdf(self) -> Tuple[Optional[gpd.GeoDataFrame], Optional[str]]:
#         if self.counties_path is None or not self.counties_path.exists():
#             print(f"[Warning] County boundary file not found: {self.counties_path}")
#             return None, None

#         gdf = gpd.read_file(self.counties_path)
#         if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
#             gdf = gdf.to_crs(epsg=4326)

#         col = self.county_name_col
#         if col is None or col not in gdf.columns:
#             candidates = [
#                 "adm1_name",
#                 "ADM1_EN",
#                 "NAME_1",
#                 "COUNTY",
#                 "County",
#                 "county",
#                 "NAME",
#                 "name",
#             ]
#             col = next((c for c in candidates if c in gdf.columns), gdf.columns[0])
#             self.county_name_col = col

#         gdf[col] = gdf[col].astype(str).str.strip()
#         print(f"Loaded {len(gdf)} county polygon(s) from {self.counties_path} (column: '{col}').")
#         return gdf, col

#     def _match_county_geometries(self, county_names: List[str]) -> Dict[str, shapely.Geometry]:
#         if self._all_counties_gdf is None or self._county_col is None:
#             return {}

#         def _norm(s: str) -> str:
#             return "".join(ch.lower() for ch in str(s) if ch.isalnum())

#         lookup = {_norm(val): idx for idx, val in self._all_counties_gdf[self._county_col].items()}
#         matched: Dict[str, shapely.Geometry] = {}
#         for req_name in county_names:
#             key = _norm(req_name)
#             if key in lookup:
#                 matched[req_name] = self._all_counties_gdf.loc[lookup[key]].geometry
#             else:
#                 print(
#                     f"[Warning] County '{req_name}' not found in {self.counties_path.name}."
#                 )
#         return matched

#     def _denormalize_target(self, arr: np.ndarray) -> np.ndarray:
#         if self.target_variable in self.norm_dict:
#             mean = self.norm_dict[self.target_variable]["mean"]
#             std = self.norm_dict[self.target_variable]["std"]
#             return arr * std + mean
#         return arr

#     def _evaluate_drought_classes(
#         self, obs_cls: np.ndarray, pred_cls: np.ndarray, out_dir: Path
#     ) -> pd.DataFrame:
#         prec, rec, f1, supp = precision_recall_fscore_support(
#             obs_cls, pred_cls, labels=[0, 1, 2, 3, 4], zero_division=0
#         )
#         total = max(1, len(obs_cls))
#         class_df = pd.DataFrame({
#             "NDMA_Class": NDMA_LABELS,
#             "Precision%": np.round(prec * 100.0, 1),
#             "Recall%": np.round(rec * 100.0, 1),
#             "F1_Score%": np.round(f1 * 100.0, 1),
#             "Pixel_Months": supp.astype(int),
#             "Obs_Share%": np.round(supp / total * 100.0, 1),
#         })
#         class_df.to_csv(out_dir / "ndma_class_metrics.csv", index=False)

#         print(
#             f"\n=== [{self.model_type.upper()} - {self.vci_short_name} (Lead {self.forecast_horizon}m)] "
#             f"Per-Class NDMA Drought Performance ==="
#         )
#         print(class_df.to_string(index=False))
#         print()
#         return class_df

#     def evaluate_test_set(
#         self,
#         model: nn.Module,
#         split: str = "test",
#         save_predictions: bool = True,
#         show_plots: bool = False,
#     ) -> Dict[str, Any]:
#         model.eval()
#         out_dir = self._get_out_dir(split)
#         eval_dir = self.data_path / "features" / self.feature_experiment / split
#         if not eval_dir.exists():
#             raise FileNotFoundError(
#                 f"Split directory '{split}' does not exist at {eval_dir}."
#             )

#         eval_folders = sorted(
#             [
#                 f
#                 for f in eval_dir.iterdir()
#                 if (f / "x.nc").exists() and (f / "y.nc").exists()
#             ],
#             key=lambda p: tuple(map(int, p.name.split("_"))),
#         )
#         if not eval_folders:
#             raise FileNotFoundError(f"No (x.nc, y.nc) folders found in {eval_dir}")

#         active_counties = (
#             self._explicit_target_counties
#             if self._explicit_target_counties is not None
#             else list(KENYA_COUNTY_SPLIT.get(split, KENYA_COUNTY_SPLIT["test"]))
#         )
#         county_geoms = self._match_county_geometries(active_counties)

#         loader = self._build_dataloader(split=split, batch_size=1024)

#         with xr.open_dataset(eval_folders[0] / "x.nc") as ref_x:
#             if "forecast_horizon" in ref_x.attrs:
#                 self.forecast_horizon = int(ref_x.attrs["forecast_horizon"])
#             lats = ref_x.lat.values
#             lons = ref_x.lon.values

#         n_t = len(eval_folders)
#         n_lat, n_lon = len(lats), len(lons)
#         lon_grid, lat_grid = np.meshgrid(lons, lats)
#         flat_lons = lon_grid.flatten()
#         flat_lats = lat_grid.flatten()

#         county_masks_2d: Dict[str, np.ndarray] = {}
#         for cname, geom in county_geoms.items():
#             if hasattr(shapely, "contains_xy"):
#                 mask_flat = shapely.contains_xy(geom, flat_lons, flat_lats)
#             else:
#                 pts = gpd.GeoSeries(
#                     gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                 )
#                 mask_flat = pts.within(geom).to_numpy()
#             county_masks_2d[cname] = mask_flat.reshape(n_lat, n_lon)

#         obs_grid_3d = np.full((n_t, n_lat, n_lon), np.nan, dtype=np.float64)
#         pred_grid_3d = np.full((n_t, n_lat, n_lon), np.nan, dtype=np.float64)
#         eval_times: List[pd.Timestamp] = []

#         with torch.no_grad():
#             for t_idx, folder in enumerate(eval_folders):
#                 yr, mo = map(int, folder.name.split("_"))
#                 eval_times.append(pd.Timestamp(year=yr, month=mo, day=1))

#                 data = loader._extract_pairs(folder)
#                 if data.historical.shape[0] == 0:
#                     continue

#                 x_d = torch.from_numpy(data.historical).float().to(self.device)
#                 x_s = torch.from_numpy(data.static).float().to(self.device)
#                 preds_norm = model(x_d, x_s).cpu().numpy().squeeze(-1)

#                 obs = self._denormalize_target(data.y.squeeze(-1))
#                 pred = self._denormalize_target(preds_norm)

#                 lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
#                 lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
#                 obs_grid_3d[t_idx, lat_idx, lon_idx] = obs
#                 pred_grid_3d[t_idx, lat_idx, lon_idx] = pred

#         time_index = pd.DatetimeIndex(eval_times, name="time")

#         # ------------------------------------------------------------------
#         # 1. Global Multi-Aggregation Metrics (Pooled vs Pixel vs Time vs TS)
#         # ------------------------------------------------------------------
#         obs_2d = obs_grid_3d.reshape(n_t, -1)
#         pred_2d = pred_grid_3d.reshape(n_t, -1)
#         global_summary, px_arrays, _ = compute_metric_suite(obs_2d, pred_2d)

#         agg_labels = [
#             ("pooled", "Pooled (pixel-month)"),
#             ("pixel_mean", "Per-Pixel Mean (Lees et al. style)"),
#             ("pixel_median", "Per-Pixel Median"),
#             ("time_mean", "Per-Month Mean"),
#             ("spatial_mean_ts", "Spatial-Mean Time Series (Old county style)"),
#         ]
#         global_rows = []
#         for key, display in agg_labels:
#             m = global_summary[key]
#             global_rows.append({
#                 "Aggregation": display,
#                 "RMSE": round(m["RMSE"], 3),
#                 "MAE": round(m["MAE"], 3),
#                 "Bias": round(m["Bias"], 3),
#                 "NSE": round(m["NSE"], 3),
#                 "EVS": round(m["EVS"], 3),
#                 "r": round(m["r"], 3),
#                 "N_Units": m["N"],
#                 "N_Var_Valid": m.get("N_Var_Valid", m["N"]),
#             })
#         global_metrics_df = pd.DataFrame(global_rows)
#         global_metrics_df.to_csv(out_dir / "global_metrics.csv", index=False)

#         valid_global = np.isfinite(obs_2d) & np.isfinite(pred_2d)
#         obs_vec = obs_2d[valid_global]
#         pred_vec = pred_2d[valid_global]

#         obs_cls = classify_ndma_vci(obs_vec)
#         pred_cls = classify_ndma_vci(pred_vec)
#         exact_acc = float(accuracy_score(obs_cls, pred_cls) * 100.0)
#         within_one_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)

#         print(
#             f"\n=== [{self.model_type.upper()} - {self.vci_short_name} "
#             f"({split.upper()}, Lead {self.forecast_horizon}m, {len(obs_vec):,} pixel-months)] "
#             f"Global Metrics Comparison ==="
#         )
#         print(global_metrics_df.to_string(index=False))
#         print(
#             f"NDMA Classification -> Exact Acc: {exact_acc:.1f}% | "
#             f"Within +/-1 Class: {within_one_acc:.1f}%\n"
#             f"(Note: standard NSE equals R² relative to each subset's observed mean; "
#             f"EVS - NSE measures squared mean-bias penalty; Bias = pred - obs.)"
#         )

#         class_metrics_df = self._evaluate_drought_classes(obs_cls, pred_cls, out_dir)
#         self._plot_confusion_matrix(obs_cls, pred_cls, exact_acc, within_one_acc, out_dir, show_plots)
#         self._plot_scatter(obs_vec, pred_vec, global_summary, out_dir, show_plots)
#         self._plot_pixel_cdf(px_arrays, global_summary, out_dir, show_plots)

#         pixel_metrics_ds = xr.Dataset(
#             {
#                 "pixel_rmse": (("lat", "lon"), px_arrays["rmse"].reshape(n_lat, n_lon)),
#                 "pixel_mae": (("lat", "lon"), px_arrays["mae"].reshape(n_lat, n_lon)),
#                 "pixel_bias": (("lat", "lon"), px_arrays["bias"].reshape(n_lat, n_lon)),
#                 "pixel_nse": (("lat", "lon"), px_arrays["nse"].reshape(n_lat, n_lon)),
#                 "pixel_evs": (("lat", "lon"), px_arrays["evs"].reshape(n_lat, n_lon)),
#                 "pixel_r": (("lat", "lon"), px_arrays["r"].reshape(n_lat, n_lon)),
#                 "pixel_n_months": (("lat", "lon"), px_arrays["n"].reshape(n_lat, n_lon).astype(np.int32)),
#             },
#             coords={"lat": lats, "lon": lons},
#             attrs={
#                 "experiment": self.experiment,
#                 "model_type": self.model_type,
#                 "target_variable": self.target_variable,
#                 "forecast_horizon": int(self.forecast_horizon),
#                 "split": split,
#             },
#         )
#         pixel_metrics_ds.to_netcdf(out_dir / "pixel_metrics.nc")

#         # ------------------------------------------------------------------
#         # 2. County-Level Metrics (Old Spatial-Mean TS + All New Variants)
#         # ------------------------------------------------------------------
#         county_metrics_df, county_df = self.evaluate_counties(
#             obs_grid_3d=obs_grid_3d,
#             pred_grid_3d=pred_grid_3d,
#             eval_times=time_index,
#             county_masks_2d=county_masks_2d,
#             target_counties=active_counties,
#             out_dir=out_dir,
#             show_plots=show_plots,
#         )

#         self._plot_rmse_comparison(global_summary, county_metrics_df, out_dir, show_plots)

#         obs_da = xr.DataArray(
#             obs_grid_3d,
#             coords={"time": time_index, "lat": lats, "lon": lons},
#             dims=("time", "lat", "lon"),
#             name=f"obs_{self.target_variable}",
#         )
#         pred_da = xr.DataArray(
#             pred_grid_3d,
#             coords={"time": time_index, "lat": lats, "lon": lons},
#             dims=("time", "lat", "lon"),
#             name=f"pred_{self.target_variable}",
#         )
#         if save_predictions:
#             xr.Dataset({"obs": obs_da, "pred": pred_da}).to_netcdf(
#                 out_dir / "eval_predictions.nc"
#             )

#         print(f"Saved evaluation outputs & figures -> {out_dir}")

#         pooled = global_summary["pooled"]
#         return {
#             "model_type": self.model_type,
#             "experiment": self.experiment,
#             "feature_experiment": self.feature_experiment,
#             "split": split,
#             "forecast_horizon": self.forecast_horizon,
#             "target_variable": self.target_variable,
#             "use_class_weights": self.use_class_weights,
#             "drought_class_weights": self.drought_class_weights,
#             "active_dynamic_vars": loader.active_dynamic_vars,
#             "active_static_vars": loader.active_static_vars,
#             "teleconnection_vars": loader.teleconnection_vars,
#             "rmse": pooled["RMSE"],
#             "rmse_pooled": pooled["RMSE"],
#             "rmse_pixel_mean": global_summary["pixel_mean"]["RMSE"],
#             "rmse_pixel_median": global_summary["pixel_median"]["RMSE"],
#             "rmse_time_mean": global_summary["time_mean"]["RMSE"],
#             "rmse_spatial_mean_ts": global_summary["spatial_mean_ts"]["RMSE"],
#             "mae": pooled["MAE"],
#             "mae_pixel_mean": global_summary["pixel_mean"]["MAE"],
#             "bias": pooled["Bias"],
#             "nse": pooled["NSE"],
#             "nse_pixel_mean": global_summary["pixel_mean"]["NSE"],
#             "r2": pooled["NSE"],
#             "evs": pooled["EVS"],
#             "evs_pixel_mean": global_summary["pixel_mean"]["EVS"],
#             "r": pooled["r"],
#             "r_pixel_mean": global_summary["pixel_mean"]["r"],
#             "class_acc": exact_acc,
#             "within_one_acc": within_one_acc,
#             "global_metrics": global_metrics_df,
#             "global_summary": global_summary,
#             "class_metrics": class_metrics_df,
#             "county_metrics": county_metrics_df,
#             "county_df": county_df,
#             "pixel_metrics": pixel_metrics_ds,
#             "obs_grid": obs_da,
#             "pred_grid": pred_da,
#             "analysis_dir": out_dir,
#         }

#     def evaluate_counties(
#         self,
#         obs_grid_3d: np.ndarray,
#         pred_grid_3d: np.ndarray,
#         eval_times: pd.DatetimeIndex,
#         county_masks_2d: Dict[str, np.ndarray],
#         target_counties: List[str],
#         out_dir: Path,
#         show_plots: bool = False,
#     ) -> Tuple[pd.DataFrame, pd.DataFrame]:
#         counties = [c for c in target_counties if c in county_masks_2d]
#         if not counties:
#             print("[Warning] No matching county masks available for evaluation.")
#             return pd.DataFrame(), pd.DataFrame()

#         ts_records: List[Dict[str, Any]] = []
#         metrics_rows: List[Dict[str, Any]] = []

#         for cname in counties:
#             mask_2d = county_masks_2d[cname]
#             c_obs_2d = obs_grid_3d[:, mask_2d]    # (T, N_c)
#             c_pred_2d = pred_grid_3d[:, mask_2d]  # (T, N_c)
#             c_valid = np.isfinite(c_obs_2d) & np.isfinite(c_pred_2d)
#             if not c_valid.any():
#                 continue

#             c_summary, _, _ = compute_metric_suite(c_obs_2d, c_pred_2d)
#             p = c_summary["pooled"]
#             pm = c_summary["pixel_mean"]
#             pmd = c_summary["pixel_median"]
#             tm = c_summary["time_mean"]
#             sts = c_summary["spatial_mean_ts"]

#             n_px_per_month = c_valid.sum(axis=1)
#             active_months = n_px_per_month > 0
#             for t_idx in np.where(active_months)[0]:
#                 v_t = c_valid[t_idx]
#                 ts_records.append({
#                     "county": cname,
#                     "date": eval_times[t_idx],
#                     "obs": float(np.mean(c_obs_2d[t_idx, v_t])),
#                     "pred": float(np.mean(c_pred_2d[t_idx, v_t])),
#                     "n_pixels": int(n_px_per_month[t_idx]),
#                 })

#             metrics_rows.append({
#                 "County": cname,
#                 "Zone": COUNTY_AEZ_MAP.get(cname, "Sub-Humid/Humid"),
#                 "Avg_Pixels": round(float(n_px_per_month[active_months].mean()), 1),
#                 "Months": int(active_months.sum()),
#                 "Pixel_Months": int(p["N"]),
#                 # Period-mean obs/pred across monthly county averages (pred - obs = Bias_Spatial_Mean_TS)
#                 "Obs_Mean_TS": round(sts["Obs_Mean"], 3),
#                 "Pred_Mean_TS": round(sts["Pred_Mean"], 3),
#                 # --- RMSE variants side by side ---
#                 "RMSE_Spatial_Mean_TS": round(sts["RMSE"], 3),
#                 "RMSE_Pixel_Mean": round(pm["RMSE"], 3),
#                 "RMSE_Pixel_Median": round(pmd["RMSE"], 3),
#                 "RMSE_Time_Mean": round(tm["RMSE"], 3),
#                 "RMSE_Pooled": round(p["RMSE"], 3),
#                 # --- MAE variants ---
#                 "MAE_Spatial_Mean_TS": round(sts["MAE"], 3),
#                 "MAE_Pixel_Mean": round(pm["MAE"], 3),
#                 "MAE_Pooled": round(p["MAE"], 3),
#                 # --- Bias variants (pred - obs) ---
#                 "Bias_Spatial_Mean_TS": round(sts["Bias"], 3),
#                 "Bias_Pixel_Mean": round(pm["Bias"], 3),
#                 "Bias_Pooled": round(p["Bias"], 3),
#                 # --- NSE (= R²) variants ---
#                 "NSE_Spatial_Mean_TS": round(sts["NSE"], 3),
#                 "NSE_Pixel_Mean": round(pm["NSE"], 3),
#                 "NSE_Pixel_Median": round(pmd["NSE"], 3),
#                 "NSE_Pooled": round(p["NSE"], 3),
#                 # --- EVS variants ---
#                 "EVS_Spatial_Mean_TS": round(sts["EVS"], 3),
#                 "EVS_Pixel_Mean": round(pm["EVS"], 3),
#                 "EVS_Pooled": round(p["EVS"], 3),
#                 # --- Pearson r variants ---
#                 "r_Spatial_Mean_TS": round(sts["r"], 3),
#                 "r_Pixel_Mean": round(pm["r"], 3),
#                 "r_Pooled": round(p["r"], 3),
#             })

#         county_df = pd.DataFrame(ts_records)
#         metrics_df = pd.DataFrame(metrics_rows)
#         if metrics_df.empty:
#             print("[Warning] Counties had zero finite pixel-month pairs in this split.")
#             return metrics_df, county_df

#         county_df.to_csv(out_dir / "county_timeseries.csv", index=False)
#         metrics_df.to_csv(out_dir / "county_metrics.csv", index=False)

#         # Table 1: Exact previous `evaluation_vci.py` county formula (monthly spatial-mean TS)
#         legacy_cols = [
#             "County",
#             "Zone",
#             "RMSE_Spatial_Mean_TS",
#             "MAE_Spatial_Mean_TS",
#             "Bias_Spatial_Mean_TS",
#             "NSE_Spatial_Mean_TS",
#             "EVS_Spatial_Mean_TS",
#             "r_Spatial_Mean_TS",
#             "Obs_Mean_TS",
#             "Pred_Mean_TS",
#             "Avg_Pixels",
#             "Months",
#         ]
#         legacy_df = metrics_df[legacy_cols].rename(columns={
#             "RMSE_Spatial_Mean_TS": "RMSE",
#             "MAE_Spatial_Mean_TS": "MAE",
#             "Bias_Spatial_Mean_TS": "Bias",
#             "NSE_Spatial_Mean_TS": "R2_NSE",
#             "EVS_Spatial_Mean_TS": "EVS",
#             "r_Spatial_Mean_TS": "r",
#             "Obs_Mean_TS": "Obs_Mean",
#             "Pred_Mean_TS": "Pred_Mean",
#         })
#         legacy_df.to_csv(out_dir / "county_metrics_legacy_ts.csv", index=False)

#         print(
#             f"\n=== [{self.model_type.upper()} - {self.vci_short_name} (Lead {self.forecast_horizon}m)] "
#             f"County Metrics — Monthly Spatial-Mean TS (Exact Match to Previous VCI Script) ==="
#         )
#         print(legacy_df.to_string(index=False))

#         # Table 2: Side-by-side comparison across county aggregation methods
#         compare_cols = [
#             "County",
#             "Zone",
#             "RMSE_Spatial_Mean_TS",
#             "RMSE_Pixel_Mean",
#             "RMSE_Pixel_Median",
#             "RMSE_Pooled",
#             "MAE_Pooled",
#             "NSE_Pooled",
#             "EVS_Pooled",
#             "r_Pooled",
#         ]
#         print(
#             f"\n=== [{self.model_type.upper()} - {self.vci_short_name} (Lead {self.forecast_horizon}m)] "
#             f"County Metrics — Aggregation Comparison (All variants in county_metrics.csv) ==="
#         )
#         print(metrics_df[compare_cols].to_string(index=False))

#         w = metrics_df["Pixel_Months"].to_numpy(dtype=np.float64)
#         w = w / w.sum()
#         print(
#             f"\nCounty Unweighted Mean RMSE -> "
#             f"Spatial-Mean TS: {metrics_df['RMSE_Spatial_Mean_TS'].mean():.3f} | "
#             f"Pixel Mean: {metrics_df['RMSE_Pixel_Mean'].mean():.3f} | "
#             f"Pooled: {metrics_df['RMSE_Pooled'].mean():.3f}"
#         )
#         print(
#             f"County RMSE_Pooled -> "
#             f"Pixel-Weighted Mean: {np.sum(w * metrics_df['RMSE_Pooled'].to_numpy()):.3f} | "
#             f"Exact Pooled Across Counties: "
#             f"{np.sqrt(np.sum(w * (metrics_df['RMSE_Pooled'].to_numpy() ** 2))):.3f}\n"
#         )

#         self._plot_county_timeseries(county_df, metrics_df, out_dir, show_plots)
#         return metrics_df, county_df

#     def compute_shap_ranking(
#         self,
#         model: nn.Module,
#         feature_names: Optional[List[str]] = None,
#         num_samples: int = 200,
#         include_month_onehot: bool = False,
#         split: str = "test",
#         show_plots: bool = False,
#     ) -> pd.DataFrame:
#         if shap is None:
#             raise ImportError("Install `shap` (`pip install shap`) to run SHAP attribution.")

#         out_dir = self._get_out_dir(split)
#         eval_dir = self.data_path / "features" / self.feature_experiment / split
#         eval_folders = sorted([
#             f
#             for f in eval_dir.iterdir()
#             if (f / "x.nc").exists() and (f / "y.nc").exists()
#         ])

#         loader = self._build_dataloader(split=split, batch_size=512)

#         target_pool = max(num_samples * 2, 400)
#         per_month_cap = max(12, int(np.ceil(target_pool / max(1, len(eval_folders)))))
#         rng = np.random.default_rng(42)

#         xd_chunks, xs_chunks = [], []
#         for folder in eval_folders:
#             data = loader._extract_pairs(folder)
#             n_avail = data.historical.shape[0]
#             if n_avail == 0:
#                 continue
#             take = min(per_month_cap, n_avail)
#             idx = rng.choice(n_avail, size=take, replace=False)
#             xd_chunks.append(torch.from_numpy(data.historical[idx]).float())
#             xs_chunks.append(torch.from_numpy(data.static[idx]).float())

#         xd_all = torch.cat(xd_chunks, dim=0)
#         xs_all = torch.cat(xs_chunks, dim=0)

#         perm = rng.choice(
#             xd_all.shape[0], size=min(target_pool, xd_all.shape[0]), replace=False
#         )
#         n_bg = min(100, len(perm) // 2)
#         n_eval = min(num_samples, len(perm) - n_bg)

#         xd_bg = xd_all[perm[:n_bg]].to(self.device)
#         xs_bg = xs_all[perm[:n_bg]].to(self.device)
#         xd_ev = xd_all[perm[n_bg : n_bg + n_eval]].to(self.device)
#         xs_ev = xs_all[perm[n_bg : n_bg + n_eval]].to(self.device)

#         seq_len = xd_ev.shape[1]
#         dynamic_dim = xd_ev.shape[-1]
#         if feature_names is not None and len(feature_names) >= dynamic_dim:
#             dyn_names = list(feature_names[:dynamic_dim])
#             is_month = np.array([n.lower().startswith("month") for n in dyn_names], dtype=bool)
#         else:
#             dyn_names, is_month = loader.get_dynamic_feature_names(include_month_onehot=True)
#             dyn_names = dyn_names[:dynamic_dim]
#             is_month = is_month[:dynamic_dim]

#         model.eval()
#         wrapper_bg = DynamicSHAPWrapper(model, xs_bg)
#         explainer = shap.GradientExplainer(wrapper_bg, xd_bg)
#         wrapper_bg.x_static_fixed = xs_ev

#         cudnn_ctx = (
#             torch.backends.cudnn.flags(enabled=False)
#             if self.device.type == "cuda"
#             else nullcontext()
#         )
#         with cudnn_ctx:
#             shap_vals = explainer.shap_values(xd_ev)

#         if isinstance(shap_vals, list):
#             shap_vals = shap_vals[0]
#         if shap_vals.ndim == 4:
#             shap_vals = shap_vals.squeeze(-1)

#         mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 1))
#         df = pd.DataFrame({
#             "feature": dyn_names,
#             "mean_abs_shap": mean_abs_shap,
#             "is_month_onehot": is_month,
#         })
#         if not include_month_onehot:
#             df = df[~df["is_month_onehot"]].copy()

#         df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
#         df.to_csv(out_dir / "shap_dynamic_ranking.csv", index=False)

#         top_pairs = [
#             (row["feature"], round(float(row["mean_abs_shap"]), 4))
#             for _, row in df.head(5).iterrows()
#         ]
#         print(
#             f"[{self.model_type.upper()} - {self.vci_short_name} (Lead {self.forecast_horizon}m)] "
#             f"Dynamic SHAP Top 5: {top_pairs}"
#         )

#         plot_df = df.iloc[::-1]
#         colors = [
#             "#D97706" if f in ("Niño 3.4", "DMI")
#             else "#0D9488" if "Spatial Mean" in f
#             else "#1D4ED8"
#             for f in plot_df["feature"]
#         ]
#         fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
#         bars = ax.barh(plot_df["feature"], plot_df["mean_abs_shap"], color=colors, height=0.72)
#         ax.set_xlabel(
#             f"Mean |SHAP Value| Across {seq_len} Antecedent Timesteps (Lead {self.forecast_horizon}m)",
#             fontsize=10,
#         )
#         ax.set_title(
#             f"Dynamic Feature Importance ({self.model_type.upper()} — {self.vci_short_name}, "
#             f"{self.forecast_horizon}-Mo Lead SHAP)",
#             fontsize=11.8,
#             fontweight="bold",
#         )
#         ax.grid(axis="x", linestyle=":", alpha=0.5)

#         max_val = max(float(plot_df["mean_abs_shap"].max()), 1e-8)
#         for bar in bars:
#             w = bar.get_width()
#             ax.text(
#                 w + max_val * 0.012,
#                 bar.get_y() + bar.get_height() / 2,
#                 f"{w:.4f}",
#                 va="center",
#                 fontsize=8.2,
#                 color="#1F2937",
#             )
#         ax.set_xlim(0, max_val * 1.14)
#         fig.tight_layout()
#         _finalize_figure(fig, out_dir / "shap_importance_ranking.png", show_plots)
#         return df

#     def _plot_county_timeseries(
#         self,
#         county_df: pd.DataFrame,
#         metrics_df: pd.DataFrame,
#         out_dir: Path,
#         show_plots: bool = False,
#     ) -> None:
#         counties = metrics_df["County"].tolist()
#         n_c = len(counties)
#         ncols = 2 if n_c > 1 else 1
#         nrows = int(np.ceil(n_c / ncols))
#         fig, axes = plt.subplots(
#             nrows, ncols, figsize=(15, 3.6 * nrows), dpi=200, sharex=True
#         )
#         axes_flat = np.atleast_1d(axes).flatten()

#         for idx, cname in enumerate(counties):
#             ax = axes_flat[idx]
#             sub = county_df[county_df["county"] == cname].sort_values("date")
#             row_m = metrics_df[metrics_df["County"] == cname].iloc[0]

#             ax.axhspan(0, 10, color="#991B1B", alpha=0.10)
#             ax.axhspan(10, 20, color="#DC2626", alpha=0.08)
#             ax.axhspan(20, 35, color="#F59E0B", alpha=0.08)
#             ax.axhline(35, color="#B45309", linestyle=":", linewidth=0.9, alpha=0.7)

#             ax.plot(
#                 sub["date"],
#                 sub["obs"],
#                 color="#111827",
#                 linewidth=1.8,
#                 marker="o",
#                 markersize=3.2,
#                 label=f"Observed {self.target_display}",
#             )
#             ax.plot(
#                 sub["date"],
#                 sub["pred"],
#                 color="#2563EB",
#                 linewidth=1.8,
#                 linestyle="--",
#                 marker="s",
#                 markersize=3.0,
#                 label=f"{self.model_type.upper()} Forecast ({self.forecast_horizon}-mo)",
#             )
#             ax.set_title(
#                 f"{cname} ({row_m['Zone']})  |  RMSE = {row_m['RMSE_Spatial_Mean_TS']:.2f}  |  "
#                 f"$R^2$/NSE = {row_m['NSE_Spatial_Mean_TS']:.3f}  |  EVS = {row_m['EVS_Spatial_Mean_TS']:.3f}\n"
#                 f"(Pixel Mean RMSE = {row_m['RMSE_Pixel_Mean']:.2f} | "
#                 f"Pooled RMSE = {row_m['RMSE_Pooled']:.2f} | Bias = {row_m['Bias_Spatial_Mean_TS']:+.2f})",
#                 fontsize=9.1,
#                 fontweight="bold",
#             )
#             ax.set_ylabel(self.target_display)
#             ax.grid(True, linestyle=":", alpha=0.45)
#             ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
#             ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
#             if idx == 0:
#                 ax.legend(loc="upper left", fontsize=8.2, frameon=True)

#         for extra_ax in axes_flat[n_c:]:
#             extra_ax.set_visible(False)

#         fig.suptitle(
#             f"[{self.model_type.upper()} | {self.forecast_horizon}-Mo Lead] "
#             f"Polygon-Aggregated County {self.target_display} Forecasts vs. Observations",
#             fontsize=12.5,
#             fontweight="bold",
#             y=1.01,
#         )
#         fig.tight_layout()
#         _finalize_figure(fig, out_dir / "county_timeseries.png", show_plots)

#     def _plot_rmse_comparison(
#         self,
#         global_summary: Dict[str, Dict[str, float]],
#         county_metrics_df: pd.DataFrame,
#         out_dir: Path,
#         show_plots: bool = False,
#     ) -> None:
#         fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=220)

#         labels = [
#             "Spatial-Mean\nTS (Old)",
#             "Per-Pixel\nMedian",
#             "Per-Pixel\nMean",
#             "Per-Month\nMean",
#             "Pooled\n(pixel-mo)",
#         ]
#         vals = [
#             global_summary["spatial_mean_ts"]["RMSE"],
#             global_summary["pixel_median"]["RMSE"],
#             global_summary["pixel_mean"]["RMSE"],
#             global_summary["time_mean"]["RMSE"],
#             global_summary["pooled"]["RMSE"],
#         ]
#         colors = ["#64748B", "#0D9488", "#2563EB", "#7C3AED", "#DC2626"]
#         bars = axes[0].bar(labels, vals, color=colors, width=0.62)
#         finite_vals = [v for v in vals if np.isfinite(v)]
#         max_v = max(finite_vals) if finite_vals else 1.0
#         for bar, v in zip(bars, vals):
#             if np.isfinite(v):
#                 axes[0].text(
#                     bar.get_x() + bar.get_width() / 2,
#                     v + max_v * 0.015,
#                     f"{v:.2f}",
#                     ha="center",
#                     va="bottom",
#                     fontsize=9,
#                     fontweight="bold",
#                 )
#         axes[0].set_ylabel(f"RMSE ({self.target_display})")
#         axes[0].set_title("Global RMSE by Aggregation Method", fontweight="bold")
#         axes[0].set_ylim(0, max_v * 1.18)
#         axes[0].grid(axis="y", linestyle=":", alpha=0.45)

#         if not county_metrics_df.empty:
#             cdf = county_metrics_df.sort_values("RMSE_Pooled", ascending=True)
#             y_pos = np.arange(len(cdf))
#             h = 0.27
#             axes[1].barh(y_pos + h, cdf["RMSE_Pooled"], height=h, color="#DC2626", label="Pooled")
#             axes[1].barh(y_pos, cdf["RMSE_Pixel_Mean"], height=h, color="#2563EB", label="Per-Pixel Mean")
#             axes[1].barh(
#                 y_pos - h,
#                 cdf["RMSE_Spatial_Mean_TS"],
#                 height=h,
#                 color="#64748B",
#                 label="Spatial-Mean TS (Old Script)",
#             )
#             axes[1].set_yticks(y_pos)
#             axes[1].set_yticklabels(cdf["County"], fontsize=8.5)
#             axes[1].set_xlabel(f"RMSE ({self.target_display})")
#             axes[1].set_title("County RMSE: Pooled vs Pixel Mean vs Spatial-Mean TS", fontweight="bold")
#             axes[1].legend(fontsize=8.2, loc="lower right")
#             axes[1].grid(axis="x", linestyle=":", alpha=0.45)
#         else:
#             axes[1].axis("off")

#         fig.suptitle(
#             f"[{self.model_type.upper()} — {self.vci_short_name} | {self.forecast_horizon}-Mo Lead] "
#             "RMSE Aggregation Comparison",
#             fontsize=12,
#             fontweight="bold",
#         )
#         fig.tight_layout()
#         _finalize_figure(fig, out_dir / "rmse_comparison.png", show_plots)

#     def _plot_pixel_cdf(
#         self,
#         px_arrays: Dict[str, np.ndarray],
#         global_summary: Dict[str, Dict[str, float]],
#         out_dir: Path,
#         show_plots: bool = False,
#     ) -> None:
#         """Plot pixel-level CDFs of temporal RMSE and Pearson r (Lees et al., 2022 Fig. 4 style)."""
#         fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

#         px_rmse = np.sort(px_arrays["rmse"][np.isfinite(px_arrays["rmse"])])
#         if px_rmse.size > 0:
#             y_cdf = np.arange(1, px_rmse.size + 1) / px_rmse.size
#             axes[0].plot(px_rmse, y_cdf, color="#2563EB", linewidth=1.9)
#             axes[0].axvline(
#                 global_summary["pixel_mean"]["RMSE"],
#                 color="#0D9488",
#                 linestyle="--",
#                 label=f"Mean Pixel RMSE = {global_summary['pixel_mean']['RMSE']:.2f}",
#             )
#             axes[0].axvline(
#                 global_summary["pooled"]["RMSE"],
#                 color="#DC2626",
#                 linestyle=":",
#                 label=f"Pooled RMSE = {global_summary['pooled']['RMSE']:.2f}",
#             )
#             axes[0].set_xlabel(f"Per-Pixel Temporal RMSE ({self.target_display})")
#             axes[0].set_ylabel("Cumulative Proportion of Pixels")
#             axes[0].set_title("Pixel RMSE CDF", fontweight="bold")
#             axes[0].legend(fontsize=8.3)
#             axes[0].grid(True, linestyle=":", alpha=0.45)

#         px_r = np.sort(px_arrays["r"][np.isfinite(px_arrays["r"])])
#         if px_r.size > 0:
#             y_cdf_r = np.arange(1, px_r.size + 1) / px_r.size
#             axes[1].plot(px_r, y_cdf_r, color="#059669", linewidth=1.9)
#             axes[1].axvline(
#                 global_summary["pixel_mean"]["r"],
#                 color="#111827",
#                 linestyle="--",
#                 label=f"Mean Pixel r = {global_summary['pixel_mean']['r']:.3f}",
#             )
#             axes[1].set_xlabel("Per-Pixel Pearson r")
#             axes[1].set_ylabel("Cumulative Proportion of Pixels")
#             axes[1].set_title("Pixel Correlation (r) CDF", fontweight="bold")
#             axes[1].legend(fontsize=8.3)
#             axes[1].grid(True, linestyle=":", alpha=0.45)

#         fig.suptitle(
#             f"[{self.model_type.upper()} — {self.vci_short_name} | {self.forecast_horizon}-Mo Lead] "
#             "Pixel-Level Performance CDFs",
#             fontsize=11.8,
#             fontweight="bold",
#         )
#         fig.tight_layout()
#         _finalize_figure(fig, out_dir / "pixel_error_cdf.png", show_plots)

#     def _plot_scatter(
#         self,
#         obs: np.ndarray,
#         pred: np.ndarray,
#         global_summary: Dict[str, Dict[str, float]],
#         out_dir: Path,
#         show_plots: bool = False,
#     ) -> None:
#         lo, hi = -10.0, 120.0
#         in_bounds = (obs >= lo) & (obs <= hi) & (pred >= lo) & (pred <= hi)
#         ox, py = obs[in_bounds], pred[in_bounds]
#         p = global_summary["pooled"]
#         pm = global_summary["pixel_mean"]

#         fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=220)
#         hb = ax.hexbin(
#             ox,
#             py,
#             gridsize=55,
#             extent=(lo, hi, lo, hi),
#             cmap="viridis",
#             mincnt=1,
#             bins="log",
#         )
#         plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="log10(Pixel Count)")
#         ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.4, label="1:1 Line")
#         ax.set_xlim(lo, hi)
#         ax.set_ylim(lo, hi)
#         ax.set_aspect("equal", adjustable="box")
#         ax.set_xlabel(f"Observed {self.target_display}")
#         ax.set_ylabel(f"Predicted {self.target_display}")
#         ax.set_title(
#             f"[{self.model_type.upper()} | {self.forecast_horizon}-Mo Lead] Holdout Scatter — {self.target_display}\n"
#             f"RMSE(Pool/PxMean) = {p['RMSE']:.2f} / {pm['RMSE']:.2f} | MAE = {p['MAE']:.2f} | "
#             f"NSE = {p['NSE']:.3f} | EVS = {p['EVS']:.3f}",
#             fontsize=10.0,
#             fontweight="bold",
#         )
#         ax.legend(loc="upper left")
#         ax.grid(True, linestyle=":", alpha=0.4)
#         fig.tight_layout()
#         _finalize_figure(fig, out_dir / "scatter_obs_pred.png", show_plots)

#     def _plot_confusion_matrix(
#         self,
#         obs_cls: np.ndarray,
#         pred_cls: np.ndarray,
#         exact_acc: float,
#         within_one_acc: float,
#         out_dir: Path,
#         show_plots: bool = False,
#     ) -> None:
#         cm = (
#             confusion_matrix(
#                 obs_cls, pred_cls, labels=[0, 1, 2, 3, 4], normalize="true"
#             )
#             * 100.0
#         )
#         fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=220)
#         im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
#         plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")

#         ax.set_xticks(range(5))
#         ax.set_yticks(range(5))
#         ax.set_xticklabels(NDMA_LABELS, rotation=30, ha="right", fontsize=8.5)
#         ax.set_yticklabels(NDMA_LABELS, fontsize=8.5)
#         ax.set_xlabel("Predicted NDMA Class")
#         ax.set_ylabel("Observed NDMA Class")
#         ax.set_title(
#             f"[{self.model_type.upper()} — {self.vci_short_name} ({self.forecast_horizon}-Mo Lead)] "
#             f"NDMA Drought Confusion Matrix\n"
#             f"Exact: {exact_acc:.1f}% | Within +/-1 Class: {within_one_acc:.1f}%",
#             fontweight="bold",
#         )

#         for i in range(5):
#             for j in range(5):
#                 val = cm[i, j]
#                 ax.text(
#                     j,
#                     i,
#                     f"{val:.1f}%",
#                     ha="center",
#                     va="center",
#                     color="white" if val > 55 else "#111827",
#                     fontsize=8.5,
#                 )

#         fig.tight_layout()
#         _finalize_figure(fig, out_dir / "confusion_matrix.png", show_plots)