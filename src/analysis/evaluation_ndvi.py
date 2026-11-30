"""
src/analysis/evaluation_ndvi.py

Holdout evaluation, multi-region county polygon aggregation, Kenyan-boundary-cropped
static embedding clustering, and dynamic-only SHAP interpretability for continuous
NDVI forecasting mirroring Lees et al. (2022).
"""

from pathlib import Path
import pickle
from typing import Dict, List, Optional, Tuple, Union

import geopandas as gpd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import torch
import torch.nn as nn
import xarray as xr

try:
    import shap
except ImportError:
    shap = None

from src.models.dataloader import EALSTMDataLoader

DYNAMIC_DISPLAY_NAMES: Dict[str, str] = {
    "modis_VCI3M": "VCI3M",
    "modis_VCI": "VCI1M",
    "ndvi": "NDVI",
    "modis_ndvi": "NDVI",
    "chirps": "Precipitation",
    "precipitation": "Precipitation",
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


class DynamicSHAPWrapper(nn.Module):
    """
    Wraps EALSTMNetwork so SHAP GradientExplainer attributes predictions
    exclusively to dynamic inputs `x_d` while holding each sample's static
    attributes `x_s` fixed (mirroring Lees et al. 2022 Section 3.3 / Fig. 11).
    """

    def __init__(self, model: nn.Module, x_static_fixed: torch.Tensor):
        super().__init__()
        self.model = model
        self.x_static_fixed = x_static_fixed

    def forward(self, x_d: torch.Tensor) -> torch.Tensor:
        if x_d.shape[0] != self.x_static_fixed.shape[0]:
            x_s = self.x_static_fixed[: x_d.shape[0]]
        else:
            x_s = self.x_static_fixed
        return self.model(x_d, x_s)


class ModelEvaluator:
    def __init__(
        self,
        data_path: Union[str, Path] = Path("data"),
        target_variable: str = "ndvi",
        device: str = "cpu",
        counties_path: Optional[Union[str, Path]] = None,
        county_name_col: Optional[str] = None,
        target_counties: Optional[List[str]] = None,
        experiment: str = "one_month_forecast_NDVI",
    ):
        self.data_path = Path(data_path)
        self.experiment = experiment
        self.target_variable = target_variable
        self.device = torch.device(device)
        self.counties_path = Path(counties_path) if counties_path is not None else None
        self.county_name_col = county_name_col
        self.target_counties = target_counties or [
            "Marsabit",
            "Mandera",
            "Turkana",
            "Wajir",
        ]

        self.analysis_dir = (
            self.data_path / "models" / self.experiment / "ealstm" / "analysis"
        )
        self.analysis_dir.mkdir(parents=True, exist_ok=True)

        (
            self.all_counties_gdf,
            self.kenya_boundary,
            self.counties_gdf,
            self.county_geometries,
        ) = self._load_county_polygons()

        norm_path = (
            self.data_path / "features" / self.experiment / "normalizing_dict.pkl"
        )
        with norm_path.open("rb") as f:
            self.norm_dict = pickle.load(f)

    def _load_county_polygons(
        self,
    ) -> Tuple[
        Optional[gpd.GeoDataFrame],
        Optional[shapely.Geometry],
        Optional[gpd.GeoDataFrame],
        Dict[str, shapely.Geometry],
    ]:
        if self.counties_path is None or not self.counties_path.exists():
            print(f"[Warning] County boundary file not found: {self.counties_path}")
            return None, None, None, {}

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

        kenya_geom = (
            gdf.geometry.union_all()
            if hasattr(gdf.geometry, "union_all")
            else gdf.geometry.unary_union
        )

        def _norm_name(s: str) -> str:
            return "".join(ch.lower() for ch in str(s) if ch.isalnum())

        lookup = {_norm_name(val): idx for idx, val in gdf[col].items()}
        matched_indices = []
        county_geoms: Dict[str, shapely.Geometry] = {}

        for req_name in self.target_counties:
            key = _norm_name(req_name)
            if key in lookup:
                row = gdf.loc[lookup[key]]
                matched_indices.append(lookup[key])
                county_geoms[req_name] = row.geometry
            else:
                print(
                    f"[Warning] Requested county '{req_name}' not found in {self.counties_path.name} "
                    f"(available: {sorted(gdf[col].unique().tolist())})"
                )

        target_gdf = gdf.loc[matched_indices].copy() if matched_indices else None
        print(
            f"Loaded {len(gdf)} polygon(s) from {self.counties_path} "
            f"(column: '{col}', CRS: {gdf.crs}); matched {len(county_geoms)} target counties."
        )
        return gdf, kenya_geom, target_gdf, county_geoms

    def _denormalize_target(self, arr: np.ndarray) -> np.ndarray:
        if self.target_variable in self.norm_dict:
            mean = self.norm_dict[self.target_variable]["mean"]
            std = self.norm_dict[self.target_variable]["std"]
            return arr * std + mean
        return arr

    def _resolve_dynamic_names(
        self, sample_x_path: Path, dynamic_dim: int
    ) -> Tuple[List[str], np.ndarray]:
        with xr.open_dataset(sample_x_path) as x_ds:
            raw_dyn_vars = [v for v in x_ds.data_vars if v != "spatial_ref"]

        n_base = len(raw_dyn_vars)
        n_month = 11
        names: List[str] = []
        is_month: List[bool] = []

        if dynamic_dim == 2 * n_base + n_month:
            for v in raw_dyn_vars:
                label = DYNAMIC_DISPLAY_NAMES.get(v, v)
                names.append(label)
                is_month.append(False)
                names.append(f"Spatial Mean {label}")
                is_month.append(False)
        elif dynamic_dim == n_base + n_month:
            for v in raw_dyn_vars:
                label = DYNAMIC_DISPLAY_NAMES.get(v, v)
                names.append(label)
                is_month.append(False)
        else:
            cont_dim = max(0, dynamic_dim - n_month)
            for i in range(cont_dim):
                names.append(f"Dynamic Feature {i + 1}")
                is_month.append(False)

        for m in range(1, n_month + 1):
            names.append(f"Month {m}")
            is_month.append(True)

        return names[:dynamic_dim], np.array(is_month[:dynamic_dim], dtype=bool)

    def evaluate_test_set(self, model: nn.Module) -> Dict[str, object]:
        model.eval()
        test_dir = self.data_path / "features" / self.experiment / "test"
        test_folders = sorted([
            f
            for f in test_dir.iterdir()
            if (f / "x.nc").exists() and (f / "y.nc").exists()
        ])

        loader = EALSTMDataLoader(
            data_path=self.data_path,
            mode="test",
            experiment=self.experiment,
            batch_size=1024,
            shuffle=False,
            device=str(self.device),
        )

        all_obs, all_pred = [], []
        county_records: List[Dict[str, object]] = []

        county_masks: Dict[str, np.ndarray] = {}
        with xr.open_dataset(test_folders[0] / "x.nc") as ref_x:
            lats = ref_x.lat.values
            lons = ref_x.lon.values
            lon_grid, lat_grid = np.meshgrid(lons, lats)
            flat_lons = lon_grid.flatten()
            flat_lats = lat_grid.flatten()

            for cname, geom in self.county_geometries.items():
                if hasattr(shapely, "contains_xy"):
                    mask = shapely.contains_xy(geom, flat_lons, flat_lats)
                else:
                    pts = gpd.GeoSeries(
                        gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
                    )
                    mask = pts.within(geom).to_numpy()
                county_masks[cname] = mask

        with torch.no_grad():
            for folder in test_folders:
                data = loader._extract_pairs(folder)
                if data.historical.shape[0] == 0:
                    continue

                x_d = torch.from_numpy(data.historical).float().to(self.device)
                x_s = torch.from_numpy(data.static).float().to(self.device)
                preds_norm = model(x_d, x_s).cpu().numpy().squeeze(-1)

                obs = self._denormalize_target(data.y.squeeze(-1))
                pred = self._denormalize_target(preds_norm)

                all_obs.append(obs)
                all_pred.append(pred)

                if county_masks:
                    yr, mo = map(int, folder.name.split("_"))
                    dt = pd.Timestamp(year=yr, month=mo, day=1)
                    full_obs = np.full(flat_lats.shape, np.nan, dtype=np.float64)
                    full_pred = np.full(flat_lats.shape, np.nan, dtype=np.float64)
                    lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
                    lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
                    flat_idx = lat_idx * len(lons) + lon_idx
                    full_obs[flat_idx] = obs
                    full_pred[flat_idx] = pred

                    for cname, cmask in county_masks.items():
                        valid_c = cmask & np.isfinite(full_obs) & np.isfinite(full_pred)
                        if valid_c.any():
                            county_records.append({
                                "county": cname,
                                "date": dt,
                                "obs": float(np.mean(full_obs[valid_c])),
                                "pred": float(np.mean(full_pred[valid_c])),
                                "n_pixels": int(valid_c.sum()),
                            })

        obs_vec = np.concatenate(all_obs)
        pred_vec = np.concatenate(all_pred)

        rmse = float(np.sqrt(mean_squared_error(obs_vec, pred_vec)))
        mae = float(mean_absolute_error(obs_vec, pred_vec))
        r2 = float(r2_score(obs_vec, pred_vec))
        r = float(np.corrcoef(obs_vec, pred_vec)[0, 1])

        print(
            f"Test Set Evaluation (NDVI) -> RMSE: {rmse:.4f} | MAE: {mae:.4f} | "
            f"R2: {r2:.3f} | r: {r:.3f}"
        )

        self._plot_scatter(obs_vec, pred_vec, rmse, r2)
        self.cluster_static_embeddings(model, n_clusters=4)

        county_df = pd.DataFrame(county_records)
        county_r2 = self.evaluate_counties(county_df)

        return {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "r": r,
            "county_r2": county_r2,
            "county_df": county_df,
        }

    def evaluate_counties(self, county_df: pd.DataFrame) -> Dict[str, float]:
        if county_df.empty:
            print("[Warning] No county time-series records generated.")
            return {}

        county_df.to_csv(self.analysis_dir / "county_timeseries.csv", index=False)
        counties = [c for c in self.target_counties if c in county_df["county"].unique()]
        r2_summary: Dict[str, float] = {}
        metrics_rows = []

        for cname in counties:
            sub = county_df[county_df["county"] == cname].sort_values("date")
            c_r2 = float(r2_score(sub["obs"], sub["pred"])) if len(sub) >= 2 else float("nan")
            c_rmse = float(np.sqrt(mean_squared_error(sub["obs"], sub["pred"])))
            c_mae = float(mean_absolute_error(sub["obs"], sub["pred"]))
            r2_summary[cname] = round(c_r2, 3)
            metrics_rows.append({
                "County": cname,
                "R2": round(c_r2, 3),
                "RMSE": round(c_rmse, 4),
                "MAE": round(c_mae, 4),
                "Months": len(sub),
            })

        pd.DataFrame(metrics_rows).to_csv(
            self.analysis_dir / "county_metrics.csv", index=False
        )
        print(f"County-level NDVI evaluation completed (polygon). R2 summary: {r2_summary}")

        n_c = len(counties)
        ncols = 2 if n_c > 1 else 1
        nrows = int(np.ceil(n_c / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(14, 3.6 * nrows), dpi=200, sharex=True
        )
        axes_flat = np.atleast_1d(axes).flatten()

        for idx, cname in enumerate(counties):
            ax = axes_flat[idx]
            sub = county_df[county_df["county"] == cname].sort_values("date")

            ax.plot(
                sub["date"],
                sub["obs"],
                color="#111827",
                linewidth=1.8,
                marker="o",
                markersize=3.2,
                label="Observed NDVI",
            )
            ax.plot(
                sub["date"],
                sub["pred"],
                color="#15803D",
                linewidth=1.8,
                linestyle="--",
                marker="s",
                markersize=3.0,
                label="EA-LSTM Forecast (1-mo)",
            )
            c_rmse = np.sqrt(mean_squared_error(sub["obs"], sub["pred"]))
            ax.set_title(
                f"{cname} County  |  $R^2 = {r2_summary[cname]:.3f}$  |  RMSE = {c_rmse:.4f}",
                fontsize=10.5,
                fontweight="bold",
            )
            ax.set_ylabel("NDVI")
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            if idx == 0:
                ax.legend(loc="upper left", fontsize=8.5, frameon=True)

        for extra_ax in axes_flat[n_c:]:
            extra_ax.set_visible(False)

        fig.suptitle(
            "Polygon-Aggregated County NDVI Forecasts vs. Observations (Holdout Test Set)",
            fontsize=12.5,
            fontweight="bold",
            y=1.01,
        )
        plt.tight_layout()
        plt.savefig(
            self.analysis_dir / "county_timeseries.png", dpi=220, bbox_inches="tight"
        )
        plt.close(fig)
        return r2_summary

    def cluster_static_embeddings(
        self, model: nn.Module, n_clusters: int = 4
    ) -> np.ndarray:
        static_file = self.data_path / "features/static/data.nc"
        static_norm_path = self.data_path / "features/static/normalizing_dict.pkl"
        with static_norm_path.open("rb") as f:
            static_norm = pickle.load(f)

        with xr.open_dataset(static_file) as s_ds:
            lats = s_ds.lat.values
            lons = s_ds.lon.values
            n_lat, n_lon = len(lats), len(lons)

            s_list = []
            for v in s_ds.data_vars:
                if v == "spatial_ref":
                    continue
                arr = s_ds[v].values
                if v in static_norm:
                    arr = (arr - static_norm[v]["mean"]) / static_norm[v]["std"]
                s_list.append(arr)

            s_stack = np.stack(s_list, axis=-1).reshape(n_lat * n_lon, -1)

        lon_grid, lat_grid = np.meshgrid(lons, lats)
        flat_lons = lon_grid.flatten()
        flat_lats = lat_grid.flatten()

        if self.kenya_boundary is not None:
            if hasattr(shapely, "contains_xy"):
                in_kenya = shapely.contains_xy(
                    self.kenya_boundary, flat_lons, flat_lats
                )
            else:
                pts = gpd.GeoSeries(
                    gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
                )
                in_kenya = pts.within(self.kenya_boundary).to_numpy()
        else:
            in_kenya = np.ones(len(flat_lats), dtype=bool)

        valid_mask = in_kenya & np.isfinite(s_stack).all(axis=1)
        x_s_valid = torch.from_numpy(s_stack[valid_mask]).float().to(self.device)

        model.eval()
        with torch.no_grad():
            embeddings = model.get_static_embeddings(x_s_valid).cpu().numpy()

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)