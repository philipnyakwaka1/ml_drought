"""
src/analysis/evaluation_vci.py

Modular holdout evaluation for EA-LSTM, Vanilla LSTM, and BiLSTM across both
VCI targets (VCI1M & VCI3M regression + 5-tier NDMA drought classification) and
continuous NDVI targets, with polygon county aggregation, guarded static
embedding clustering, and cuDNN-safe dynamic SHAP attribution.
"""

from contextlib import nullcontext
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
    accuracy_score,
    confusion_matrix,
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

from src.engineer.engineer import KENYA_COUNTY_SPLIT
from src.models.dataloader import EALSTMDataLoader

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
    "Severe (10-20)",
    "Moderate (21-34)",
    "Normal (35-50)",
    "Wet (>=50)",
]


def classify_ndma_vci(vci: np.ndarray) -> np.ndarray:
    """Maps continuous VCI values to NDMA 5-tier drought classes (0..4)."""
    classes = np.full(vci.shape, 4, dtype=np.int64)  # >= 50: Wet
    classes[vci < 50.0] = 3  # 35 to <50: Normal
    classes[vci < 35.0] = 2  # 20 to <35: Moderate
    classes[vci < 20.0] = 1  # 10 to <20: Severe
    classes[vci < 10.0] = 0  # < 10: Extreme
    return classes


class DynamicSHAPWrapper(nn.Module):
    """
    Wraps any spatiotemporal recurrent model `forward(x_d, x_s)` so SHAP
    GradientExplainer attributes predictions exclusively to dynamic inputs `x_d`
    while holding each sample's static attributes `x_s` fixed.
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
        target_variable: str = "modis_VCI3M",
        device: str = "cpu",
        counties_path: Optional[Union[str, Path]] = None,
        county_name_col: Optional[str] = None,
        target_counties: Optional[List[str]] = None,
        experiment: str = "spatiotemporal_ealstm_VCI3M",
        model_type: str = "ealstm",
    ):
        self.data_path = Path(data_path)
        self.experiment = experiment
        self.model_type = model_type.lower().strip()
        self.target_variable = target_variable
        self.is_vci_target = "vci" in self.target_variable.lower()
        self.vci_short_name = (
            "VCI3M" if self.target_variable.upper().endswith("3M") else "VCI1M"
        )
        self.target_display = (
            f"{self.vci_short_name} (%)"
            if self.is_vci_target
            else self.target_variable.upper()
        )
        self.device = torch.device(device)
        self.counties_path = (
            Path(counties_path)
            if counties_path is not None
            else self.data_path / "boundaries/kenya_counties.gpkg"
        )
        self.county_name_col = county_name_col
        self.target_counties = (
            list(target_counties)
            if target_counties is not None
            else list(KENYA_COUNTY_SPLIT["test"])
        )

        self.analysis_dir = (
            self.data_path / "models" / self.experiment / self.model_type / "analysis"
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

    def evaluate_test_set(
        self, model: nn.Module, split: str = "test"
    ) -> Dict[str, object]:
        model.eval()
        eval_dir = self.data_path / "features" / self.experiment / split
        eval_folders = sorted(
            [
                f
                for f in eval_dir.iterdir()
                if (f / "x.nc").exists() and (f / "y.nc").exists()
            ],
            key=lambda p: tuple(map(int, p.name.split("_"))),
        )

        loader = EALSTMDataLoader(
            data_path=self.data_path,
            mode=split,
            experiment=self.experiment,
            batch_size=1024,
            shuffle=False,
            device=str(self.device),
        )

        all_obs, all_pred = [], []
        county_records: List[Dict[str, object]] = []

        county_masks: Dict[str, np.ndarray] = {}
        with xr.open_dataset(eval_folders[0] / "x.nc") as ref_x:
            lats = ref_x.lat.values
            lons = ref_x.lon.values
            n_lat, n_lon = len(lats), len(lons)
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

        pred_grid_3d = np.full((len(eval_folders), n_lat, n_lon), np.nan, dtype=np.float64)
        eval_times: List[pd.Timestamp] = []

        with torch.no_grad():
            for t_idx, folder in enumerate(eval_folders):
                yr, mo = map(int, folder.name.split("_"))
                dt = pd.Timestamp(year=yr, month=mo, day=1)
                eval_times.append(dt)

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

                lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
                lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
                pred_grid_3d[t_idx, lat_idx, lon_idx] = pred

                if county_masks:
                    full_obs = np.full(flat_lats.shape, np.nan, dtype=np.float64)
                    full_pred = np.full(flat_lats.shape, np.nan, dtype=np.float64)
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

        exact_acc: Optional[float] = None
        within_one_acc: Optional[float] = None

        if self.is_vci_target:
            obs_cls = classify_ndma_vci(obs_vec)
            pred_cls = classify_ndma_vci(pred_vec)
            exact_acc = float(accuracy_score(obs_cls, pred_cls) * 100.0)
            within_one_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)
            print(
                f"[{self.model_type.upper()}] Global {self.vci_short_name} Holdout "
                f"({split.upper()}, {len(obs_vec):,} pixel-months) -> "
                f"RMSE: {rmse:.3f} | MAE: {mae:.3f} | R2: {r2:.3f} | r: {r:.3f} | "
                f"Class Acc: {exact_acc:.1f}% (Within +/-1 Class: {within_one_acc:.1f}%)"
            )
            self._plot_confusion_matrix(obs_cls, pred_cls, exact_acc, within_one_acc)
        else:
            print(
                f"[{self.model_type.upper()}] Global {self.target_variable.upper()} Holdout "
                f"({split.upper()}, {len(obs_vec):,} pixel-months) -> "
                f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.3f} | r: {r:.3f}"
            )

        self._plot_scatter(obs_vec, pred_vec, rmse, mae, r2)

        if hasattr(model, "get_static_embeddings"):
            self.cluster_static_embeddings(model, n_clusters=4)
        else:
            print(
                f"[{self.model_type.upper()}] Skipping static input-gate clustering "
                f"(architecture has no dedicated static gate)."
            )

        county_df = pd.DataFrame(county_records)
        county_metrics_df = self.evaluate_counties(county_df)

        county_r2 = (
            dict(zip(county_metrics_df["County"], county_metrics_df["R2"]))
            if not county_metrics_df.empty
            else {}
        )
        county_rmse = (
            dict(zip(county_metrics_df["County"], county_metrics_df["RMSE"]))
            if not county_metrics_df.empty
            else {}
        )

        pred_da = xr.DataArray(
            pred_grid_3d,
            coords={
                "time": pd.DatetimeIndex(eval_times, name="time"),
                "lat": lats,
                "lon": lons,
            },
            dims=("time", "lat", "lon"),
            name=f"pred_{self.target_variable}",
        )

        return {
            "model_type": self.model_type,
            "experiment": self.experiment,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "r": r,
            "class_acc": exact_acc,
            "within_one_acc": within_one_acc,
            "county_r2": county_r2,
            "county_rmse": county_rmse,
            "county_metrics": county_metrics_df,
            "county_df": county_df,
            "pred_grid": pred_da,
        }

    def evaluate_counties(self, county_df: pd.DataFrame) -> pd.DataFrame:
        if county_df.empty:
            print("[Warning] No county time-series records generated.")
            return pd.DataFrame()

        county_df.to_csv(self.analysis_dir / "county_timeseries.csv", index=False)
        counties = [c for c in self.target_counties if c in county_df["county"].unique()]
        decimals = 2 if self.is_vci_target else 4
        metrics_rows = []

        for cname in counties:
            sub = county_df[county_df["county"] == cname].sort_values("date")
            c_r2 = float(r2_score(sub["obs"], sub["pred"])) if len(sub) >= 2 else float("nan")
            c_rmse = float(np.sqrt(mean_squared_error(sub["obs"], sub["pred"])))
            c_mae = float(mean_absolute_error(sub["obs"], sub["pred"]))
            c_r = float(np.corrcoef(sub["obs"], sub["pred"])[0, 1]) if len(sub) >= 2 else float("nan")
            metrics_rows.append({
                "County": cname,
                "Zone": COUNTY_AEZ_MAP.get(cname, "Sub-Humid/Humid"),
                "RMSE": round(c_rmse, decimals),
                "MAE": round(c_mae, decimals),
                "R2": round(c_r2, 3),
                "r": round(c_r, 3),
                "Avg_Pixels": round(float(sub["n_pixels"].mean()), 1),
                "Months": len(sub),
            })

        metrics_df = pd.DataFrame(metrics_rows)
        metrics_df.to_csv(self.analysis_dir / "county_metrics.csv", index=False)

        short_target = self.vci_short_name if self.is_vci_target else self.target_variable.upper()
        print(f"\n=== [{self.model_type.upper()} - {short_target}] County-Level Holdout Performance ===")
        print(metrics_df.to_string(index=False))
        print()

        n_c = len(counties)
        ncols = 2 if n_c > 1 else 1
        nrows = int(np.ceil(n_c / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(15, 3.3 * nrows), dpi=200, sharex=True
        )
        axes_flat = np.atleast_1d(axes).flatten()

        y_label = self.target_display
        pred_color = "#2563EB" if self.is_vci_target else "#15803D"

        for idx, cname in enumerate(counties):
            ax = axes_flat[idx]
            sub = county_df[county_df["county"] == cname].sort_values("date")
            row_m = metrics_df[metrics_df["County"] == cname].iloc[0]

            if self.is_vci_target:
                ax.axhspan(0, 10, color="#991B1B", alpha=0.10)
                ax.axhspan(10, 20, color="#DC2626", alpha=0.08)
                ax.axhspan(20, 35, color="#F59E0B", alpha=0.08)
                ax.axhline(35, color="#B45309", linestyle=":", linewidth=0.9, alpha=0.7)

            ax.plot(
                sub["date"],
                sub["obs"],
                color="#111827",
                linewidth=1.8,
                marker="o",
                markersize=3.2,
                label=f"Observed {y_label}",
            )
            ax.plot(
                sub["date"],
                sub["pred"],
                color=pred_color,
                linewidth=1.8,
                linestyle="--",
                marker="s",
                markersize=3.0,
                label=f"{self.model_type.upper()} Forecast (1-mo)",
            )
            rmse_fmt = f"{row_m['RMSE']:.2f}" if self.is_vci_target else f"{row_m['RMSE']:.4f}"
            ax.set_title(
                f"{cname} ({row_m['Zone']})  |  RMSE = {rmse_fmt}  |  $R^2 = {row_m['R2']:.3f}$",
                fontsize=10.2,
                fontweight="bold",
            )
            ax.set_ylabel(y_label)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            if idx == 0:
                ax.legend(loc="upper left", fontsize=8.5, frameon=True)

        for extra_ax in axes_flat[n_c:]:
            extra_ax.set_visible(False)

        fig.suptitle(
            f"[{self.model_type.upper()}] Polygon-Aggregated County {y_label} Forecasts vs. Observations",
            fontsize=12.5,
            fontweight="bold",
            y=1.005,
        )
        plt.tight_layout()
        plt.savefig(
            self.analysis_dir / "county_timeseries.png", dpi=220, bbox_inches="tight"
        )
        plt.close(fig)
        return metrics_df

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
        labels = kmeans.fit_predict(embeddings)
        print(
            f"Clustered {len(embeddings)} Kenyan static pixel embeddings into {n_clusters} regimes."
        )

        cluster_grid = np.full((n_lat * n_lon,), np.nan, dtype=np.float32)
        cluster_grid[valid_mask] = labels
        cluster_grid = cluster_grid.reshape(n_lat, n_lon)

        fig, ax = plt.subplots(figsize=(8.2, 8.8), dpi=220)
        cmap = plt.get_cmap("Set2", n_clusters)

        im = ax.pcolormesh(
            lons,
            lats,
            cluster_grid,
            cmap=cmap,
            vmin=-0.5,
            vmax=n_clusters - 0.5,
            shading="auto",
        )

        if self.all_counties_gdf is not None:
            self.all_counties_gdf.boundary.plot(
                ax=ax, color="#374151", linewidth=0.45, alpha=0.75
            )
            if self.counties_gdf is not None:
                self.counties_gdf.boundary.plot(
                    ax=ax, color="#DC2626", linewidth=1.1, label="Holdout Test Counties"
                )
            gpd.GeoSeries([self.kenya_boundary], crs="EPSG:4326").boundary.plot(
                ax=ax, color="#111827", linewidth=1.3
            )
            minx, miny, maxx, maxy = self.kenya_boundary.bounds
            pad = 0.25
            ax.set_xlim(minx - pad, maxx + pad)
            ax.set_ylim(miny - pad, maxy + pad)

        cbar = plt.colorbar(
            im, ax=ax, ticks=range(n_clusters), fraction=0.042, pad=0.03
        )
        cbar.ax.set_yticklabels([f"Regime {i + 1}" for i in range(n_clusters)])
        cbar.set_label("Learned Static Input-Gate Cluster", fontsize=10)

        short_target = self.vci_short_name if self.is_vci_target else self.target_variable.upper()
        ax.set_title(
            f"EA-LSTM Static Embedding Clusters [{short_target}] (Red = Holdout Counties)",
            fontsize=11.2,
            fontweight="bold",
        )
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, linestyle=":", alpha=0.35)
        plt.tight_layout()
        plt.savefig(
            self.analysis_dir / "static_clusters_map.png", dpi=220, bbox_inches="tight"
        )
        plt.close(fig)
        return cluster_grid

    def compute_shap_ranking(
        self,
        model: nn.Module,
        feature_names: Optional[List[str]] = None,
        num_samples: int = 200,
        include_month_onehot: bool = False,
        split: str = "test",
    ) -> pd.DataFrame:
        if shap is None:
            raise ImportError("Install `shap` (`pip install shap`) to run SHAP attribution.")

        eval_dir = self.data_path / "features" / self.experiment / split
        eval_folders = sorted([
            f
            for f in eval_dir.iterdir()
            if (f / "x.nc").exists() and (f / "y.nc").exists()
        ])
        sample_x = eval_folders[0] / "x.nc"

        loader = EALSTMDataLoader(
            data_path=self.data_path,
            mode=split,
            experiment=self.experiment,
            batch_size=512,
            shuffle=False,
            device=str(self.device),
        )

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

        bg_idx = perm[:n_bg]
        ev_idx = perm[n_bg : n_bg + n_eval]

        xd_bg = xd_all[bg_idx].to(self.device)
        xs_bg = xs_all[bg_idx].to(self.device)
        xd_ev = xd_all[ev_idx].to(self.device)
        xs_ev = xs_all[ev_idx].to(self.device)

        dynamic_dim = xd_ev.shape[-1]
        if feature_names is not None and len(feature_names) >= dynamic_dim:
            dyn_names = list(feature_names[:dynamic_dim])
            is_month = np.array(
                [n.lower().startswith("month") for n in dyn_names], dtype=bool
            )
        else:
            dyn_names, is_month = self._resolve_dynamic_names(sample_x, dynamic_dim)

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

        mean_abs_shap = np.mean(np.abs(shap_vals), axis=(0, 1))

        df = pd.DataFrame({
            "feature": dyn_names,
            "mean_abs_shap": mean_abs_shap,
            "is_month_onehot": is_month,
        })

        if not include_month_onehot:
            df = df[~df["is_month_onehot"]].copy()

        df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df.to_csv(self.analysis_dir / "shap_dynamic_ranking.csv", index=False)

        short_target = self.vci_short_name if self.is_vci_target else self.target_variable.upper()
        top_pairs = [
            (row["feature"], round(float(row["mean_abs_shap"]), 4))
            for _, row in df.head(5).iterrows()
        ]
        print(f"[{self.model_type.upper()} - {short_target}] Dynamic SHAP Top 5: {top_pairs}")

        plot_df = df.iloc[::-1]
        bar_main_color = "#1D4ED8" if self.is_vci_target else "#15803D"
        colors = [
            "#0D9488" if "Spatial Mean" in f else bar_main_color
            for f in plot_df["feature"]
        ]

        fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
        bars = ax.barh(
            plot_df["feature"], plot_df["mean_abs_shap"], color=colors, height=0.72
        )
        ax.set_xlabel(
            "Mean |SHAP Value| Across Antecedent Timesteps (t-3, t-2, t-1)",
            fontsize=10,
        )
        ax.set_title(
            f"Dynamic Feature Importance ({self.model_type.upper()} — {short_target} SHAP Attribution)",
            fontsize=11.8,
            fontweight="bold",
        )
        ax.grid(axis="x", linestyle=":", alpha=0.5)

        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + max(plot_df["mean_abs_shap"]) * 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}",
                va="center",
                fontsize=8.2,
                color="#1F2937",
            )
        ax.set_xlim(0, max(plot_df["mean_abs_shap"]) * 1.14)

        plt.tight_layout()
        plt.savefig(
            self.analysis_dir / "shap_importance_ranking.png",
            dpi=220,
            bbox_inches="tight",
        )
        plt.close(fig)
        return df

    def _plot_scatter(
        self, obs: np.ndarray, pred: np.ndarray, rmse: float, mae: float, r2: float
    ) -> None:
        if self.is_vci_target:
            lo, hi = -10.0, 120.0
            unit_label = self.target_display
            rmse_str, mae_str = f"{rmse:.2f}", f"{mae:.2f}"
        else:
            lo, hi = -0.05, 1.0
            unit_label = self.target_display
            rmse_str, mae_str = f"{rmse:.4f}", f"{mae:.4f}"

        in_bounds = (obs >= lo) & (obs <= hi) & (pred >= lo) & (pred <= hi)
        ox, py = obs[in_bounds], pred[in_bounds]

        fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=220)
        hb = ax.hexbin(
            ox,
            py,
            gridsize=55,
            extent=(lo, hi, lo, hi),
            cmap="viridis",
            mincnt=1,
            bins="log",
        )
        plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="log10(Pixel Count)")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.4, label="1:1 Line")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"Observed {unit_label}")
        ax.set_ylabel(f"Predicted {unit_label}")
        ax.set_title(
            f"[{self.model_type.upper()}] Holdout Test Scatter — {unit_label}\n"
            f"RMSE = {rmse_str} | MAE = {mae_str} | $R^2$ = {r2:.3f}",
            fontweight="bold",
        )
        ax.legend(loc="upper left")
        ax.grid(True, linestyle=":", alpha=0.4)
        plt.tight_layout()
        plt.savefig(
            self.analysis_dir / "scatter_obs_pred.png", dpi=220, bbox_inches="tight"
        )
        plt.close(fig)

    def _plot_confusion_matrix(
        self,
        obs_cls: np.ndarray,
        pred_cls: np.ndarray,
        exact_acc: float,
        within_one_acc: float,
    ) -> None:
        cm = (
            confusion_matrix(
                obs_cls, pred_cls, labels=[0, 1, 2, 3, 4], normalize="true"
            )
            * 100.0
        )
        fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=220)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")

        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(NDMA_LABELS, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticklabels(NDMA_LABELS, fontsize=8.5)
        ax.set_xlabel("Predicted NDMA Class")
        ax.set_ylabel("Observed NDMA Class")
        ax.set_title(
            f"[{self.model_type.upper()} — {self.vci_short_name}] NDMA Drought Confusion Matrix\n"
            f"Exact: {exact_acc:.1f}% | Within +/-1 Class: {within_one_acc:.1f}%",
            fontweight="bold",
        )

        for i in range(5):
            for j in range(5):
                val = cm[i, j]
                ax.text(
                    j,
                    i,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if val > 55 else "#111827",
                    fontsize=8.5,
                )

        plt.tight_layout()
        plt.savefig(
            self.analysis_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight"
        )
        plt.close(fig)

# """
# src/analysis/evaluation_vci.py

# Modular holdout evaluation for EA-LSTM, Vanilla LSTM, and BiLSTM across both
# VCI targets (regression + NDMA drought classification) and continuous NDVI
# targets (regression + optional post-hoc Derived VCI1M / VCI3M evaluation),
# with polygon county aggregation, guarded static embedding clustering, and
# cuDNN-safe dynamic SHAP attribution.
# """

# from contextlib import nullcontext
# from pathlib import Path
# import pickle
# from typing import Dict, List, Optional, Tuple, Union

# import geopandas as gpd
# import matplotlib.dates as mdates
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import shapely
# from sklearn.cluster import KMeans
# from sklearn.metrics import (
#     accuracy_score,
#     confusion_matrix,
#     mean_absolute_error,
#     mean_squared_error,
#     r2_score,
# )
# import torch
# import torch.nn as nn
# import xarray as xr

# try:
#     import shap
# except ImportError:
#     shap = None

# from src.engineer.engineer import KENYA_COUNTY_SPLIT
# from src.models.dataloader import EALSTMDataLoader

# DYNAMIC_DISPLAY_NAMES: Dict[str, str] = {
#     "modis_VCI3M": "VCI3M",
#     "modis_VCI": "VCI1M",
#     "ndvi": "NDVI",
#     "chirps": "Precipitation",
#     "precipitation": "Precipitation",
#     "lst_day": "Daytime LST",
#     "lst_night": "Nighttime LST",
#     "total_evaporation": "Evaporation",
#     "e": "Evaporation",
#     "potential_evaporation": "Potential Evaporation",
#     "pev": "Potential Evaporation",
#     "volumetric_soil_water_layer_1": "Soil Moisture L1",
#     "swvl1": "Soil Moisture L1",
#     "volumetric_soil_water_layer_2": "Soil Moisture L2",
#     "swvl2": "Soil Moisture L2",
#     "volumetric_soil_water_layer_3": "Soil Moisture L3",
#     "swvl3": "Soil Moisture L3",
#     "volumetric_soil_water_layer_4": "Soil Moisture L4",
#     "swvl4": "Soil Moisture L4",
# }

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


# def classify_ndma_vci(vci: np.ndarray) -> np.ndarray:
#     """Maps continuous VCI values to NDMA 5-tier drought classes (0..4)."""
#     classes = np.full(vci.shape, 4, dtype=np.int64)  # >= 50: Wet
#     classes[vci < 50.0] = 3  # 35 to <50: Normal
#     classes[vci < 35.0] = 2  # 20 to <35: Moderate
#     classes[vci < 20.0] = 1  # 10 to <20: Severe
#     classes[vci < 10.0] = 0  # < 10: Extreme
#     return classes


# class DynamicSHAPWrapper(nn.Module):
#     """
#     Wraps any spatiotemporal recurrent model `forward(x_d, x_s)` so SHAP
#     GradientExplainer attributes predictions exclusively to dynamic inputs `x_d`
#     while holding each sample's static attributes `x_s` fixed.
#     """

#     def __init__(self, model: nn.Module, x_static_fixed: torch.Tensor):
#         super().__init__()
#         self.model = model
#         self.x_static_fixed = x_static_fixed

#     def forward(self, x_d: torch.Tensor) -> torch.Tensor:
#         if x_d.shape[0] != self.x_static_fixed.shape[0]:
#             x_s = self.x_static_fixed[: x_d.shape[0]]
#         else:
#             x_s = self.x_static_fixed
#         return self.model(x_d, x_s)


# class ModelEvaluator:
#     def __init__(
#         self,
#         data_path: Union[str, Path] = Path("data"),
#         target_variable: str = "modis_VCI3M",
#         device: str = "cpu",
#         counties_path: Optional[Union[str, Path]] = None,
#         county_name_col: Optional[str] = None,
#         target_counties: Optional[List[str]] = None,
#         experiment: str = "spatiotemporal_VCI3M",
#         model_type: str = "ealstm",
#     ):
#         self.data_path = Path(data_path)
#         self.experiment = experiment
#         self.model_type = model_type.lower().strip()
#         self.target_variable = target_variable
#         self.is_vci_target = "vci" in self.target_variable.lower()
#         self.device = torch.device(device)
#         self.counties_path = (
#             Path(counties_path)
#             if counties_path is not None
#             else self.data_path / "boundaries/kenya_counties.gpkg"
#         )
#         self.county_name_col = county_name_col
#         self.target_counties = (
#             list(target_counties)
#             if target_counties is not None
#             else list(KENYA_COUNTY_SPLIT["test"])
#         )

#         self.analysis_dir = (
#             self.data_path / "models" / self.experiment / self.model_type / "analysis"
#         )
#         self.analysis_dir.mkdir(parents=True, exist_ok=True)

#         (
#             self.all_counties_gdf,
#             self.kenya_boundary,
#             self.counties_gdf,
#             self.county_geometries,
#         ) = self._load_county_polygons()

#         norm_path = (
#             self.data_path / "features" / self.experiment / "normalizing_dict.pkl"
#         )
#         with norm_path.open("rb") as f:
#             self.norm_dict = pickle.load(f)

#     def _load_county_polygons(
#         self,
#     ) -> Tuple[
#         Optional[gpd.GeoDataFrame],
#         Optional[shapely.Geometry],
#         Optional[gpd.GeoDataFrame],
#         Dict[str, shapely.Geometry],
#     ]:
#         if self.counties_path is None or not self.counties_path.exists():
#             print(f"[Warning] County boundary file not found: {self.counties_path}")
#             return None, None, None, {}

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

#         kenya_geom = (
#             gdf.geometry.union_all()
#             if hasattr(gdf.geometry, "union_all")
#             else gdf.geometry.unary_union
#         )

#         def _norm_name(s: str) -> str:
#             return "".join(ch.lower() for ch in str(s) if ch.isalnum())

#         lookup = {_norm_name(val): idx for idx, val in gdf[col].items()}
#         matched_indices = []
#         county_geoms: Dict[str, shapely.Geometry] = {}

#         for req_name in self.target_counties:
#             key = _norm_name(req_name)
#             if key in lookup:
#                 row = gdf.loc[lookup[key]]
#                 matched_indices.append(lookup[key])
#                 county_geoms[req_name] = row.geometry
#             else:
#                 print(
#                     f"[Warning] Requested county '{req_name}' not found in {self.counties_path.name} "
#                     f"(available: {sorted(gdf[col].unique().tolist())})"
#                 )

#         target_gdf = gdf.loc[matched_indices].copy() if matched_indices else None
#         print(
#             f"Loaded {len(gdf)} polygon(s) from {self.counties_path} "
#             f"(column: '{col}', CRS: {gdf.crs}); matched {len(county_geoms)} target counties."
#         )
#         return gdf, kenya_geom, target_gdf, county_geoms

#     def _denormalize_target(self, arr: np.ndarray) -> np.ndarray:
#         if self.target_variable in self.norm_dict:
#             mean = self.norm_dict[self.target_variable]["mean"]
#             std = self.norm_dict[self.target_variable]["std"]
#             return arr * std + mean
#         return arr

#     def _resolve_dynamic_names(
#         self, sample_x_path: Path, dynamic_dim: int
#     ) -> Tuple[List[str], np.ndarray]:
#         with xr.open_dataset(sample_x_path) as x_ds:
#             raw_dyn_vars = [v for v in x_ds.data_vars if v != "spatial_ref"]

#         n_base = len(raw_dyn_vars)
#         n_month = 11
#         names: List[str] = []
#         is_month: List[bool] = []

#         if dynamic_dim == 2 * n_base + n_month:
#             for v in raw_dyn_vars:
#                 label = DYNAMIC_DISPLAY_NAMES.get(v, v)
#                 names.append(label)
#                 is_month.append(False)
#                 names.append(f"Spatial Mean {label}")
#                 is_month.append(False)
#         elif dynamic_dim == n_base + n_month:
#             for v in raw_dyn_vars:
#                 label = DYNAMIC_DISPLAY_NAMES.get(v, v)
#                 names.append(label)
#                 is_month.append(False)
#         else:
#             cont_dim = max(0, dynamic_dim - n_month)
#             for i in range(cont_dim):
#                 names.append(f"Dynamic Feature {i + 1}")
#                 is_month.append(False)

#         for m in range(1, n_month + 1):
#             names.append(f"Month {m}")
#             is_month.append(True)

#         return names[:dynamic_dim], np.array(is_month[:dynamic_dim], dtype=bool)

#     def evaluate_test_set(
#         self, model: nn.Module, split: str = "test"
#     ) -> Dict[str, object]:
#         model.eval()
#         eval_dir = self.data_path / "features" / self.experiment / split
#         eval_folders = sorted(
#             [
#                 f
#                 for f in eval_dir.iterdir()
#                 if (f / "x.nc").exists() and (f / "y.nc").exists()
#             ],
#             key=lambda p: tuple(map(int, p.name.split("_"))),
#         )

#         loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode=split,
#             experiment=self.experiment,
#             batch_size=1024,
#             shuffle=False,
#             device=str(self.device),
#         )

#         all_obs, all_pred = [], []
#         county_records: List[Dict[str, object]] = []

#         county_masks: Dict[str, np.ndarray] = {}
#         with xr.open_dataset(eval_folders[0] / "x.nc") as ref_x:
#             lats = ref_x.lat.values
#             lons = ref_x.lon.values
#             n_lat, n_lon = len(lats), len(lons)
#             lon_grid, lat_grid = np.meshgrid(lons, lats)
#             flat_lons = lon_grid.flatten()
#             flat_lats = lat_grid.flatten()

#             for cname, geom in self.county_geometries.items():
#                 if hasattr(shapely, "contains_xy"):
#                     mask = shapely.contains_xy(geom, flat_lons, flat_lats)
#                 else:
#                     pts = gpd.GeoSeries(
#                         gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                     )
#                     mask = pts.within(geom).to_numpy()
#                 county_masks[cname] = mask

#         pred_grid_3d = np.full((len(eval_folders), n_lat, n_lon), np.nan, dtype=np.float64)
#         eval_times: List[pd.Timestamp] = []

#         with torch.no_grad():
#             for t_idx, folder in enumerate(eval_folders):
#                 yr, mo = map(int, folder.name.split("_"))
#                 dt = pd.Timestamp(year=yr, month=mo, day=1)
#                 eval_times.append(dt)

#                 data = loader._extract_pairs(folder)
#                 if data.historical.shape[0] == 0:
#                     continue

#                 x_d = torch.from_numpy(data.historical).float().to(self.device)
#                 x_s = torch.from_numpy(data.static).float().to(self.device)
#                 preds_norm = model(x_d, x_s).cpu().numpy().squeeze(-1)

#                 obs = self._denormalize_target(data.y.squeeze(-1))
#                 pred = self._denormalize_target(preds_norm)

#                 all_obs.append(obs)
#                 all_pred.append(pred)

#                 lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
#                 lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
#                 pred_grid_3d[t_idx, lat_idx, lon_idx] = pred

#                 if county_masks:
#                     full_obs = np.full(flat_lats.shape, np.nan, dtype=np.float64)
#                     full_pred = np.full(flat_lats.shape, np.nan, dtype=np.float64)
#                     flat_idx = lat_idx * len(lons) + lon_idx
#                     full_obs[flat_idx] = obs
#                     full_pred[flat_idx] = pred

#                     for cname, cmask in county_masks.items():
#                         valid_c = cmask & np.isfinite(full_obs) & np.isfinite(full_pred)
#                         if valid_c.any():
#                             county_records.append({
#                                 "county": cname,
#                                 "date": dt,
#                                 "obs": float(np.mean(full_obs[valid_c])),
#                                 "pred": float(np.mean(full_pred[valid_c])),
#                                 "n_pixels": int(valid_c.sum()),
#                             })

#         obs_vec = np.concatenate(all_obs)
#         pred_vec = np.concatenate(all_pred)

#         rmse = float(np.sqrt(mean_squared_error(obs_vec, pred_vec)))
#         mae = float(mean_absolute_error(obs_vec, pred_vec))
#         r2 = float(r2_score(obs_vec, pred_vec))
#         r = float(np.corrcoef(obs_vec, pred_vec)[0, 1])

#         exact_acc: Optional[float] = None
#         within_one_acc: Optional[float] = None

#         if self.is_vci_target:
#             obs_cls = classify_ndma_vci(obs_vec)
#             pred_cls = classify_ndma_vci(pred_vec)
#             exact_acc = float(accuracy_score(obs_cls, pred_cls) * 100.0)
#             within_one_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)
#             print(
#                 f"[{self.model_type.upper()}] Global Holdout ({split.upper()}, {len(obs_vec):,} pixel-months) -> "
#                 f"RMSE: {rmse:.3f} | MAE: {mae:.3f} | R2: {r2:.3f} | r: {r:.3f} | "
#                 f"Class Acc: {exact_acc:.1f}% (Within +/-1 Class: {within_one_acc:.1f}%)"
#             )
#             self._plot_confusion_matrix(obs_cls, pred_cls, exact_acc, within_one_acc)
#         else:
#             print(
#                 f"[{self.model_type.upper()}] Global {self.target_variable.upper()} Holdout "
#                 f"({split.upper()}, {len(obs_vec):,} pixel-months) -> "
#                 f"RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.3f} | r: {r:.3f}"
#             )

#         self._plot_scatter(obs_vec, pred_vec, rmse, mae, r2)

#         # Only run static input-gate clustering for architectures that define static embeddings
#         if hasattr(model, "get_static_embeddings"):
#             self.cluster_static_embeddings(model, n_clusters=4)
#         else:
#             print(
#                 f"[{self.model_type.upper()}] Skipping static input-gate clustering "
#                 f"(architecture has no dedicated static gate)."
#             )

#         county_df = pd.DataFrame(county_records)
#         county_metrics_df = self.evaluate_counties(county_df)

#         county_r2 = (
#             dict(zip(county_metrics_df["County"], county_metrics_df["R2"]))
#             if not county_metrics_df.empty
#             else {}
#         )
#         county_rmse = (
#             dict(zip(county_metrics_df["County"], county_metrics_df["RMSE"]))
#             if not county_metrics_df.empty
#             else {}
#         )

#         pred_da = xr.DataArray(
#             pred_grid_3d,
#             coords={
#                 "time": pd.DatetimeIndex(eval_times, name="time"),
#                 "lat": lats,
#                 "lon": lons,
#             },
#             dims=("time", "lat", "lon"),
#             name=f"pred_{self.target_variable}",
#         )

#         return {
#             "model_type": self.model_type,
#             "experiment": self.experiment,
#             "rmse": rmse,
#             "mae": mae,
#             "r2": r2,
#             "r": r,
#             "class_acc": exact_acc,
#             "within_one_acc": within_one_acc,
#             "county_r2": county_r2,
#             "county_rmse": county_rmse,
#             "county_metrics": county_metrics_df,
#             "county_df": county_df,
#             "pred_grid": pred_da,
#         }

#     def evaluate_counties(self, county_df: pd.DataFrame) -> pd.DataFrame:
#         if county_df.empty:
#             print("[Warning] No county time-series records generated.")
#             return pd.DataFrame()

#         county_df.to_csv(self.analysis_dir / "county_timeseries.csv", index=False)
#         counties = [c for c in self.target_counties if c in county_df["county"].unique()]
#         decimals = 2 if self.is_vci_target else 4
#         metrics_rows = []

#         for cname in counties:
#             sub = county_df[county_df["county"] == cname].sort_values("date")
#             c_r2 = float(r2_score(sub["obs"], sub["pred"])) if len(sub) >= 2 else float("nan")
#             c_rmse = float(np.sqrt(mean_squared_error(sub["obs"], sub["pred"])))
#             c_mae = float(mean_absolute_error(sub["obs"], sub["pred"]))
#             c_r = float(np.corrcoef(sub["obs"], sub["pred"])[0, 1]) if len(sub) >= 2 else float("nan")
#             metrics_rows.append({
#                 "County": cname,
#                 "Zone": COUNTY_AEZ_MAP.get(cname, "Sub-Humid/Humid"),
#                 "RMSE": round(c_rmse, decimals),
#                 "MAE": round(c_mae, decimals),
#                 "R2": round(c_r2, 3),
#                 "r": round(c_r, 3),
#                 "Avg_Pixels": round(float(sub["n_pixels"].mean()), 1),
#                 "Months": len(sub),
#             })

#         metrics_df = pd.DataFrame(metrics_rows)
#         metrics_df.to_csv(self.analysis_dir / "county_metrics.csv", index=False)

#         print(f"\n=== [{self.model_type.upper()}] County-Level Holdout Performance ===")
#         print(metrics_df.to_string(index=False))
#         print()

#         n_c = len(counties)
#         ncols = 2 if n_c > 1 else 1
#         nrows = int(np.ceil(n_c / ncols))
#         fig, axes = plt.subplots(
#             nrows, ncols, figsize=(15, 3.3 * nrows), dpi=200, sharex=True
#         )
#         axes_flat = np.atleast_1d(axes).flatten()

#         y_label = "VCI3M (%)" if self.is_vci_target else self.target_variable.upper()
#         pred_color = "#2563EB" if self.is_vci_target else "#15803D"

#         for idx, cname in enumerate(counties):
#             ax = axes_flat[idx]
#             sub = county_df[county_df["county"] == cname].sort_values("date")
#             row_m = metrics_df[metrics_df["County"] == cname].iloc[0]

#             if self.is_vci_target:
#                 ax.axhspan(0, 10, color="#991B1B", alpha=0.10)
#                 ax.axhspan(10, 20, color="#DC2626", alpha=0.08)
#                 ax.axhspan(20, 35, color="#F59E0B", alpha=0.08)
#                 ax.axhline(35, color="#B45309", linestyle=":", linewidth=0.9, alpha=0.7)

#             ax.plot(
#                 sub["date"],
#                 sub["obs"],
#                 color="#111827",
#                 linewidth=1.8,
#                 marker="o",
#                 markersize=3.2,
#                 label=f"Observed {y_label}",
#             )
#             ax.plot(
#                 sub["date"],
#                 sub["pred"],
#                 color=pred_color,
#                 linewidth=1.8,
#                 linestyle="--",
#                 marker="s",
#                 markersize=3.0,
#                 label=f"{self.model_type.upper()} Forecast (1-mo)",
#             )
#             rmse_fmt = f"{row_m['RMSE']:.2f}" if self.is_vci_target else f"{row_m['RMSE']:.4f}"
#             ax.set_title(
#                 f"{cname} ({row_m['Zone']})  |  RMSE = {rmse_fmt}  |  $R^2 = {row_m['R2']:.3f}$",
#                 fontsize=10.2,
#                 fontweight="bold",
#             )
#             ax.set_ylabel(y_label)
#             ax.grid(True, linestyle=":", alpha=0.45)
#             ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
#             ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
#             if idx == 0:
#                 ax.legend(loc="upper left", fontsize=8.5, frameon=True)

#         for extra_ax in axes_flat[n_c:]:
#             extra_ax.set_visible(False)

#         fig.suptitle(
#             f"[{self.model_type.upper()}] Polygon-Aggregated County {y_label} Forecasts vs. Observations",
#             fontsize=12.5,
#             fontweight="bold",
#             y=1.005,
#         )
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "county_timeseries.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)
#         return metrics_df

#     def cluster_static_embeddings(
#         self, model: nn.Module, n_clusters: int = 4
#     ) -> np.ndarray:
#         static_file = self.data_path / "features/static/data.nc"
#         static_norm_path = self.data_path / "features/static/normalizing_dict.pkl"
#         with static_norm_path.open("rb") as f:
#             static_norm = pickle.load(f)

#         with xr.open_dataset(static_file) as s_ds:
#             lats = s_ds.lat.values
#             lons = s_ds.lon.values
#             n_lat, n_lon = len(lats), len(lons)

#             s_list = []
#             for v in s_ds.data_vars:
#                 if v == "spatial_ref":
#                     continue
#                 arr = s_ds[v].values
#                 if v in static_norm:
#                     arr = (arr - static_norm[v]["mean"]) / static_norm[v]["std"]
#                 s_list.append(arr)

#             s_stack = np.stack(s_list, axis=-1).reshape(n_lat * n_lon, -1)

#         lon_grid, lat_grid = np.meshgrid(lons, lats)
#         flat_lons = lon_grid.flatten()
#         flat_lats = lat_grid.flatten()

#         if self.kenya_boundary is not None:
#             if hasattr(shapely, "contains_xy"):
#                 in_kenya = shapely.contains_xy(
#                     self.kenya_boundary, flat_lons, flat_lats
#                 )
#             else:
#                 pts = gpd.GeoSeries(
#                     gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                 )
#                 in_kenya = pts.within(self.kenya_boundary).to_numpy()
#         else:
#             in_kenya = np.ones(len(flat_lats), dtype=bool)

#         valid_mask = in_kenya & np.isfinite(s_stack).all(axis=1)
#         x_s_valid = torch.from_numpy(s_stack[valid_mask]).float().to(self.device)

#         model.eval()
#         with torch.no_grad():
#             embeddings = model.get_static_embeddings(x_s_valid).cpu().numpy()

#         kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#         labels = kmeans.fit_predict(embeddings)
#         print(
#             f"Clustered {len(embeddings)} Kenyan static pixel embeddings into {n_clusters} regimes."
#         )

#         cluster_grid = np.full((n_lat * n_lon,), np.nan, dtype=np.float32)
#         cluster_grid[valid_mask] = labels
#         cluster_grid = cluster_grid.reshape(n_lat, n_lon)

#         fig, ax = plt.subplots(figsize=(8.2, 8.8), dpi=220)
#         cmap = plt.get_cmap("Set2", n_clusters)

#         im = ax.pcolormesh(
#             lons,
#             lats,
#             cluster_grid,
#             cmap=cmap,
#             vmin=-0.5,
#             vmax=n_clusters - 0.5,
#             shading="auto",
#         )

#         if self.all_counties_gdf is not None:
#             self.all_counties_gdf.boundary.plot(
#                 ax=ax, color="#374151", linewidth=0.45, alpha=0.75
#             )
#             if self.counties_gdf is not None:
#                 self.counties_gdf.boundary.plot(
#                     ax=ax, color="#DC2626", linewidth=1.1, label="Holdout Test Counties"
#                 )
#             gpd.GeoSeries([self.kenya_boundary], crs="EPSG:4326").boundary.plot(
#                 ax=ax, color="#111827", linewidth=1.3
#             )
#             minx, miny, maxx, maxy = self.kenya_boundary.bounds
#             pad = 0.25
#             ax.set_xlim(minx - pad, maxx + pad)
#             ax.set_ylim(miny - pad, maxy + pad)

#         cbar = plt.colorbar(
#             im, ax=ax, ticks=range(n_clusters), fraction=0.042, pad=0.03
#         )
#         cbar.ax.set_yticklabels([f"Regime {i + 1}" for i in range(n_clusters)])
#         cbar.set_label("Learned Static Input-Gate Cluster", fontsize=10)

#         ax.set_title(
#             "EA-LSTM Static Embedding Clusters (Red Outline = Holdout Test Counties)",
#             fontsize=11.5,
#             fontweight="bold",
#         )
#         ax.set_xlabel("Longitude (°E)")
#         ax.set_ylabel("Latitude (°N)")
#         ax.grid(True, linestyle=":", alpha=0.35)
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "static_clusters_map.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)
#         return cluster_grid

#     def compute_shap_ranking(
#         self,
#         model: nn.Module,
#         feature_names: Optional[List[str]] = None,
#         num_samples: int = 200,
#         include_month_onehot: bool = False,
#         split: str = "test",
#     ) -> pd.DataFrame:
#         if shap is None:
#             raise ImportError("Install `shap` (`pip install shap`) to run SHAP attribution.")

#         eval_dir = self.data_path / "features" / self.experiment / split
#         eval_folders = sorted([
#             f
#             for f in eval_dir.iterdir()
#             if (f / "x.nc").exists() and (f / "y.nc").exists()
#         ])
#         sample_x = eval_folders[0] / "x.nc"

#         loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode=split,
#             experiment=self.experiment,
#             batch_size=512,
#             shuffle=False,
#             device=str(self.device),
#         )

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

#         bg_idx = perm[:n_bg]
#         ev_idx = perm[n_bg : n_bg + n_eval]

#         xd_bg = xd_all[bg_idx].to(self.device)
#         xs_bg = xs_all[bg_idx].to(self.device)
#         xd_ev = xd_all[ev_idx].to(self.device)
#         xs_ev = xs_all[ev_idx].to(self.device)

#         dynamic_dim = xd_ev.shape[-1]
#         if feature_names is not None and len(feature_names) >= dynamic_dim:
#             dyn_names = list(feature_names[:dynamic_dim])
#             is_month = np.array(
#                 [n.lower().startswith("month") for n in dyn_names], dtype=bool
#             )
#         else:
#             dyn_names, is_month = self._resolve_dynamic_names(sample_x, dynamic_dim)

#         model.eval()
#         wrapper_bg = DynamicSHAPWrapper(model, xs_bg)
#         explainer = shap.GradientExplainer(wrapper_bg, xd_bg)
#         wrapper_bg.x_static_fixed = xs_ev

#         # Disable cuDNN RNN fused kernels during SHAP gradient computation so
#         # standard torch.nn.LSTM / BiLSTM can backpropagate cleanly in eval() mode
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
#         df.to_csv(self.analysis_dir / "shap_dynamic_ranking.csv", index=False)

#         top_pairs = [
#             (row["feature"], round(float(row["mean_abs_shap"]), 4))
#             for _, row in df.head(5).iterrows()
#         ]
#         print(f"[{self.model_type.upper()}] Dynamic SHAP Top 5: {top_pairs}")

#         plot_df = df.iloc[::-1]
#         bar_main_color = "#1D4ED8" if self.is_vci_target else "#15803D"
#         colors = [
#             "#0D9488" if "Spatial Mean" in f else bar_main_color
#             for f in plot_df["feature"]
#         ]

#         fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
#         bars = ax.barh(
#             plot_df["feature"], plot_df["mean_abs_shap"], color=colors, height=0.72
#         )
#         ax.set_xlabel(
#             "Mean |SHAP Value| Across Antecedent Timesteps (t-3, t-2, t-1)",
#             fontsize=10,
#         )
#         ax.set_title(
#             f"Dynamic Feature Importance ({self.model_type.upper()} SHAP Attribution)",
#             fontsize=12,
#             fontweight="bold",
#         )
#         ax.grid(axis="x", linestyle=":", alpha=0.5)

#         for bar in bars:
#             w = bar.get_width()
#             ax.text(
#                 w + max(plot_df["mean_abs_shap"]) * 0.012,
#                 bar.get_y() + bar.get_height() / 2,
#                 f"{w:.4f}",
#                 va="center",
#                 fontsize=8.2,
#                 color="#1F2937",
#             )
#         ax.set_xlim(0, max(plot_df["mean_abs_shap"]) * 1.14)

#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "shap_importance_ranking.png",
#             dpi=220,
#             bbox_inches="tight",
#         )
#         plt.close(fig)
#         return df

#     def _plot_scatter(
#         self, obs: np.ndarray, pred: np.ndarray, rmse: float, mae: float, r2: float
#     ) -> None:
#         if self.is_vci_target:
#             lo, hi = -10.0, 120.0
#             unit_label = "VCI3M (%)"
#             rmse_str, mae_str = f"{rmse:.2f}", f"{mae:.2f}"
#         else:
#             lo, hi = -0.05, 1.0
#             unit_label = self.target_variable.upper()
#             rmse_str, mae_str = f"{rmse:.4f}", f"{mae:.4f}"

#         in_bounds = (obs >= lo) & (obs <= hi) & (pred >= lo) & (pred <= hi)
#         ox, py = obs[in_bounds], pred[in_bounds]

#         fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=220)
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
#         ax.set_xlabel(f"Observed {unit_label}")
#         ax.set_ylabel(f"Predicted {unit_label}")
#         ax.set_title(
#             f"[{self.model_type.upper()}] Holdout Test Scatter (Pixel-Level)\n"
#             f"RMSE = {rmse_str} | MAE = {mae_str} | $R^2$ = {r2:.3f}",
#             fontweight="bold",
#         )
#         ax.legend(loc="upper left")
#         ax.grid(True, linestyle=":", alpha=0.4)
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "scatter_obs_pred.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)

#     def _plot_confusion_matrix(
#         self,
#         obs_cls: np.ndarray,
#         pred_cls: np.ndarray,
#         exact_acc: float,
#         within_one_acc: float,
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
#             f"[{self.model_type.upper()}] NDMA Drought Class Confusion Matrix\n"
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

#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)

# """
# src/analysis/evaluation_vci.py

# Holdout evaluation, multi-region county polygon aggregation, Kenyan-boundary-cropped
# static embedding clustering, and dynamic-only SHAP interpretability mirroring
# Lees et al. (2022), updated for the 47-county spatiotemporal split.
# """

# from pathlib import Path
# import pickle
# from typing import Dict, List, Optional, Tuple, Union

# import geopandas as gpd
# import matplotlib.dates as mdates
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import shapely
# from sklearn.cluster import KMeans
# from sklearn.metrics import (
#     accuracy_score,
#     confusion_matrix,
#     mean_absolute_error,
#     mean_squared_error,
#     r2_score,
# )
# import torch
# import torch.nn as nn
# import xarray as xr

# try:
#     import shap
# except ImportError:
#     shap = None

# from src.engineer.engineer import KENYA_COUNTY_SPLIT
# from src.models.dataloader import EALSTMDataLoader

# DYNAMIC_DISPLAY_NAMES: Dict[str, str] = {
#     "modis_VCI3M": "VCI3M",
#     "modis_VCI": "VCI1M",
#     "ndvi": "NDVI",
#     "chirps": "Precipitation",
#     "precipitation": "Precipitation",
#     "lst_day": "Daytime LST",
#     "lst_night": "Nighttime LST",
#     "total_evaporation": "Evaporation",
#     "e": "Evaporation",
#     "potential_evaporation": "Potential Evaporation",
#     "pev": "Potential Evaporation",
#     "volumetric_soil_water_layer_1": "Soil Moisture L1",
#     "swvl1": "Soil Moisture L1",
#     "volumetric_soil_water_layer_2": "Soil Moisture L2",
#     "swvl2": "Soil Moisture L2",
#     "volumetric_soil_water_layer_3": "Soil Moisture L3",
#     "swvl3": "Soil Moisture L3",
#     "volumetric_soil_water_layer_4": "Soil Moisture L4",
#     "swvl4": "Soil Moisture L4",
# }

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


# def classify_ndma_vci(vci: np.ndarray) -> np.ndarray:
#     """Maps continuous VCI3M values to NDMA 5-tier drought classes (0..4)."""
#     classes = np.full(vci.shape, 4, dtype=np.int64)  # >= 50: Wet
#     classes[vci < 50.0] = 3  # 35 to <50: Normal
#     classes[vci < 35.0] = 2  # 20 to <35: Moderate
#     classes[vci < 20.0] = 1  # 10 to <20: Severe
#     classes[vci < 10.0] = 0  # < 10: Extreme
#     return classes


# class DynamicSHAPWrapper(nn.Module):
#     """
#     Wraps EALSTMNetwork so SHAP GradientExplainer attributes predictions
#     exclusively to dynamic inputs `x_d` while holding each sample's static
#     attributes `x_s` fixed (mirroring Lees et al. 2022 Section 3.3 / Fig. 11).
#     """

#     def __init__(self, model: nn.Module, x_static_fixed: torch.Tensor):
#         super().__init__()
#         self.model = model
#         self.x_static_fixed = x_static_fixed

#     def forward(self, x_d: torch.Tensor) -> torch.Tensor:
#         if x_d.shape[0] != self.x_static_fixed.shape[0]:
#             x_s = self.x_static_fixed[: x_d.shape[0]]
#         else:
#             x_s = self.x_static_fixed
#         return self.model(x_d, x_s)


# class ModelEvaluator:
#     def __init__(
#         self,
#         data_path: Union[str, Path] = Path("data"),
#         target_variable: str = "modis_VCI3M",
#         device: str = "cpu",
#         counties_path: Optional[Union[str, Path]] = None,
#         county_name_col: Optional[str] = None,
#         target_counties: Optional[List[str]] = None,
#         experiment: str = "spatiotemporal_VCI3M",
#     ):
#         self.data_path = Path(data_path)
#         self.experiment = experiment
#         self.target_variable = target_variable
#         self.device = torch.device(device)
#         self.counties_path = (
#             Path(counties_path)
#             if counties_path is not None
#             else self.data_path / "boundaries/kenya_counties.gpkg"
#         )
#         self.county_name_col = county_name_col
#         self.target_counties = (
#             list(target_counties)
#             if target_counties is not None
#             else list(KENYA_COUNTY_SPLIT["test"])
#         )

#         self.analysis_dir = (
#             self.data_path / "models" / self.experiment / "ealstm" / "analysis"
#         )
#         self.analysis_dir.mkdir(parents=True, exist_ok=True)

#         (
#             self.all_counties_gdf,
#             self.kenya_boundary,
#             self.counties_gdf,
#             self.county_geometries,
#         ) = self._load_county_polygons()

#         norm_path = (
#             self.data_path / "features" / self.experiment / "normalizing_dict.pkl"
#         )
#         with norm_path.open("rb") as f:
#             self.norm_dict = pickle.load(f)

#     def _load_county_polygons(
#         self,
#     ) -> Tuple[
#         Optional[gpd.GeoDataFrame],
#         Optional[shapely.Geometry],
#         Optional[gpd.GeoDataFrame],
#         Dict[str, shapely.Geometry],
#     ]:
#         if self.counties_path is None or not self.counties_path.exists():
#             print(f"[Warning] County boundary file not found: {self.counties_path}")
#             return None, None, None, {}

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

#         kenya_geom = (
#             gdf.geometry.union_all()
#             if hasattr(gdf.geometry, "union_all")
#             else gdf.geometry.unary_union
#         )

#         def _norm_name(s: str) -> str:
#             return "".join(ch.lower() for ch in str(s) if ch.isalnum())

#         lookup = {_norm_name(val): idx for idx, val in gdf[col].items()}
#         matched_indices = []
#         county_geoms: Dict[str, shapely.Geometry] = {}

#         for req_name in self.target_counties:
#             key = _norm_name(req_name)
#             if key in lookup:
#                 row = gdf.loc[lookup[key]]
#                 matched_indices.append(lookup[key])
#                 county_geoms[req_name] = row.geometry
#             else:
#                 print(
#                     f"[Warning] Requested county '{req_name}' not found in {self.counties_path.name} "
#                     f"(available: {sorted(gdf[col].unique().tolist())})"
#                 )

#         target_gdf = gdf.loc[matched_indices].copy() if matched_indices else None
#         print(
#             f"Loaded {len(gdf)} polygon(s) from {self.counties_path} "
#             f"(column: '{col}', CRS: {gdf.crs}); matched {len(county_geoms)} target counties."
#         )
#         return gdf, kenya_geom, target_gdf, county_geoms

#     def _denormalize_target(self, arr: np.ndarray) -> np.ndarray:
#         if self.target_variable in self.norm_dict:
#             mean = self.norm_dict[self.target_variable]["mean"]
#             std = self.norm_dict[self.target_variable]["std"]
#             return arr * std + mean
#         return arr

#     def _resolve_dynamic_names(
#         self, sample_x_path: Path, dynamic_dim: int
#     ) -> Tuple[List[str], np.ndarray]:
#         with xr.open_dataset(sample_x_path) as x_ds:
#             raw_dyn_vars = [v for v in x_ds.data_vars if v != "spatial_ref"]

#         n_base = len(raw_dyn_vars)
#         n_month = 11
#         names: List[str] = []
#         is_month: List[bool] = []

#         if dynamic_dim == 2 * n_base + n_month:
#             for v in raw_dyn_vars:
#                 label = DYNAMIC_DISPLAY_NAMES.get(v, v)
#                 names.append(label)
#                 is_month.append(False)
#                 names.append(f"Spatial Mean {label}")
#                 is_month.append(False)
#         elif dynamic_dim == n_base + n_month:
#             for v in raw_dyn_vars:
#                 label = DYNAMIC_DISPLAY_NAMES.get(v, v)
#                 names.append(label)
#                 is_month.append(False)
#         else:
#             cont_dim = max(0, dynamic_dim - n_month)
#             for i in range(cont_dim):
#                 names.append(f"Dynamic Feature {i + 1}")
#                 is_month.append(False)

#         for m in range(1, n_month + 1):
#             names.append(f"Month {m}")
#             is_month.append(True)

#         return names[:dynamic_dim], np.array(is_month[:dynamic_dim], dtype=bool)

#     def evaluate_test_set(
#         self, model: nn.Module, split: str = "test"
#     ) -> Dict[str, object]:
#         model.eval()
#         eval_dir = self.data_path / "features" / self.experiment / split
#         eval_folders = sorted([
#             f
#             for f in eval_dir.iterdir()
#             if (f / "x.nc").exists() and (f / "y.nc").exists()
#         ])

#         loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode=split,
#             experiment=self.experiment,
#             batch_size=1024,
#             shuffle=False,
#             device=str(self.device),
#         )

#         all_obs, all_pred = [], []
#         county_records: List[Dict[str, object]] = []

#         county_masks: Dict[str, np.ndarray] = {}
#         with xr.open_dataset(eval_folders[0] / "x.nc") as ref_x:
#             lats = ref_x.lat.values
#             lons = ref_x.lon.values
#             lon_grid, lat_grid = np.meshgrid(lons, lats)
#             flat_lons = lon_grid.flatten()
#             flat_lats = lat_grid.flatten()

#             for cname, geom in self.county_geometries.items():
#                 if hasattr(shapely, "contains_xy"):
#                     mask = shapely.contains_xy(geom, flat_lons, flat_lats)
#                 else:
#                     pts = gpd.GeoSeries(
#                         gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                     )
#                     mask = pts.within(geom).to_numpy()
#                 county_masks[cname] = mask

#         with torch.no_grad():
#             for folder in eval_folders:
#                 data = loader._extract_pairs(folder)
#                 if data.historical.shape[0] == 0:
#                     continue

#                 x_d = torch.from_numpy(data.historical).float().to(self.device)
#                 x_s = torch.from_numpy(data.static).float().to(self.device)
#                 preds_norm = model(x_d, x_s).cpu().numpy().squeeze(-1)

#                 obs = self._denormalize_target(data.y.squeeze(-1))
#                 pred = self._denormalize_target(preds_norm)

#                 all_obs.append(obs)
#                 all_pred.append(pred)

#                 if county_masks:
#                     yr, mo = map(int, folder.name.split("_"))
#                     dt = pd.Timestamp(year=yr, month=mo, day=1)
#                     full_obs = np.full(flat_lats.shape, np.nan, dtype=np.float64)
#                     full_pred = np.full(flat_lats.shape, np.nan, dtype=np.float64)
#                     lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
#                     lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
#                     flat_idx = lat_idx * len(lons) + lon_idx
#                     full_obs[flat_idx] = obs
#                     full_pred[flat_idx] = pred

#                     for cname, cmask in county_masks.items():
#                         valid_c = cmask & np.isfinite(full_obs) & np.isfinite(full_pred)
#                         if valid_c.any():
#                             county_records.append({
#                                 "county": cname,
#                                 "date": dt,
#                                 "obs": float(np.mean(full_obs[valid_c])),
#                                 "pred": float(np.mean(full_pred[valid_c])),
#                                 "n_pixels": int(valid_c.sum()),
#                             })

#         obs_vec = np.concatenate(all_obs)
#         pred_vec = np.concatenate(all_pred)

#         rmse = float(np.sqrt(mean_squared_error(obs_vec, pred_vec)))
#         mae = float(mean_absolute_error(obs_vec, pred_vec))
#         r2 = float(r2_score(obs_vec, pred_vec))
#         r = float(np.corrcoef(obs_vec, pred_vec)[0, 1])

#         obs_cls = classify_ndma_vci(obs_vec)
#         pred_cls = classify_ndma_vci(pred_vec)
#         exact_acc = float(accuracy_score(obs_cls, pred_cls) * 100.0)
#         within_one_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)

#         print(
#             f"Global Holdout ({split.upper()}, {len(obs_vec):,} pixel-months across "
#             f"{len(self.target_counties)} counties) -> "
#             f"RMSE: {rmse:.3f} | MAE: {mae:.3f} | R2: {r2:.3f} | r: {r:.3f} | "
#             f"Class Acc: {exact_acc:.1f}% (Within +/-1 Class: {within_one_acc:.1f}%)"
#         )

#         self._plot_scatter(obs_vec, pred_vec, rmse, r2)
#         self._plot_confusion_matrix(obs_cls, pred_cls, exact_acc, within_one_acc)
#         self.cluster_static_embeddings(model, n_clusters=4)

#         county_df = pd.DataFrame(county_records)
#         county_metrics_df = self.evaluate_counties(county_df)

#         county_r2 = (
#             dict(zip(county_metrics_df["County"], county_metrics_df["R2"]))
#             if not county_metrics_df.empty
#             else {}
#         )
#         county_rmse = (
#             dict(zip(county_metrics_df["County"], county_metrics_df["RMSE"]))
#             if not county_metrics_df.empty
#             else {}
#         )

#         return {
#             "rmse": rmse,
#             "mae": mae,
#             "r2": r2,
#             "r": r,
#             "class_acc": exact_acc,
#             "within_one_acc": within_one_acc,
#             "county_r2": county_r2,
#             "county_rmse": county_rmse,
#             "county_metrics": county_metrics_df,
#             "county_df": county_df,
#         }

#     def evaluate_counties(self, county_df: pd.DataFrame) -> pd.DataFrame:
#         if county_df.empty:
#             print("[Warning] No county time-series records generated.")
#             return pd.DataFrame()

#         county_df.to_csv(self.analysis_dir / "county_timeseries.csv", index=False)
#         counties = [c for c in self.target_counties if c in county_df["county"].unique()]
#         metrics_rows = []

#         for cname in counties:
#             sub = county_df[county_df["county"] == cname].sort_values("date")
#             c_r2 = float(r2_score(sub["obs"], sub["pred"])) if len(sub) >= 2 else float("nan")
#             c_rmse = float(np.sqrt(mean_squared_error(sub["obs"], sub["pred"])))
#             c_mae = float(mean_absolute_error(sub["obs"], sub["pred"]))
#             metrics_rows.append({
#                 "County": cname,
#                 "Zone": COUNTY_AEZ_MAP.get(cname, "Sub-Humid/Humid"),
#                 "RMSE": round(c_rmse, 2),
#                 "MAE": round(c_mae, 2),
#                 "R2": round(c_r2, 3),
#                 "Avg_Pixels": round(float(sub["n_pixels"].mean()), 1),
#                 "Months": len(sub),
#             })

#         metrics_df = pd.DataFrame(metrics_rows)
#         metrics_df.to_csv(self.analysis_dir / "county_metrics.csv", index=False)

#         print("\n=== County-Level Holdout Performance (Polygon-Aggregated) ===")
#         print(metrics_df.to_string(index=False))
#         print()

#         n_c = len(counties)
#         ncols = 2 if n_c > 1 else 1
#         nrows = int(np.ceil(n_c / ncols))
#         fig, axes = plt.subplots(
#             nrows, ncols, figsize=(15, 3.3 * nrows), dpi=200, sharex=True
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
#                 label="Observed VCI3M",
#             )
#             ax.plot(
#                 sub["date"],
#                 sub["pred"],
#                 color="#2563EB",
#                 linewidth=1.8,
#                 linestyle="--",
#                 marker="s",
#                 markersize=3.0,
#                 label="EA-LSTM Forecast (1-mo)",
#             )
#             ax.set_title(
#                 f"{cname} ({row_m['Zone']})  |  RMSE = {row_m['RMSE']:.2f}  |  $R^2 = {row_m['R2']:.3f}$",
#                 fontsize=10.2,
#                 fontweight="bold",
#             )
#             ax.set_ylabel("VCI3M (%)")
#             ax.grid(True, linestyle=":", alpha=0.45)
#             ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
#             ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
#             if idx == 0:
#                 ax.legend(loc="upper left", fontsize=8.5, frameon=True)

#         for extra_ax in axes_flat[n_c:]:
#             extra_ax.set_visible(False)

#         fig.suptitle(
#             "Polygon-Aggregated County VCI3M Forecasts vs. Observations (Unseen Holdout Counties)",
#             fontsize=12.5,
#             fontweight="bold",
#             y=1.005,
#         )
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "county_timeseries.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)
#         return metrics_df

#     def cluster_static_embeddings(
#         self, model: nn.Module, n_clusters: int = 4
#     ) -> np.ndarray:
#         static_file = self.data_path / "features/static/data.nc"
#         static_norm_path = self.data_path / "features/static/normalizing_dict.pkl"
#         with static_norm_path.open("rb") as f:
#             static_norm = pickle.load(f)

#         with xr.open_dataset(static_file) as s_ds:
#             lats = s_ds.lat.values
#             lons = s_ds.lon.values
#             n_lat, n_lon = len(lats), len(lons)

#             s_list = []
#             for v in s_ds.data_vars:
#                 if v == "spatial_ref":
#                     continue
#                 arr = s_ds[v].values
#                 if v in static_norm:
#                     arr = (arr - static_norm[v]["mean"]) / static_norm[v]["std"]
#                 s_list.append(arr)

#             s_stack = np.stack(s_list, axis=-1).reshape(n_lat * n_lon, -1)

#         lon_grid, lat_grid = np.meshgrid(lons, lats)
#         flat_lons = lon_grid.flatten()
#         flat_lats = lat_grid.flatten()

#         if self.kenya_boundary is not None:
#             if hasattr(shapely, "contains_xy"):
#                 in_kenya = shapely.contains_xy(
#                     self.kenya_boundary, flat_lons, flat_lats
#                 )
#             else:
#                 pts = gpd.GeoSeries(
#                     gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                 )
#                 in_kenya = pts.within(self.kenya_boundary).to_numpy()
#         else:
#             in_kenya = np.ones(len(flat_lats), dtype=bool)

#         valid_mask = in_kenya & np.isfinite(s_stack).all(axis=1)
#         x_s_valid = torch.from_numpy(s_stack[valid_mask]).float().to(self.device)

#         model.eval()
#         with torch.no_grad():
#             embeddings = model.get_static_embeddings(x_s_valid).cpu().numpy()

#         kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#         labels = kmeans.fit_predict(embeddings)
#         print(
#             f"Clustered {len(embeddings)} Kenyan static pixel embeddings into {n_clusters} regimes."
#         )

#         cluster_grid = np.full((n_lat * n_lon,), np.nan, dtype=np.float32)
#         cluster_grid[valid_mask] = labels
#         cluster_grid = cluster_grid.reshape(n_lat, n_lon)

#         fig, ax = plt.subplots(figsize=(8.2, 8.8), dpi=220)
#         cmap = plt.get_cmap("Set2", n_clusters)

#         im = ax.pcolormesh(
#             lons,
#             lats,
#             cluster_grid,
#             cmap=cmap,
#             vmin=-0.5,
#             vmax=n_clusters - 0.5,
#             shading="auto",
#         )

#         if self.all_counties_gdf is not None:
#             self.all_counties_gdf.boundary.plot(
#                 ax=ax, color="#374151", linewidth=0.45, alpha=0.75
#             )
#             if self.counties_gdf is not None:
#                 self.counties_gdf.boundary.plot(
#                     ax=ax, color="#DC2626", linewidth=1.1, label="Holdout Test Counties"
#                 )
#             gpd.GeoSeries([self.kenya_boundary], crs="EPSG:4326").boundary.plot(
#                 ax=ax, color="#111827", linewidth=1.3
#             )
#             minx, miny, maxx, maxy = self.kenya_boundary.bounds
#             pad = 0.25
#             ax.set_xlim(minx - pad, maxx + pad)
#             ax.set_ylim(miny - pad, maxy + pad)

#         cbar = plt.colorbar(
#             im, ax=ax, ticks=range(n_clusters), fraction=0.042, pad=0.03
#         )
#         cbar.ax.set_yticklabels([f"Regime {i + 1}" for i in range(n_clusters)])
#         cbar.set_label("Learned Static Input-Gate Cluster", fontsize=10)

#         ax.set_title(
#             "EA-LSTM Static Embedding Clusters (Red Outline = Holdout Test Counties)",
#             fontsize=11.5,
#             fontweight="bold",
#         )
#         ax.set_xlabel("Longitude (°E)")
#         ax.set_ylabel("Latitude (°N)")
#         ax.grid(True, linestyle=":", alpha=0.35)
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "static_clusters_map.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)
#         return cluster_grid

#     def compute_shap_ranking(
#         self,
#         model: nn.Module,
#         feature_names: Optional[List[str]] = None,
#         num_samples: int = 200,
#         include_month_onehot: bool = False,
#         split: str = "test",
#     ) -> pd.DataFrame:
#         if shap is None:
#             raise ImportError("Install `shap` (`pip install shap`) to run SHAP attribution.")

#         eval_dir = self.data_path / "features" / self.experiment / split
#         eval_folders = sorted([
#             f
#             for f in eval_dir.iterdir()
#             if (f / "x.nc").exists() and (f / "y.nc").exists()
#         ])
#         sample_x = eval_folders[0] / "x.nc"

#         loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode=split,
#             experiment=self.experiment,
#             batch_size=512,
#             shuffle=False,
#             device=str(self.device),
#         )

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

#         bg_idx = perm[:n_bg]
#         ev_idx = perm[n_bg : n_bg + n_eval]

#         xd_bg = xd_all[bg_idx].to(self.device)
#         xs_bg = xs_all[bg_idx].to(self.device)
#         xd_ev = xd_all[ev_idx].to(self.device)
#         xs_ev = xs_all[ev_idx].to(self.device)

#         dynamic_dim = xd_ev.shape[-1]
#         if feature_names is not None and len(feature_names) >= dynamic_dim:
#             dyn_names = list(feature_names[:dynamic_dim])
#             is_month = np.array(
#                 [n.lower().startswith("month") for n in dyn_names], dtype=bool
#             )
#         else:
#             dyn_names, is_month = self._resolve_dynamic_names(sample_x, dynamic_dim)

#         model.eval()
#         wrapper_bg = DynamicSHAPWrapper(model, xs_bg)
#         explainer = shap.GradientExplainer(wrapper_bg, xd_bg)

#         wrapper_bg.x_static_fixed = xs_ev
#         shap_vals = explainer.shap_values(xd_ev)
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
#         df.to_csv(self.analysis_dir / "shap_dynamic_ranking.csv", index=False)

#         top_pairs = [
#             (row["feature"], round(float(row["mean_abs_shap"]), 4))
#             for _, row in df.head(5).iterrows()
#         ]
#         print(f"Dynamic-only SHAP ranking generated successfully. Top 5: {top_pairs}")

#         plot_df = df.iloc[::-1]
#         colors = [
#             "#0D9488" if "Spatial Mean" in f else "#1D4ED8"
#             for f in plot_df["feature"]
#         ]

#         fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
#         bars = ax.barh(
#             plot_df["feature"], plot_df["mean_abs_shap"], color=colors, height=0.72
#         )
#         ax.set_xlabel(
#             "Mean |SHAP Value| Across Antecedent Timesteps (t-3, t-2, t-1)",
#             fontsize=10,
#         )
#         ax.set_title(
#             "Dynamic Feature Importance (EA-LSTM SHAP Attribution)",
#             fontsize=12,
#             fontweight="bold",
#         )
#         ax.grid(axis="x", linestyle=":", alpha=0.5)

#         for bar in bars:
#             w = bar.get_width()
#             ax.text(
#                 w + max(plot_df["mean_abs_shap"]) * 0.012,
#                 bar.get_y() + bar.get_height() / 2,
#                 f"{w:.4f}",
#                 va="center",
#                 fontsize=8.2,
#                 color="#1F2937",
#             )
#         ax.set_xlim(0, max(plot_df["mean_abs_shap"]) * 1.14)

#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "shap_importance_ranking.png",
#             dpi=220,
#             bbox_inches="tight",
#         )
#         plt.close(fig)
#         return df

#     def _plot_scatter(
#         self, obs: np.ndarray, pred: np.ndarray, rmse: float, r2: float
#     ) -> None:
#         in_bounds = (
#             (obs >= -10.0) & (obs <= 120.0) & (pred >= -10.0) & (pred <= 120.0)
#         )
#         ox, py = obs[in_bounds], pred[in_bounds]

#         fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=220)
#         hb = ax.hexbin(
#             ox,
#             py,
#             gridsize=55,
#             extent=(-10, 120, -10, 120),
#             cmap="viridis",
#             mincnt=1,
#             bins="log",
#         )
#         plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="log10(Pixel Count)")
#         ax.plot([-10, 120], [-10, 120], "r--", linewidth=1.4, label="1:1 Line")
#         ax.set_xlim(-10, 120)
#         ax.set_ylim(-10, 120)
#         ax.set_aspect("equal", adjustable="box")
#         ax.set_xlabel("Observed VCI3M (%)")
#         ax.set_ylabel("Predicted VCI3M (%)")
#         ax.set_title(
#             f"Holdout Test Scatter (Pixel-Level)\nRMSE = {rmse:.2f} | $R^2$ = {r2:.3f}",
#             fontweight="bold",
#         )
#         ax.legend(loc="upper left")
#         ax.grid(True, linestyle=":", alpha=0.4)
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "scatter_obs_pred.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)

#     def _plot_confusion_matrix(
#         self,
#         obs_cls: np.ndarray,
#         pred_cls: np.ndarray,
#         exact_acc: float,
#         within_one_acc: float,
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
#             f"NDMA Drought Class Confusion Matrix\nExact: {exact_acc:.1f}% | Within ±1 Class: {within_one_acc:.1f}%",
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

#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)


# """
# src/analysis/evaluation_vci.py

# Holdout evaluation, multi-region county polygon aggregation, Kenyan-boundary-cropped
# static embedding clustering, and dynamic-only SHAP interpretability mirroring
# Lees et al. (2022).
# """

# from pathlib import Path
# import pickle
# from typing import Dict, List, Optional, Tuple, Union

# import geopandas as gpd
# import matplotlib.dates as mdates
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import shapely
# from sklearn.cluster import KMeans
# from sklearn.metrics import (
#     accuracy_score,
#     confusion_matrix,
#     mean_absolute_error,
#     mean_squared_error,
#     r2_score,
# )
# import torch
# import torch.nn as nn
# import xarray as xr

# try:
#     import shap
# except ImportError:
#     shap = None

# from src.models.dataloader import EALSTMDataLoader

# DYNAMIC_DISPLAY_NAMES: Dict[str, str] = {
#     "modis_VCI3M": "VCI3M",
#     "modis_VCI": "VCI1M",
#     "ndvi": "NDVI",
#     "chirps": "Precipitation",
#     "precipitation": "Precipitation",
#     "total_evaporation": "Evaporation",
#     "e": "Evaporation",
#     "potential_evaporation": "Potential Evaporation",
#     "pev": "Potential Evaporation",
#     "volumetric_soil_water_layer_1": "Soil Moisture L1",
#     "swvl1": "Soil Moisture L1",
#     "volumetric_soil_water_layer_2": "Soil Moisture L2",
#     "swvl2": "Soil Moisture L2",
#     "volumetric_soil_water_layer_3": "Soil Moisture L3",
#     "swvl3": "Soil Moisture L3",
#     "volumetric_soil_water_layer_4": "Soil Moisture L4",
#     "swvl4": "Soil Moisture L4",
# }

# NDMA_LABELS = [
#     "Extreme (<10)",
#     "Severe (10-20)",
#     "Moderate (21-34)",
#     "Normal (35-50)",
#     "Wet (>=50)",
# ]


# def classify_ndma_vci(vci: np.ndarray) -> np.ndarray:
#     """Maps continuous VCI3M values to NDMA 5-tier drought classes (0..4)."""
#     classes = np.full(vci.shape, 4, dtype=np.int64)  # >= 50: Wet
#     classes[vci < 50.0] = 3  # 35 to <50: Normal
#     classes[vci < 35.0] = 2  # 20 to <35: Moderate
#     classes[vci < 20.0] = 1  # 10 to <20: Severe
#     classes[vci < 10.0] = 0  # < 10: Extreme
#     return classes


# class DynamicSHAPWrapper(nn.Module):
#     """
#     Wraps EALSTMNetwork so SHAP GradientExplainer attributes predictions
#     exclusively to dynamic inputs `x_d` while holding each sample's static
#     attributes `x_s` fixed (mirroring Lees et al. 2022 Section 3.3 / Fig. 11).
#     """

#     def __init__(self, model: nn.Module, x_static_fixed: torch.Tensor):
#         super().__init__()
#         self.model = model
#         self.x_static_fixed = x_static_fixed

#     def forward(self, x_d: torch.Tensor) -> torch.Tensor:
#         if x_d.shape[0] != self.x_static_fixed.shape[0]:
#             x_s = self.x_static_fixed[: x_d.shape[0]]
#         else:
#             x_s = self.x_static_fixed
#         return self.model(x_d, x_s)


# class ModelEvaluator:
#     def __init__(
#         self,
#         data_path: Union[str, Path] = Path("data"),
#         target_variable: str = "modis_VCI3M",
#         device: str = "cpu",
#         counties_path: Optional[Union[str, Path]] = None,
#         county_name_col: Optional[str] = None,
#         target_counties: Optional[List[str]] = None,
#         experiment: str = "unsmoothed_one_month_forecast_VCI3M",
#     ):
#         self.data_path = Path(data_path)
#         self.experiment = experiment
#         self.target_variable = target_variable
#         self.device = torch.device(device)
#         self.counties_path = Path(counties_path) if counties_path is not None else None
#         self.county_name_col = county_name_col
#         self.target_counties = target_counties or [
#             "Marsabit",
#             "Mandera",
#             "Turkana",
#             "Wajir",
#         ]

#         self.analysis_dir = (
#             self.data_path / "models" / self.experiment / "ealstm" / "analysis"
#         )
#         self.analysis_dir.mkdir(parents=True, exist_ok=True)

#         (
#             self.all_counties_gdf,
#             self.kenya_boundary,
#             self.counties_gdf,
#             self.county_geometries,
#         ) = self._load_county_polygons()

#         norm_path = (
#             self.data_path / "features" / self.experiment / "normalizing_dict.pkl"
#         )
#         with norm_path.open("rb") as f:
#             self.norm_dict = pickle.load(f)

#     def _load_county_polygons(
#         self,
#     ) -> Tuple[
#         Optional[gpd.GeoDataFrame],
#         Optional[shapely.Geometry],
#         Optional[gpd.GeoDataFrame],
#         Dict[str, shapely.Geometry],
#     ]:
#         if self.counties_path is None or not self.counties_path.exists():
#             print(f"[Warning] County boundary file not found: {self.counties_path}")
#             return None, None, None, {}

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

#         kenya_geom = (
#             gdf.geometry.union_all()
#             if hasattr(gdf.geometry, "union_all")
#             else gdf.geometry.unary_union
#         )

#         def _norm_name(s: str) -> str:
#             return "".join(ch.lower() for ch in str(s) if ch.isalnum())

#         lookup = {_norm_name(val): idx for idx, val in gdf[col].items()}
#         matched_indices = []
#         county_geoms: Dict[str, shapely.Geometry] = {}

#         for req_name in self.target_counties:
#             key = _norm_name(req_name)
#             if key in lookup:
#                 row = gdf.loc[lookup[key]]
#                 matched_indices.append(lookup[key])
#                 county_geoms[req_name] = row.geometry
#             else:
#                 print(
#                     f"[Warning] Requested county '{req_name}' not found in {self.counties_path.name} "
#                     f"(available: {sorted(gdf[col].unique().tolist())})"
#                 )

#         target_gdf = gdf.loc[matched_indices].copy() if matched_indices else None
#         print(
#             f"Loaded {len(gdf)} polygon(s) from {self.counties_path} "
#             f"(column: '{col}', CRS: {gdf.crs}); matched {len(county_geoms)} target counties."
#         )
#         return gdf, kenya_geom, target_gdf, county_geoms

#     def _denormalize_target(self, arr: np.ndarray) -> np.ndarray:
#         if self.target_variable in self.norm_dict:
#             mean = self.norm_dict[self.target_variable]["mean"]
#             std = self.norm_dict[self.target_variable]["std"]
#             return arr * std + mean
#         return arr

#     def _resolve_dynamic_names(
#         self, sample_x_path: Path, dynamic_dim: int
#     ) -> Tuple[List[str], np.ndarray]:
#         with xr.open_dataset(sample_x_path) as x_ds:
#             raw_dyn_vars = [v for v in x_ds.data_vars if v != "spatial_ref"]

#         n_base = len(raw_dyn_vars)
#         n_month = 11
#         names: List[str] = []
#         is_month: List[bool] = []

#         if dynamic_dim == 2 * n_base + n_month:
#             for v in raw_dyn_vars:
#                 label = DYNAMIC_DISPLAY_NAMES.get(v, v)
#                 names.append(label)
#                 is_month.append(False)
#                 names.append(f"Spatial Mean {label}")
#                 is_month.append(False)
#         elif dynamic_dim == n_base + n_month:
#             for v in raw_dyn_vars:
#                 label = DYNAMIC_DISPLAY_NAMES.get(v, v)
#                 names.append(label)
#                 is_month.append(False)
#         else:
#             cont_dim = max(0, dynamic_dim - n_month)
#             for i in range(cont_dim):
#                 names.append(f"Dynamic Feature {i + 1}")
#                 is_month.append(False)

#         for m in range(1, n_month + 1):
#             names.append(f"Month {m}")
#             is_month.append(True)

#         return names[:dynamic_dim], np.array(is_month[:dynamic_dim], dtype=bool)

#     def evaluate_test_set(self, model: nn.Module) -> Dict[str, object]:
#         model.eval()
#         test_dir = self.data_path / "features" / self.experiment / "test"
#         test_folders = sorted([
#             f
#             for f in test_dir.iterdir()
#             if (f / "x.nc").exists() and (f / "y.nc").exists()
#         ])

#         loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode="test",
#             experiment=self.experiment,
#             batch_size=1024,
#             shuffle=False,
#             device=str(self.device),
#         )

#         all_obs, all_pred = [], []
#         county_records: List[Dict[str, object]] = []

#         county_masks: Dict[str, np.ndarray] = {}
#         with xr.open_dataset(test_folders[0] / "x.nc") as ref_x:
#             lats = ref_x.lat.values
#             lons = ref_x.lon.values
#             lon_grid, lat_grid = np.meshgrid(lons, lats)
#             flat_lons = lon_grid.flatten()
#             flat_lats = lat_grid.flatten()

#             for cname, geom in self.county_geometries.items():
#                 if hasattr(shapely, "contains_xy"):
#                     mask = shapely.contains_xy(geom, flat_lons, flat_lats)
#                 else:
#                     pts = gpd.GeoSeries(
#                         gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                     )
#                     mask = pts.within(geom).to_numpy()
#                 county_masks[cname] = mask

#         with torch.no_grad():
#             for folder in test_folders:
#                 data = loader._extract_pairs(folder)
#                 if data.historical.shape[0] == 0:
#                     continue

#                 x_d = torch.from_numpy(data.historical).float().to(self.device)
#                 x_s = torch.from_numpy(data.static).float().to(self.device)
#                 preds_norm = model(x_d, x_s).cpu().numpy().squeeze(-1)

#                 obs = self._denormalize_target(data.y.squeeze(-1))
#                 pred = self._denormalize_target(preds_norm)

#                 all_obs.append(obs)
#                 all_pred.append(pred)

#                 if county_masks:
#                     yr, mo = map(int, folder.name.split("_"))
#                     dt = pd.Timestamp(year=yr, month=mo, day=1)
#                     full_obs = np.full(flat_lats.shape, np.nan, dtype=np.float64)
#                     full_pred = np.full(flat_lats.shape, np.nan, dtype=np.float64)
#                     lat_idx = np.abs(lats[None, :] - data.latlons[:, 0:1]).argmin(axis=1)
#                     lon_idx = np.abs(lons[None, :] - data.latlons[:, 1:2]).argmin(axis=1)
#                     flat_idx = lat_idx * len(lons) + lon_idx
#                     full_obs[flat_idx] = obs
#                     full_pred[flat_idx] = pred

#                     for cname, cmask in county_masks.items():
#                         valid_c = cmask & np.isfinite(full_obs) & np.isfinite(full_pred)
#                         if valid_c.any():
#                             county_records.append({
#                                 "county": cname,
#                                 "date": dt,
#                                 "obs": float(np.mean(full_obs[valid_c])),
#                                 "pred": float(np.mean(full_pred[valid_c])),
#                                 "n_pixels": int(valid_c.sum()),
#                             })

#         obs_vec = np.concatenate(all_obs)
#         pred_vec = np.concatenate(all_pred)

#         rmse = float(np.sqrt(mean_squared_error(obs_vec, pred_vec)))
#         mae = float(mean_absolute_error(obs_vec, pred_vec))
#         r2 = float(r2_score(obs_vec, pred_vec))
#         r = float(np.corrcoef(obs_vec, pred_vec)[0, 1])

#         obs_cls = classify_ndma_vci(obs_vec)
#         pred_cls = classify_ndma_vci(pred_vec)
#         exact_acc = float(accuracy_score(obs_cls, pred_cls) * 100.0)
#         within_one_acc = float(np.mean(np.abs(obs_cls - pred_cls) <= 1) * 100.0)

#         print(
#             f"Test Set Evaluation -> RMSE: {rmse:.3f} | MAE: {mae:.3f} | "
#             f"R2: {r2:.3f} | r: {r:.3f} | Class Acc: {exact_acc:.1f}% "
#             f"(Within +/-1 Class: {within_one_acc:.1f}%)"
#         )

#         self._plot_scatter(obs_vec, pred_vec, rmse, r2)
#         self._plot_confusion_matrix(obs_cls, pred_cls, exact_acc, within_one_acc)
#         self.cluster_static_embeddings(model, n_clusters=4)

#         county_df = pd.DataFrame(county_records)
#         county_r2 = self.evaluate_counties(county_df)

#         return {
#             "rmse": rmse,
#             "mae": mae,
#             "r2": r2,
#             "r": r,
#             "class_acc": exact_acc,
#             "within_one_acc": within_one_acc,
#             "county_r2": county_r2,
#             "county_df": county_df,
#         }

#     def evaluate_counties(self, county_df: pd.DataFrame) -> Dict[str, float]:
#         if county_df.empty:
#             print("[Warning] No county time-series records generated.")
#             return {}

#         county_df.to_csv(self.analysis_dir / "county_timeseries.csv", index=False)
#         counties = [c for c in self.target_counties if c in county_df["county"].unique()]
#         r2_summary: Dict[str, float] = {}
#         metrics_rows = []

#         for cname in counties:
#             sub = county_df[county_df["county"] == cname].sort_values("date")
#             c_r2 = float(r2_score(sub["obs"], sub["pred"])) if len(sub) >= 2 else float("nan")
#             c_rmse = float(np.sqrt(mean_squared_error(sub["obs"], sub["pred"])))
#             c_mae = float(mean_absolute_error(sub["obs"], sub["pred"]))
#             r2_summary[cname] = round(c_r2, 3)
#             metrics_rows.append({
#                 "County": cname,
#                 "R2": round(c_r2, 3),
#                 "RMSE": round(c_rmse, 2),
#                 "MAE": round(c_mae, 2),
#                 "Months": len(sub),
#             })

#         pd.DataFrame(metrics_rows).to_csv(
#             self.analysis_dir / "county_metrics.csv", index=False
#         )
#         print(f"County-level evaluation completed (polygon). R2 summary: {r2_summary}")

#         n_c = len(counties)
#         ncols = 2 if n_c > 1 else 1
#         nrows = int(np.ceil(n_c / ncols))
#         fig, axes = plt.subplots(
#             nrows, ncols, figsize=(14, 3.6 * nrows), dpi=200, sharex=True
#         )
#         axes_flat = np.atleast_1d(axes).flatten()

#         for idx, cname in enumerate(counties):
#             ax = axes_flat[idx]
#             sub = county_df[county_df["county"] == cname].sort_values("date")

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
#                 label="Observed VCI3M",
#             )
#             ax.plot(
#                 sub["date"],
#                 sub["pred"],
#                 color="#2563EB",
#                 linewidth=1.8,
#                 linestyle="--",
#                 marker="s",
#                 markersize=3.0,
#                 label="EA-LSTM Forecast (1-mo)",
#             )
#             c_rmse = np.sqrt(mean_squared_error(sub["obs"], sub["pred"]))
#             ax.set_title(
#                 f"{cname} County  |  $R^2 = {r2_summary[cname]:.3f}$  |  RMSE = {c_rmse:.2f}",
#                 fontsize=10.5,
#                 fontweight="bold",
#             )
#             ax.set_ylabel("VCI3M (%)")
#             ax.grid(True, linestyle=":", alpha=0.45)
#             ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
#             ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
#             if idx == 0:
#                 ax.legend(loc="upper left", fontsize=8.5, frameon=True)

#         for extra_ax in axes_flat[n_c:]:
#             extra_ax.set_visible(False)

#         fig.suptitle(
#             "Polygon-Aggregated County VCI3M Forecasts vs. Observations (Holdout Test Set)",
#             fontsize=12.5,
#             fontweight="bold",
#             y=1.01,
#         )
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "county_timeseries.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)
#         return r2_summary

#     def cluster_static_embeddings(
#         self, model: nn.Module, n_clusters: int = 4
#     ) -> np.ndarray:
#         static_file = self.data_path / "features/static/data.nc"
#         static_norm_path = self.data_path / "features/static/normalizing_dict.pkl"
#         with static_norm_path.open("rb") as f:
#             static_norm = pickle.load(f)

#         with xr.open_dataset(static_file) as s_ds:
#             lats = s_ds.lat.values
#             lons = s_ds.lon.values
#             n_lat, n_lon = len(lats), len(lons)

#             s_list = []
#             for v in s_ds.data_vars:
#                 if v == "spatial_ref":
#                     continue
#                 arr = s_ds[v].values
#                 if v in static_norm:
#                     arr = (arr - static_norm[v]["mean"]) / static_norm[v]["std"]
#                 s_list.append(arr)

#             s_stack = np.stack(s_list, axis=-1).reshape(n_lat * n_lon, -1)

#         lon_grid, lat_grid = np.meshgrid(lons, lats)
#         flat_lons = lon_grid.flatten()
#         flat_lats = lat_grid.flatten()

#         if self.kenya_boundary is not None:
#             if hasattr(shapely, "contains_xy"):
#                 in_kenya = shapely.contains_xy(
#                     self.kenya_boundary, flat_lons, flat_lats
#                 )
#             else:
#                 pts = gpd.GeoSeries(
#                     gpd.points_from_xy(flat_lons, flat_lats), crs="EPSG:4326"
#                 )
#                 in_kenya = pts.within(self.kenya_boundary).to_numpy()
#         else:
#             in_kenya = np.ones(len(flat_lats), dtype=bool)

#         valid_mask = in_kenya & np.isfinite(s_stack).all(axis=1)
#         x_s_valid = torch.from_numpy(s_stack[valid_mask]).float().to(self.device)

#         model.eval()
#         with torch.no_grad():
#             embeddings = model.get_static_embeddings(x_s_valid).cpu().numpy()

#         kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#         labels = kmeans.fit_predict(embeddings)
#         print(
#             f"Clustered {len(embeddings)} Kenyan static pixel embeddings into {n_clusters} regimes."
#         )

#         cluster_grid = np.full((n_lat * n_lon,), np.nan, dtype=np.float32)
#         cluster_grid[valid_mask] = labels
#         cluster_grid = cluster_grid.reshape(n_lat, n_lon)

#         fig, ax = plt.subplots(figsize=(8.2, 8.8), dpi=220)
#         cmap = plt.get_cmap("Set2", n_clusters)

#         im = ax.pcolormesh(
#             lons,
#             lats,
#             cluster_grid,
#             cmap=cmap,
#             vmin=-0.5,
#             vmax=n_clusters - 0.5,
#             shading="auto",
#         )

#         if self.all_counties_gdf is not None:
#             self.all_counties_gdf.boundary.plot(
#                 ax=ax, color="#374151", linewidth=0.45, alpha=0.75
#             )
#             gpd.GeoSeries([self.kenya_boundary], crs="EPSG:4326").boundary.plot(
#                 ax=ax, color="#111827", linewidth=1.3
#             )
#             minx, miny, maxx, maxy = self.kenya_boundary.bounds
#             pad = 0.25
#             ax.set_xlim(minx - pad, maxx + pad)
#             ax.set_ylim(miny - pad, maxy + pad)

#         cbar = plt.colorbar(
#             im, ax=ax, ticks=range(n_clusters), fraction=0.042, pad=0.03
#         )
#         cbar.ax.set_yticklabels([f"Regime {i + 1}" for i in range(n_clusters)])
#         cbar.set_label("Learned Static Input-Gate Cluster", fontsize=10)

#         ax.set_title(
#             "EA-LSTM Static Embedding Clusters (Cropped to Kenya)",
#             fontsize=12,
#             fontweight="bold",
#         )
#         ax.set_xlabel("Longitude (°E)")
#         ax.set_ylabel("Latitude (°N)")
#         ax.grid(True, linestyle=":", alpha=0.35)
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "static_clusters_map.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)
#         return cluster_grid

#     def compute_shap_ranking(
#         self,
#         model: nn.Module,
#         feature_names: Optional[List[str]] = None,
#         num_samples: int = 200,
#         include_month_onehot: bool = False,
#     ) -> pd.DataFrame:
#         if shap is None:
#             raise ImportError("Install `shap` (`pip install shap`) to run SHAP attribution.")

#         test_dir = self.data_path / "features" / self.experiment / "test"
#         test_folders = sorted([
#             f
#             for f in test_dir.iterdir()
#             if (f / "x.nc").exists() and (f / "y.nc").exists()
#         ])
#         sample_x = test_folders[0] / "x.nc"

#         loader = EALSTMDataLoader(
#             data_path=self.data_path,
#             mode="test",
#             experiment=self.experiment,
#             batch_size=512,
#             shuffle=False,
#             device=str(self.device),
#         )

#         # Stratified multi-month sampling across all test months so broadcasted
#         # national Spatial Mean channels retain their inter-monthly variance
#         target_pool = max(num_samples * 2, 400)
#         per_month_cap = max(12, int(np.ceil(target_pool / max(1, len(test_folders)))))
#         rng = np.random.default_rng(42)

#         xd_chunks, xs_chunks = [], []
#         for folder in test_folders:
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

#         bg_idx = perm[:n_bg]
#         ev_idx = perm[n_bg : n_bg + n_eval]

#         xd_bg = xd_all[bg_idx].to(self.device)
#         xs_bg = xs_all[bg_idx].to(self.device)
#         xd_ev = xd_all[ev_idx].to(self.device)
#         xs_ev = xs_all[ev_idx].to(self.device)

#         dynamic_dim = xd_ev.shape[-1]
#         if feature_names is not None and len(feature_names) >= dynamic_dim:
#             dyn_names = list(feature_names[:dynamic_dim])
#             is_month = np.array(
#                 [n.lower().startswith("month") for n in dyn_names], dtype=bool
#             )
#         else:
#             dyn_names, is_month = self._resolve_dynamic_names(sample_x, dynamic_dim)

#         model.eval()
#         wrapper_bg = DynamicSHAPWrapper(model, xs_bg)
#         explainer = shap.GradientExplainer(wrapper_bg, xd_bg)

#         wrapper_bg.x_static_fixed = xs_ev
#         shap_vals = explainer.shap_values(xd_ev)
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
#         df.to_csv(self.analysis_dir / "shap_dynamic_ranking.csv", index=False)

#         top_pairs = [
#             (row["feature"], round(float(row["mean_abs_shap"]), 4))
#             for _, row in df.head(5).iterrows()
#         ]
#         print(f"Dynamic-only SHAP ranking generated successfully. Top 5: {top_pairs}")

#         plot_df = df.iloc[::-1]
#         colors = [
#             "#0D9488" if "Spatial Mean" in f else "#1D4ED8"
#             for f in plot_df["feature"]
#         ]

#         fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=220)
#         bars = ax.barh(
#             plot_df["feature"], plot_df["mean_abs_shap"], color=colors, height=0.72
#         )
#         ax.set_xlabel(
#             "Mean |SHAP Value| Across Antecedent Timesteps (t-3, t-2, t-1)",
#             fontsize=10,
#         )
#         ax.set_title(
#             "Dynamic Feature Importance (EA-LSTM SHAP Attribution)",
#             fontsize=12,
#             fontweight="bold",
#         )
#         ax.grid(axis="x", linestyle=":", alpha=0.5)

#         for bar in bars:
#             w = bar.get_width()
#             ax.text(
#                 w + max(plot_df["mean_abs_shap"]) * 0.012,
#                 bar.get_y() + bar.get_height() / 2,
#                 f"{w:.4f}",
#                 va="center",
#                 fontsize=8.2,
#                 color="#1F2937",
#             )
#         ax.set_xlim(0, max(plot_df["mean_abs_shap"]) * 1.14)

#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "shap_importance_ranking.png",
#             dpi=220,
#             bbox_inches="tight",
#         )
#         plt.close(fig)
#         return df

#     def _plot_scatter(
#         self, obs: np.ndarray, pred: np.ndarray, rmse: float, r2: float
#     ) -> None:
#         in_bounds = (
#             (obs >= -10.0) & (obs <= 120.0) & (pred >= -10.0) & (pred <= 120.0)
#         )
#         ox, py = obs[in_bounds], pred[in_bounds]

#         fig, ax = plt.subplots(figsize=(7.0, 6.2), dpi=220)
#         hb = ax.hexbin(
#             ox,
#             py,
#             gridsize=55,
#             extent=(-10, 120, -10, 120),
#             cmap="viridis",
#             mincnt=1,
#             bins="log",
#         )
#         plt.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label="log10(Pixel Count)")
#         ax.plot([-10, 120], [-10, 120], "r--", linewidth=1.4, label="1:1 Line")
#         ax.set_xlim(-10, 120)
#         ax.set_ylim(-10, 120)
#         ax.set_aspect("equal", adjustable="box")
#         ax.set_xlabel("Observed VCI3M (%)")
#         ax.set_ylabel("Predicted VCI3M (%)")
#         ax.set_title(
#             f"Holdout Test Scatter (Pixel-Level)\nRMSE = {rmse:.2f} | $R^2$ = {r2:.3f}",
#             fontweight="bold",
#         )
#         ax.legend(loc="upper left")
#         ax.grid(True, linestyle=":", alpha=0.4)
#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "scatter_obs_pred.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)

#     def _plot_confusion_matrix(
#         self,
#         obs_cls: np.ndarray,
#         pred_cls: np.ndarray,
#         exact_acc: float,
#         within_one_acc: float,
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
#             f"NDMA Drought Class Confusion Matrix\nExact: {exact_acc:.1f}% | Within ±1 Class: {within_one_acc:.1f}%",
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

#         plt.tight_layout()
#         plt.savefig(
#             self.analysis_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight"
#         )
#         plt.close(fig)