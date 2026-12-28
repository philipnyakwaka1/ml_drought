"""
src/engineer/engineer.py

Streamlined feature engineering for VCI (`modis_VCI` & `modis_VCI3M`) drought
forecasting across variable lookback windows (`pred_months`), forecast lead
horizons (`forecast_horizon`), mandatory validation splits, spatiotemporal
county splitting, dynamic/static include-exclude filtering, and `nostat` mode.
"""

import calendar
from collections import defaultdict
from datetime import date, datetime
import fnmatch
from pathlib import Path
import pickle
import re
from typing import DefaultDict, Dict, List, Optional, Sequence, Tuple, Union

import geopandas as gpd
import numpy as np
import shapely
import xarray as xr

from .utils import minus_months


# Stratified 47-county spatiotemporal split across Kenya's agro-ecological zones
# KENYA_COUNTY_SPLIT: Dict[str, List[str]] = {
#     "train": [
#         # Arid (5 of 8 — covers #1, #4, #5, #7, and #8 lowest mean NDVI counties)
#         "Marsabit", "Wajir", "Mandera", "Garissa", "Samburu",
#         # Semi-Arid (9 of 15)
#         "Kajiado", "Taita Taveta", "Makueni", "West Pokot", "Meru",
#         "Tharaka Nithi", "Embu", "Narok", "Nyeri",
#         # Non-ASAL / Sub-Humid & Humid (15 of 24)
#         "Bomet", "Bungoma", "Busia", "Elgeyo Marakwet", "Homa Bay",
#         "Kericho", "Kiambu", "Kirinyaga", "Kisii", "Migori",
#         "Mombasa", "Nairobi", "Nandi", "Nyandarua", "Siaya",
#     ],
#     "val": [
#         # Arid (1 of 8 — #3 lowest mean NDVI county)
#         "Isiolo",
#         # Semi-Arid (3 of 15)
#         "Laikipia", "Baringo", "Kilifi",
#         # Non-ASAL / Sub-Humid & Humid (4 of 24)
#         "Machakos", "Nakuru", "Kakamega", "Nyamira",
#     ],
#     "test": [
#         # Arid (2 of 8 — #2 and #6 lowest mean NDVI counties)
#         "Turkana", "Tana River",
#         # Semi-Arid (3 of 15)
#         "Kitui", "Kwale", "Lamu",
#         # Non-ASAL / Sub-Humid & Humid (5 of 24)
#         "Trans Nzoia", "Uasin Gishu", "Kisumu", "Vihiga", "Murang'a",
#     ],
# }

KENYA_COUNTY_SPLIT: Dict[str, List[str]] = {
    "train": [
        # Arid (3 of 9)
        "Tana River", "Garissa", "Samburu",
        # Semi-Arid (7 of 14)
        "Kajiado", "Taita Taveta", "Makueni", "West Pokot",
        "Tharaka Nithi", "Narok", "Nyeri",
        # Non-ASAL / Sub-Humid & Humid (15 of 24)
        "Bomet", "Bungoma", "Busia", "Elgeyo Marakwet", "Homa Bay",
        "Kericho", "Kiambu", "Kirinyaga", "Kisii", "Migori",
        "Mombasa", "Nairobi", "Nandi", "Vihiga", "Siaya",
    ],
    "val": [
        # Arid (2 of 9)
        "Isiolo", "Baringo",
        # Semi-Arid (4 of 14)
        "Laikipia", "Kilifi", "Machakos", "Meru",
        # Non-ASAL / Sub-Humid & Humid (3 of 23)
        "Nakuru", "Kakamega", "Nyamira",
    ],
    "test": [
        # Arid (4 of 9)
        "Turkana", "Marsabit", "Wajir", "Mandera",
        # Semi-Arid (4 of 14)
        "Kitui", "Kwale", "Lamu", "Embu",
        # Non-ASAL / Sub-Humid & Humid (5 of 24)
        "Trans Nzoia", "Uasin Gishu", "Kisumu", "Nyandarua", "Murang'a",
    ],
}

ALLOWED_TARGETS = ("modis_VCI3M", "modis_VCI")

DYNAMIC_VAR_ALIASES: Dict[str, List[str]] = {
    "vci3m": ["modis_VCI3M"],
    "vci1m": ["modis_VCI"],
    "vci": ["modis_VCI"],
    "ndvi": ["ndvi"],
    "precip": ["chirps"],
    "precipitation": ["chirps"],
    "lst": ["lst_day"],
}

STATIC_VAR_ALIASES: Dict[str, List[str]] = {
    "srtm": ["elevation", "slope", "aspect", "curvature", "*srtm*", "*dem*"],
    "pixel_means": ["*_pixel_mean"],
}


def _validate_target(target_variable: str) -> str:
    if target_variable not in ALLOWED_TARGETS:
        raise ValueError(
            f"Unsupported target_variable '{target_variable}'. "
            f"Choose from {list(ALLOWED_TARGETS)}."
        )
    return target_variable


def _as_int_list(years: Optional[Union[int, Sequence[int]]]) -> List[int]:
    if years is None:
        return []
    return [int(years)] if isinstance(years, int) else [int(y) for y in years]


def _slug_token(token: str) -> str:
    s = str(token).strip().lower()
    alias = {
        "potential_evaporation": "pet",
        "modis_vci3m": "vci3m",
        "modis_vci": "vci1m",
        "lst_day": "lst",
        "chirps": "precip",
        "precipitation": "precip",
    }
    return alias.get(s, re.sub(r"[^a-z0-9]+", "_", s).strip("_"))


def build_experiment_name(
    base_name: Optional[str] = None,
    model_type: str = "bilstm",
    target_variable: str = "modis_VCI3M",
    pred_months: int = 3,
    forecast_horizon: int = 1,
    include_dynamic_vars: Optional[Sequence[str]] = None,
    exclude_dynamic_vars: Optional[Sequence[str]] = None,
    monthly_aggs: bool = True,
    use_static: bool = True,
    include_static_vars: Optional[Sequence[str]] = None,
    exclude_static_vars: Optional[Sequence[str]] = None,
    teleconnection_vars: Optional[Sequence[str]] = None,
    use_class_weights: bool = False,
    drought_class_weights: Optional[Sequence[float]] = None,
) -> str:
    """Build a self-describing experiment folder name for VCI/VCI3M runs."""
    _validate_target(target_variable)
    target_suffix = "VCI3M" if target_variable == "modis_VCI3M" else "VCI"

    if base_name is None:
        parts = ["spatiotemporal", model_type.lower().strip()]
        if pred_months != 3:
            parts.append(f"lb{pred_months}")
        if forecast_horizon != 1:
            parts.append(f"h{forecast_horizon}")
    else:
        parts = [base_name]
        if forecast_horizon != 1 and f"_h{forecast_horizon}" not in base_name.lower():
            parts.append(f"h{forecast_horizon}")

    if include_dynamic_vars:
        parts.append("inc_" + "_".join(_slug_token(v) for v in include_dynamic_vars))
    elif exclude_dynamic_vars:
        parts.append("exc_" + "_".join(_slug_token(v) for v in exclude_dynamic_vars))

    if not monthly_aggs:
        parts.append("nospmean")

    if not use_static:
        parts.append("nostat")
    elif include_static_vars:
        parts.append("inc_" + "_".join(_slug_token(v) for v in include_static_vars))
    elif exclude_static_vars:
        parts.append("exc_" + "_".join(_slug_token(v) for v in exclude_static_vars))

    if teleconnection_vars:
        parts.append("_".join(_slug_token(t) for t in teleconnection_vars))

    if use_class_weights and drought_class_weights:
        w_str = "_".join(f"{float(w):g}" for w in drought_class_weights)
        parts.append(f"w_{w_str}")

    if base_name is None:
        parts.append(target_suffix)

    return "_".join(parts)


def _normalize_county_name(name: str) -> str:
    s = str(name).upper().strip().replace("'", "").replace("\u2019", "")
    return re.sub(r"\s+", " ", re.sub(r"[-_/]+", " ", s))


def _filter_var_list(
    available: List[str],
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    protected: Optional[Sequence[str]] = None,
    aliases: Optional[Dict[str, List[str]]] = None,
    source_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Filter variable names by exact match, source dataset key, alias, or wildcard."""
    aliases = aliases or {}
    source_map = source_map or {}
    protected_set = set(protected or [])
    avail_lower = {v.lower(): v for v in available}

    def _match(patterns: Sequence[str]) -> List[str]:
        hits: List[str] = []
        for pat in patterns:
            p = str(pat).strip()
            p_low = p.lower()

            if p in available:
                if p not in hits:
                    hits.append(p)
            elif p_low in avail_lower:
                v = avail_lower[p_low]
                if v not in hits:
                    hits.append(v)
            elif any(source_map.get(v, "").lower() == p_low for v in available):
                for v in available:
                    if source_map.get(v, "").lower() == p_low and v not in hits:
                        hits.append(v)
            elif p_low in aliases:
                for ap in aliases[p_low]:
                    ap_low = ap.lower()
                    for v in available:
                        if (v.lower() == ap_low or fnmatch.fnmatch(v.lower(), ap_low)) and v not in hits:
                            hits.append(v)
            else:
                for v in available:
                    if (fnmatch.fnmatch(v, p) or fnmatch.fnmatch(v.lower(), p_low)) and v not in hits:
                        hits.append(v)
        return hits

    selected = _match(include) if include is not None else list(available)
    if exclude is not None:
        drop_set = set(_match(exclude)) - protected_set
        selected = [v for v in selected if v not in drop_set]
    for p_var in protected_set:
        if p_var in available and p_var not in selected:
            selected.insert(0, p_var)
    return selected


class EALSTMDataEngineer:
    def __init__(
        self,
        data_folder: Union[str, Path] = Path("data"),
        process_static: bool = True,
        use_static: bool = True,
        name: Optional[str] = None,
        model_type: str = "bilstm",
        target_variable: str = "modis_VCI3M",
        pred_months: int = 3,
        forecast_horizon: int = 1,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
    ) -> None:
        self.data_folder = Path(data_folder)
        self.interim_folder = self.data_folder / "interim"
        if not self.interim_folder.exists():
            raise FileNotFoundError(f"{self.interim_folder} does not exist. Run preprocessors first.")

        self.use_static = bool(use_static)
        self.process_static = bool(process_static) and self.use_static
        self._explicit_name = name is not None
        self.forecast_horizon = int(forecast_horizon)
        if self.forecast_horizon < 1:
            raise ValueError(f"forecast_horizon must be >= 1, got {self.forecast_horizon}")

        self.name = name or build_experiment_name(
            model_type=model_type,
            target_variable=target_variable,
            pred_months=pred_months,
            forecast_horizon=self.forecast_horizon,
            include_dynamic_vars=include_dynamic_vars,
            exclude_dynamic_vars=exclude_dynamic_vars,
            use_static=self.use_static,
            include_static_vars=include_static_vars,
            exclude_static_vars=exclude_static_vars,
        )
        self.output_folder = self.data_folder / "features" / self.name
        self.output_folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_county_split_masks(
        ds: xr.Dataset,
        counties_path: Union[str, Path],
        county_split: Dict[str, List[str]],
        county_col: str = "adm1_name",
    ) -> Dict[str, xr.DataArray]:
        """Rasterize disjoint train/val/test county polygons onto the model grid."""
        gdf = gpd.read_file(counties_path)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)

        gdf["_norm_name"] = gdf[county_col].apply(_normalize_county_name)
        available = set(gdf["_norm_name"].unique())

        norm_splits: Dict[str, set] = {}
        for split in ("train", "val", "test"):
            counties = county_split.get(split, [])
            if not counties:
                raise ValueError(f"county_split must define a non-empty '{split}' list.")
            norm_names = {_normalize_county_name(c) for c in counties}
            missing = norm_names - available
            if missing:
                raise ValueError(f"Counties in '{split}' not found: {sorted(missing)}")
            norm_splits[split] = norm_names

        if not (
            norm_splits["train"].isdisjoint(norm_splits["val"])
            and norm_splits["val"].isdisjoint(norm_splits["test"])
            and norm_splits["train"].isdisjoint(norm_splits["test"])
        ):
            raise ValueError("Overlapping counties detected across train/val/test splits.")

        lon_grid, lat_grid = np.meshgrid(ds.lon.values, ds.lat.values)
        masks: Dict[str, xr.DataArray] = {}
        for split, target_counties in norm_splits.items():
            sub_gdf = gdf[gdf["_norm_name"].isin(target_counties)]
            geom = (
                sub_gdf.geometry.union_all()
                if hasattr(sub_gdf.geometry, "union_all")
                else sub_gdf.geometry.unary_union
            )
            if hasattr(shapely, "contains_xy"):
                mask_2d = shapely.contains_xy(geom, lon_grid, lat_grid)
            else:
                pts = gpd.GeoSeries(
                    gpd.points_from_xy(lon_grid.flatten(), lat_grid.flatten()),
                    crs="EPSG:4326",
                )
                mask_2d = pts.within(geom).to_numpy().reshape(lat_grid.shape)

            masks[split] = xr.DataArray(
                mask_2d,
                coords={"lat": ds.lat, "lon": ds.lon},
                dims=("lat", "lon"),
            )
        return masks

    def engineer(
        self,
        test_years: Optional[Union[int, Sequence[int]]] = [2023, 2024, 2025],
        val_years: Union[int, Sequence[int]] = [2020, 2021, 2022],
        target_variable: str = "modis_VCI3M",
        pred_months: int = 3,
        forecast_horizon: Optional[int] = None,
        expected_length: Optional[int] = None,
        model_type: str = "bilstm",
        pixel_means: bool = True,
        counties_path: Optional[Union[str, Path]] = None,
        county_split: Optional[Dict[str, List[str]]] = None,
        county_col: str = "adm1_name",
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        use_static: Optional[bool] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
    ) -> str:
        _validate_target(target_variable)
        test_years_list = _as_int_list(test_years)
        val_years_list = _as_int_list(val_years)
        if not val_years_list:
            raise ValueError("val_years is mandatory and must be non-empty.")

        horizon = int(forecast_horizon) if forecast_horizon is not None else self.forecast_horizon
        if horizon < 1:
            raise ValueError(f"forecast_horizon must be >= 1, got {horizon}")
        self.forecast_horizon = horizon

        seq_len = int(pred_months if expected_length is None else expected_length)
        active_use_static = self.use_static if use_static is None else bool(use_static)
        active_process_static = self.process_static and active_use_static

        if not self._explicit_name:
            self.name = build_experiment_name(
                model_type=model_type,
                target_variable=target_variable,
                pred_months=pred_months,
                forecast_horizon=horizon,
                include_dynamic_vars=include_dynamic_vars,
                exclude_dynamic_vars=exclude_dynamic_vars,
                use_static=active_use_static,
                include_static_vars=include_static_vars,
                exclude_static_vars=exclude_static_vars,
            )
            self.output_folder = self.data_folder / "features" / self.name
            self.output_folder.mkdir(parents=True, exist_ok=True)

        print(
            f"--- Engineering Dynamic Data ({self.name} | Target: {target_variable} | "
            f"Lookback: {pred_months}m | Horizon: {horizon}m | Val: {val_years_list}) ---"
        )
        split_masks = self._process_dynamic(
            test_years=test_years_list,
            val_years=val_years_list,
            target_variable=target_variable,
            pred_months=pred_months,
            forecast_horizon=horizon,
            expected_length=seq_len,
            counties_path=counties_path,
            county_split=county_split,
            county_col=county_col,
            include_dynamic_vars=include_dynamic_vars,
            exclude_dynamic_vars=exclude_dynamic_vars,
        )

        if active_process_static:
            print("--- Engineering Static & Climatology Signatures ---")
            self._process_static(
                test_years=test_years_list,
                val_years=val_years_list,
                target_variable=target_variable,
                pixel_means=pixel_means,
                train_spatial_mask=split_masks["train"] if split_masks is not None else None,
                include_dynamic_vars=include_dynamic_vars,
                exclude_dynamic_vars=exclude_dynamic_vars,
                include_static_vars=include_static_vars,
                exclude_static_vars=exclude_static_vars,
            )

        return self.name

    def _get_preprocessed_files(self, static: bool = False) -> List[Path]:
        root = self.interim_folder / "static" if static else self.interim_folder
        if not root.exists():
            return []
        nc_files: List[Path] = []
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and folder.name.endswith("_preprocessed"):
                nc_files.extend(sorted(folder.glob("*.nc")))
        return nc_files

    @staticmethod
    def _drop_competing_vegetation_indices(
        ds: xr.Dataset, target_variable: str
    ) -> xr.Dataset:
        """Keep only the target VCI variable and drop competing vegetation indices."""
        if target_variable == "modis_VCI3M":
            return ds.drop_vars(["modis_VCI", "ndvi"], errors="ignore")
        return ds.drop_vars(["modis_VCI3M", "ndvi"], errors="ignore")

    def _make_dataset(
        self,
        static: bool = False,
        target_variable: Optional[str] = None,
        include_vars: Optional[Sequence[str]] = None,
        exclude_vars: Optional[Sequence[str]] = None,
    ) -> xr.Dataset:
        files = self._get_preprocessed_files(static=static)
        if not files:
            raise FileNotFoundError(f"No NetCDF files found in interim (static={static})")

        datasets = []
        source_map: Dict[str, str] = {}
        for f in files:
            with xr.open_dataset(f) as raw_ds:
                ds = raw_ds.load()

            ds = ds.drop_vars("spatial_ref", errors="ignore")
            if not static and target_variable is not None:
                ds = self._drop_competing_vegetation_indices(ds, target_variable)

            parent_name = f.parent.name
            dataset_key = (
                parent_name[: -len("_preprocessed")]
                if parent_name.endswith("_preprocessed")
                else parent_name
            )
            for v in ds.data_vars:
                source_map[str(v)] = dataset_key
                ds[v].attrs["source_dataset"] = dataset_key
            datasets.append(ds)

        base_ds = datasets[0]
        for ds in datasets[1:]:
            base_ds = base_ds.merge(ds, join="inner")

        avail = list(base_ds.data_vars)
        protected = [target_variable] if (not static and target_variable) else None
        aliases = STATIC_VAR_ALIASES if static else DYNAMIC_VAR_ALIASES
        keep = _filter_var_list(
            avail,
            include=include_vars,
            exclude=exclude_vars,
            protected=protected,
            aliases=aliases,
            source_map=source_map,
        )
        drop_list = [v for v in avail if v not in keep]
        return base_ds.drop_vars(drop_list, errors="ignore") if drop_list else base_ds

    def calculate_static_means_ds(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: str,
        pixel_means_bool: bool = True,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
    ) -> xr.Dataset:
        if not pixel_means_bool:
            return xr.Dataset()

        dynamic_ds = self._make_dataset(
            static=False,
            target_variable=target_variable,
            include_vars=include_dynamic_vars,
            exclude_vars=exclude_dynamic_vars,
        )
        min_year = int(dynamic_ds["time.year"].min())
        max_train_year = min(test_years + val_years) - 1
        train_slice = dynamic_ds.sel(time=slice(f"{min_year}-01-01", f"{max_train_year}-12-31"))

        pixel_means = train_slice.mean(dim="time", skipna=True)
        static_mean_vars = {}
        for var in pixel_means.data_vars:
            da_pm = pixel_means[var]
            da_pm.attrs["source_dataset"] = "pixel_means"
            static_mean_vars[f"{var}_pixel_mean"] = da_pm
        return xr.Dataset(static_mean_vars)

    def _process_static(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: str,
        pixel_means: bool = True,
        train_spatial_mask: Optional[xr.DataArray] = None,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
    ) -> None:
        static_out_dir = self.data_folder / "features" / "static"
        static_out_dir.mkdir(parents=True, exist_ok=True)
        output_file = static_out_dir / "data.nc"

        try:
            static_ds = self._make_dataset(static=True)
        except FileNotFoundError:
            static_ds = xr.Dataset()

        static_means = self.calculate_static_means_ds(
            test_years=test_years,
            val_years=val_years,
            target_variable=target_variable,
            pixel_means_bool=pixel_means,
            include_dynamic_vars=include_dynamic_vars,
            exclude_dynamic_vars=exclude_dynamic_vars,
        )

        if static_ds.data_vars and static_means.data_vars:
            static_ds = xr.merge([static_ds, static_means], join="exact")
        elif static_means.data_vars:
            static_ds = static_means

        if static_ds.data_vars:
            avail_static = list(static_ds.data_vars)
            source_map = {
                str(v): str(static_ds[v].attrs.get("source_dataset", ""))
                for v in avail_static
            }
            keep_static = _filter_var_list(
                avail_static,
                include=include_static_vars,
                exclude=exclude_static_vars,
                aliases=STATIC_VAR_ALIASES,
                source_map=source_map,
            )
            drop_static = [v for v in avail_static if v not in keep_static]
            if drop_static:
                static_ds = static_ds.drop_vars(drop_static, errors="ignore")

        if not static_ds.data_vars:
            print("[Info] No static variables selected; skipping static/data.nc.")
            return

        norm_source = static_ds.where(train_spatial_mask) if train_spatial_mask is not None else static_ds
        normalization_dict: DefaultDict[str, Dict[str, float]] = defaultdict(dict)
        for var in static_ds.data_vars:
            mean_val = float(norm_source[var].mean(skipna=True).values)
            std_val = float(norm_source[var].std(skipna=True).values)
            normalization_dict[var]["mean"] = mean_val
            normalization_dict[var]["std"] = 1.0 if (std_val == 0.0 or np.isnan(std_val)) else std_val

        print(f"Saved static features ({list(static_ds.data_vars)}) -> {output_file}")
        static_ds.to_netcdf(output_file)
        with (static_out_dir / "normalizing_dict.pkl").open("wb") as f:
            pickle.dump(normalization_dict, f)

    def _process_dynamic(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: str,
        pred_months: int,
        forecast_horizon: int,
        expected_length: int,
        counties_path: Optional[Union[str, Path]] = None,
        county_split: Optional[Dict[str, List[str]]] = None,
        county_col: str = "adm1_name",
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
    ) -> Optional[Dict[str, xr.DataArray]]:
        data = self._make_dataset(
            static=False,
            target_variable=target_variable,
            include_vars=include_dynamic_vars,
            exclude_vars=exclude_dynamic_vars,
        )
        if target_variable not in data.data_vars:
            raise KeyError(
                f"Target variable '{target_variable}' not found. Available: {list(data.data_vars)}"
            )
        print(f"Engineered dynamic variables: {list(data.data_vars)}")

        split_masks: Optional[Dict[str, xr.DataArray]] = None
        if county_split is not None:
            counties_file = counties_path or (self.data_folder / "boundaries/kenya_counties.gpkg")
            split_masks = self.build_county_split_masks(
                ds=data,
                counties_path=counties_file,
                county_split=county_split,
                county_col=county_col,
            )
            print(
                "Spatial county split active -> "
                f"Train pixels: {int(split_masks['train'].sum())}, "
                f"Val pixels: {int(split_masks['val'].sum())}, "
                f"Test pixels: {int(split_masks['test'].sum())}"
            )

        train_ds = self._train_test_split(
            ds=data,
            test_years=test_years,
            val_years=val_years,
            target_variable=target_variable,
            pred_months=pred_months,
            forecast_horizon=forecast_horizon,
            expected_length=expected_length,
            split_masks=split_masks,
        )

        norm_train_ds = train_ds.where(split_masks["train"]) if split_masks is not None else train_ds
        normalization_dict: DefaultDict[str, Dict[str, float]] = defaultdict(dict)
        for var in train_ds.data_vars:
            mean_val = float(norm_train_ds[var].mean(dim=["lat", "lon", "time"], skipna=True).values)
            std_val = float(norm_train_ds[var].std(dim=["lat", "lon", "time"], skipna=True).values)
            normalization_dict[var]["mean"] = mean_val
            normalization_dict[var]["std"] = 1.0 if (std_val == 0.0 or np.isnan(std_val)) else std_val

        with (self.output_folder / "normalizing_dict.pkl").open("wb") as f:
            pickle.dump(normalization_dict, f)

        self._stratify_training_data(
            train_ds=train_ds,
            target_variable=target_variable,
            pred_months=pred_months,
            forecast_horizon=forecast_horizon,
            expected_length=expected_length,
            train_spatial_mask=split_masks["train"] if split_masks is not None else None,
        )
        return split_masks

    def _train_test_split(
        self,
        ds: xr.Dataset,
        test_years: List[int],
        val_years: List[int],
        target_variable: str,
        pred_months: int,
        forecast_horizon: int,
        expected_length: int,
        split_masks: Optional[Dict[str, xr.DataArray]] = None,
    ) -> xr.Dataset:
        earliest_holdout = min(test_years + val_years)
        train_ds = ds.isel(time=ds.time.values < np.datetime64(f"{earliest_holdout}-01-01"))

        split_plan: List[Tuple[str, List[int]]] = [("val", sorted(val_years))]
        if test_years:
            split_plan.append(("test", sorted(test_years)))

        for split_name, years in split_plan:
            spatial_mask = split_masks.get(split_name) if split_masks is not None else None
            for yr in years:
                for mo in range(1, 13):
                    xy, _ = self._stratify_xy(
                        ds=ds,
                        year=yr,
                        target_month=mo,
                        target_variable=target_variable,
                        pred_months=pred_months,
                        forecast_horizon=forecast_horizon,
                        expected_length=expected_length,
                        spatial_mask=spatial_mask,
                    )
                    if xy is not None:
                        self._save(xy, year=yr, month=mo, dataset_type=split_name)

        return train_ds

    def _stratify_training_data(
        self,
        train_ds: xr.Dataset,
        target_variable: str,
        pred_months: int,
        forecast_horizon: int,
        expected_length: int,
        train_spatial_mask: Optional[xr.DataArray] = None,
    ) -> None:
        min_date = datetime.strptime(str(train_ds.time.values.min())[:10], "%Y-%m-%d").date()
        max_date = datetime.strptime(str(train_ds.time.values.max())[:10], "%Y-%m-%d").date()

        cur_year, cur_month = max_date.year, max_date.month
        cur_min_date = max_date

        while cur_min_date >= min_date:
            arrays, cur_min_date = self._stratify_xy(
                ds=train_ds,
                year=cur_year,
                target_month=cur_month,
                target_variable=target_variable,
                pred_months=pred_months,
                forecast_horizon=forecast_horizon,
                expected_length=expected_length,
                spatial_mask=train_spatial_mask,
            )
            if arrays is not None:
                self._save(arrays, year=cur_year, month=cur_month, dataset_type="train")
            cur_year, cur_month = cur_min_date.year, cur_min_date.month

    @staticmethod
    def _stratify_xy(
        ds: xr.Dataset,
        year: int,
        target_month: int,
        target_variable: str,
        pred_months: int = 3,
        forecast_horizon: int = 1,
        expected_length: int = 3,
        spatial_mask: Optional[xr.DataArray] = None,
    ) -> Tuple[Optional[Dict[str, xr.Dataset]], date]:
        """Extract antecedent sequence `[t - h - pred_months + 1, t - h]` for target month `t`."""
        max_target_date = date(year, target_month, calendar.monthrange(year, target_month)[1])
        _, _, min_target_date = minus_months(year, target_month, diff_months=1)
        _, _, max_train_date = minus_months(year, target_month, diff_months=forecast_horizon)
        _, _, min_train_date = minus_months(
            year, target_month, diff_months=forecast_horizon + pred_months
        )

        x_cond = (ds.time.values > np.datetime64(str(min_train_date))) & (
            ds.time.values <= np.datetime64(str(max_train_date))
        )
        y_cond = (ds.time.values > np.datetime64(str(min_target_date))) & (
            ds.time.values <= np.datetime64(str(max_target_date))
        )

        if np.sum(y_cond) != 1 or np.sum(x_cond) != expected_length:
            return None, min_target_date

        x_ds = ds.isel(time=x_cond)
        y_ds = ds.isel(time=y_cond)[[target_variable]]
        x_ds.attrs["forecast_horizon"] = int(forecast_horizon)
        y_ds.attrs["forecast_horizon"] = int(forecast_horizon)

        if spatial_mask is not None:
            y_ds = y_ds.where(spatial_mask)

        return {"x": x_ds, "y": y_ds}, min_target_date

    def _save(
        self,
        ds_dict: Dict[str, xr.Dataset],
        year: int,
        month: int,
        dataset_type: str,
    ) -> None:
        save_folder = self.output_folder / dataset_type / f"{year}_{month}"
        save_folder.mkdir(parents=True, exist_ok=True)
        for name, ds in ds_dict.items():
            ds.to_netcdf(save_folder / f"{name}.nc")