"""
src/engineer/engineer.py

Data engineering module updated for GEE preprocessed data, Lees et al. (2022),
configurable forecast lead-time horizons (1, 3, 6+ months), optional validation
split omission (`val_years=None` or `[]`) for extended train/test periods,
leakage-free spatiotemporal county splitting, strict mutual exclusion of competing
vegetation and precipitation indices (VCI/VCI3M/NDVI and SPI/SPI3M),
dataset/alias-aware variable filtering, and dynamic experiment naming.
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
# (8 Arid + 15 Semi-Arid = 23 NDMA ASAL counties + 24 Sub-Humid/Humid counties).
# Rebalanced using 2002-2025 county mean NDVI so `train` covers 58.9% of pixels
# and 5 of 8 Arid counties (including #1 Marsabit, #4 Wajir, and #5 Mandera),
# while `val` (#3 Isiolo) and `test` (#2 Turkana, #6 Tana River, #11 Kitui)
# continue to evaluate extreme drought regimes.
KENYA_COUNTY_SPLIT: Dict[str, List[str]] = {
    "train": [
        # Arid (5 of 8 — covers #1, #4, #5, #7, and #8 lowest mean NDVI counties)
        "Marsabit", "Wajir", "Mandera", "Garissa", "Samburu",
        # Semi-Arid (9 of 15)
        "Kajiado", "Taita Taveta", "Makueni", "West Pokot", "Meru",
        "Tharaka Nithi", "Embu", "Narok", "Nyeri",
        # Non-ASAL / Sub-Humid & Humid (15 of 24)
        "Bomet", "Bungoma", "Busia", "Elgeyo Marakwet", "Homa Bay",
        "Kericho", "Kiambu", "Kirinyaga", "Kisii", "Migori",
        "Mombasa", "Nairobi", "Nandi", "Nyandarua", "Siaya",
    ],
    "val": [
        # Arid (1 of 8 — #3 lowest mean NDVI county)
        "Isiolo",
        # Semi-Arid (3 of 15)
        "Laikipia", "Baringo", "Kilifi",
        # Non-ASAL / Sub-Humid & Humid (4 of 24)
        "Machakos", "Nakuru", "Kakamega", "Nyamira",
    ],
    "test": [
        # Arid (2 of 8 — #2 and #6 lowest mean NDVI counties)
        "Turkana", "Tana River",
        # Semi-Arid (3 of 15)
        "Kitui", "Kwale", "Lamu",
        # Non-ASAL / Sub-Humid & Humid (5 of 24)
        "Trans Nzoia", "Uasin Gishu", "Kisumu", "Vihiga", "Murang'a",
    ],
}


def merge_val_counties_into_train(
    county_split: Dict[str, List[str]] = KENYA_COUNTY_SPLIT,
) -> Dict[str, List[str]]:
    """
    Return a 2-way (train / test) county split by folding the validation counties
    into `train` while keeping the exact same `test` holdout counties intact.
    Useful when omitting the validation set (`val_years=None` or `[]`).
    """
    return {
        "train": list(county_split.get("train", [])) + list(county_split.get("val", [])),
        "val": [],
        "test": list(county_split.get("test", [])),
    }


VEGETATION_INDEX_VARS = ("modis_VCI3M", "modis_VCI", "ndvi")
PRECIPITATION_INDEX_VARS = ("chirps_SPI3M", "chirps_SPI")

DYNAMIC_VAR_ALIASES: Dict[str, List[str]] = {
    "vci3m": ["modis_VCI3M"],
    "modis_vci3m": ["modis_VCI3M"],
    "vci1m": ["modis_VCI"],
    "vci": ["modis_VCI"],
    "modis_vci": ["modis_VCI"],
    "ndvi": ["ndvi"],
    "spi3m": ["chirps_SPI3M"],
    "spi_3m": ["chirps_SPI3M"],
    "chirps_spi3m": ["chirps_SPI3M"],
    "spi": ["chirps_SPI"],
    "spi1m": ["chirps_SPI"],
    "chirps_spi": ["chirps_SPI"],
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


def _slug_token(token: str) -> str:
    """Convert variable/dataset identifiers into clean, filesystem-safe experiment tags."""
    s = str(token).strip().lower()
    alias = {
        "potential_evaporation": "pet",
        "pev": "pet",
        "modis_vci3m": "vci3m",
        "modis_vci": "vci1m",
        "chirps_spi3m": "spi3m",
        "spi_3m": "spi3m",
        "chirps_spi": "spi",
        "lst_day": "lst",
        "chirps": "precip",
        "precipitation": "precip",
    }
    if s in alias:
        return alias[s]
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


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
    use_validation: bool = True,
) -> str:
    """
    Dynamically construct a self-describing, collision-free experiment directory name
    encoding model architecture, look-back window (`lb{N}`), forecast lead-time
    horizon (`h{H}` when H != 1), included/excluded dynamic and static predictors,
    teleconnection indices, drought class weights, validation flag (`noval`), and
    target variable suffix (`VCI3M`, `VCI`, `NDVI`, `SPI3M`, `SPI`).
    """
    t_up = target_variable.upper().strip()
    if t_up.endswith("VCI3M"):
        target_suffix = "VCI3M"
    elif t_up.endswith("VCI"):
        target_suffix = "VCI"
    elif t_up.endswith("NDVI"):
        target_suffix = "NDVI"
    elif t_up.endswith("SPI3M") or t_up.endswith("SPI_3M"):
        target_suffix = "SPI3M"
    elif t_up.endswith("SPI"):
        target_suffix = "SPI"
    else:
        target_suffix = re.sub(r"[^A-Za-z0-9]+", "", target_variable)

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
    else:
        if include_static_vars:
            parts.append("inc_" + "_".join(_slug_token(v) for v in include_static_vars))
        elif exclude_static_vars:
            parts.append("exc_" + "_".join(_slug_token(v) for v in exclude_static_vars))

    if teleconnection_vars:
        parts.append("_".join(_slug_token(t) for t in teleconnection_vars))

    if use_class_weights and drought_class_weights:
        w_str = "_".join(f"{float(w):g}" for w in drought_class_weights)
        parts.append(f"w_{w_str}")

    if not use_validation:
        parts.append("noval")

    if base_name is None:
        parts.append(target_suffix)

    return "_".join(parts)


def _normalize_county_name(name: str) -> str:
    """Normalize county names across GPKG spelling/punctuation variants."""
    s = str(name).upper().strip()
    s = s.replace("'", "").replace("\u2019", "")
    s = re.sub(r"[-_/]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _filter_var_list(
    available: List[str],
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
    protected: Optional[Sequence[str]] = None,
    aliases: Optional[Dict[str, List[str]]] = None,
    source_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    """
    Filter variable names supporting:
      1. Exact or case-insensitive variable names
      2. Source dataset folder keys (e.g., 'srtm' -> variables from `srtm_preprocessed`)
      3. Semantic aliases (e.g., 'srtm' -> elevation/slope/aspect, 'pixel_means' -> *_pixel_mean)
      4. Wildcard patterns (`fnmatch`)
    """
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
                continue
            if p_low in avail_lower:
                v = avail_lower[p_low]
                if v not in hits:
                    hits.append(v)
                continue

            src_hits = [v for v in available if source_map.get(v, "").lower() == p_low]
            if src_hits:
                for v in src_hits:
                    if v not in hits:
                        hits.append(v)
                continue

            if p_low in aliases:
                for ap in aliases[p_low]:
                    ap_low = ap.lower()
                    for v in available:
                        if (
                            v == ap
                            or v.lower() == ap_low
                            or fnmatch.fnmatch(v.lower(), ap_low)
                        ):
                            if v not in hits:
                                hits.append(v)
                continue

            for v in available:
                if fnmatch.fnmatch(v, p) or fnmatch.fnmatch(v.lower(), p_low):
                    if v not in hits:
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
    name = "one_month_forecast_VCI3M"

    def __init__(
        self,
        data_folder: Union[str, Path] = Path("data"),
        process_static: bool = True,
        name: Optional[str] = None,
        model_type: str = "bilstm",
        target_variable: str = "modis_VCI3M",
        pred_months: int = 3,
        forecast_horizon: int = 1,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
        use_validation: bool = True,
    ) -> None:
        self.data_folder = Path(data_folder)
        self.process_static = process_static
        self._explicit_name = name is not None
        self.forecast_horizon = int(forecast_horizon)
        if self.forecast_horizon < 1:
            raise ValueError(f"forecast_horizon must be >= 1, got {self.forecast_horizon}")

        self.name = (
            name
            if name is not None
            else build_experiment_name(
                base_name=None,
                model_type=model_type,
                target_variable=target_variable,
                pred_months=pred_months,
                forecast_horizon=self.forecast_horizon,
                include_dynamic_vars=include_dynamic_vars,
                exclude_dynamic_vars=exclude_dynamic_vars,
                include_static_vars=include_static_vars,
                exclude_static_vars=exclude_static_vars,
                use_validation=use_validation,
            )
        )

        self.interim_folder = self.data_folder / "interim"
        assert self.interim_folder.exists(), (
            f"{self.interim_folder} does not exist. Run preprocessors first."
        )

        self.output_folder = self.data_folder / "features" / self.name
        self.output_folder.mkdir(parents=True, exist_ok=True)

        if self.process_static:
            self.static_output_folder = self.data_folder / "features" / "static"
            self.static_output_folder.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_county_split_masks(
        ds: xr.Dataset,
        counties_path: Union[str, Path],
        county_split: Dict[str, List[str]],
        county_col: str = "adm1_name",
        require_val: bool = True,
    ) -> Dict[str, xr.DataArray]:
        """
        Rasterize county polygons onto the model (lat, lon) grid and return
        mutually exclusive 2D boolean DataArray masks for 'train', 'test', and
        (when non-empty / required) 'val'.
        """
        gdf = gpd.read_file(counties_path)
        if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
            gdf = gdf.to_crs(epsg=4326)

        if county_col not in gdf.columns:
            raise ValueError(
                f"Column '{county_col}' not found in {counties_path}. "
                f"Available columns: {list(gdf.columns)}"
            )

        gdf["_norm_name"] = gdf[county_col].apply(_normalize_county_name)
        available_names = set(gdf["_norm_name"].unique())

        active_splits = ["train", "test"]
        if require_val or bool(county_split.get("val")):
            active_splits.insert(1, "val")

        norm_splits: Dict[str, set] = {}
        for split_name in active_splits:
            if split_name not in county_split or not county_split[split_name]:
                raise ValueError(
                    f"county_split must define a non-empty '{split_name}' list."
                )
            norm_names = {_normalize_county_name(c) for c in county_split[split_name]}
            missing = norm_names - available_names
            if missing:
                raise ValueError(
                    f"Counties in '{split_name}' not found in {counties_path}: {sorted(missing)}"
                )
            norm_splits[split_name] = norm_names

        if "val" in norm_splits:
            assert norm_splits["train"].isdisjoint(norm_splits["val"]), (
                "County overlap between 'train' and 'val'!"
            )
            assert norm_splits["val"].isdisjoint(norm_splits["test"]), (
                "County overlap between 'val' and 'test'!"
            )
        assert norm_splits["train"].isdisjoint(norm_splits["test"]), (
            "County overlap between 'train' and 'test'!"
        )

        lon_grid, lat_grid = np.meshgrid(ds.lon.values, ds.lat.values)
        masks: Dict[str, xr.DataArray] = {}

        for split_name, target_counties in norm_splits.items():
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

            masks[split_name] = xr.DataArray(
                mask_2d,
                coords={"lat": ds.lat, "lon": ds.lon},
                dims=("lat", "lon"),
            )

        if "val" in masks:
            assert not bool((masks["train"] & masks["val"]).any()), "Pixel overlap: train & val!"
            assert not bool((masks["val"] & masks["test"]).any()), "Pixel overlap: val & test!"
        assert not bool((masks["train"] & masks["test"]).any()), "Pixel overlap: train & test!"

        return masks

    def engineer(
        self,
        test_years: Optional[Union[int, Sequence[int]]] = [2023, 2024, 2025],
        val_years: Optional[Union[int, Sequence[int]]] = [2020, 2021, 2022],
        target_variable: str = "modis_VCI3M",
        pred_months: int = 3,
        forecast_horizon: Optional[int] = None,
        expected_length: Optional[int] = 3,
        model_type: str = "bilstm",
        global_means: bool = False,
        pixel_means: bool = True,
        counties_path: Optional[Union[str, Path]] = None,
        county_split: Optional[Dict[str, List[str]]] = None,
        county_col: str = "adm1_name",
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
    ) -> str:
        if test_years is None:
            test_years_list: List[int] = []
        elif isinstance(test_years, int):
            test_years_list = [test_years]
        else:
            test_years_list = [int(y) for y in test_years]

        if val_years is None:
            val_years_list: List[int] = []
        elif isinstance(val_years, int):
            val_years_list = [val_years]
        else:
            val_years_list = [int(y) for y in val_years]

        has_val = len(val_years_list) > 0
        horizon = int(forecast_horizon) if forecast_horizon is not None else self.forecast_horizon
        if horizon < 1:
            raise ValueError(f"forecast_horizon must be >= 1, got {horizon}")
        self.forecast_horizon = horizon

        if not self._explicit_name:
            self.name = build_experiment_name(
                base_name=None,
                model_type=model_type,
                target_variable=target_variable,
                pred_months=pred_months,
                forecast_horizon=horizon,
                include_dynamic_vars=include_dynamic_vars,
                exclude_dynamic_vars=exclude_dynamic_vars,
                include_static_vars=include_static_vars,
                exclude_static_vars=exclude_static_vars,
                use_validation=has_val,
            )
            self.output_folder = self.data_folder / "features" / self.name
            self.output_folder.mkdir(parents=True, exist_ok=True)

        val_desc = str(val_years_list) if has_val else "None (omitted)"
        print(
            f"--- Engineering Dynamic Data ({self.name} | Target: {target_variable} | "
            f"Lookback: {pred_months}m | Lead Horizon: {horizon}m | Val Years: {val_desc}) ---"
        )
        split_masks = self._process_dynamic(
            test_years=test_years_list,
            val_years=val_years_list,
            target_variable=target_variable,
            pred_months=pred_months,
            forecast_horizon=horizon,
            expected_length=expected_length,
            counties_path=counties_path,
            county_split=county_split,
            county_col=county_col,
            include_dynamic_vars=include_dynamic_vars,
            exclude_dynamic_vars=exclude_dynamic_vars,
        )

        if self.process_static:
            print("--- Engineering Static & Climatology Signatures ---")
            self._process_static(
                test_years=test_years_list,
                val_years=val_years_list,
                target_variable=target_variable,
                global_means=global_means,
                pixel_means=pixel_means,
                train_spatial_mask=(
                    split_masks["train"] if split_masks is not None else None
                ),
                include_dynamic_vars=include_dynamic_vars,
                exclude_dynamic_vars=exclude_dynamic_vars,
                include_static_vars=include_static_vars,
                exclude_static_vars=exclude_static_vars,
            )

        return self.name

    def _get_preprocessed_files(self, static: bool = False) -> List[Path]:
        interim = self.interim_folder / "static" if static else self.interim_folder
        if not interim.exists():
            return []
        nc_files: List[Path] = []
        for folder in sorted(interim.iterdir()):
            if folder.is_dir() and folder.name.endswith("_preprocessed"):
                nc_files.extend(sorted(list(folder.glob("*.nc"))))
        return nc_files

    def _drop_competing_indices(
        self, ds: xr.Dataset, target_variable: Optional[str] = None
    ) -> xr.Dataset:
        """
        Enforce strict mutual exclusion among vegetation indices (`modis_VCI3M`,
        `modis_VCI`, `ndvi`) and among precipitation indices (`chirps_SPI3M`,
        `chirps_SPI`) based on `target_variable` or experiment name suffix:
          - Predicting `modis_VCI3M`  -> drops `modis_VCI`, `ndvi`, and `chirps_SPI`.
          - Predicting `modis_VCI`    -> drops `modis_VCI3M`, `ndvi`, and `chirps_SPI`.
          - Predicting `ndvi`         -> drops `modis_VCI3M`, `modis_VCI`, and `chirps_SPI`.
          - Predicting `chirps_SPI3M` -> drops `chirps_SPI` (and `modis_VCI`, `ndvi`).
          - Predicting `chirps_SPI`   -> drops `chirps_SPI3M` (and `modis_VCI`, `ndvi`).
        """
        t_low = (target_variable or "").lower().strip()
        n_low = self.name.lower().strip()

        if t_low == "modis_vci3m" or (not t_low and n_low.endswith("vci3m")):
            ds = ds.drop_vars(["modis_VCI", "ndvi", "chirps_SPI", "SPI"], errors="ignore")
        elif t_low == "modis_vci" or (not t_low and n_low.endswith("vci")):
            ds = ds.drop_vars(["modis_VCI3M", "ndvi", "chirps_SPI", "SPI"], errors="ignore")
        elif t_low == "ndvi" or (not t_low and n_low.endswith("ndvi")):
            ds = ds.drop_vars(["modis_VCI3M", "modis_VCI", "chirps_SPI", "SPI"], errors="ignore")
        elif t_low in ("chirps_spi3m", "spi3m", "spi_3m") or (
            not t_low and n_low.endswith("spi3m")
        ):
            ds = ds.drop_vars(["chirps_SPI", "SPI", "modis_VCI", "ndvi"], errors="ignore")
        elif t_low in ("chirps_spi", "spi", "spi1m") or (
            not t_low and n_low.endswith("spi")
        ):
            ds = ds.drop_vars(
                ["chirps_SPI3M", "SPI_3M", "SPI3M", "modis_VCI", "ndvi"],
                errors="ignore",
            )
        return ds

    def _drop_competing_vegetation_indices(
        self, ds: xr.Dataset, target_variable: Optional[str] = None
    ) -> xr.Dataset:
        """Backward-compatible wrapper around `_drop_competing_indices`."""
        return self._drop_competing_indices(ds, target_variable=target_variable)

    def _make_dataset(
        self,
        static: bool = False,
        target_variable: Optional[str] = None,
        include_vars: Optional[Sequence[str]] = None,
        exclude_vars: Optional[Sequence[str]] = None,
    ) -> xr.Dataset:
        files = sorted(self._get_preprocessed_files(static=static))
        if not files:
            raise FileNotFoundError(
                f"No NetCDF files found in interim (static={static})"
            )

        datasets = []
        source_map: Dict[str, str] = {}
        for f in files:
            ds = xr.open_dataset(f)
            if "spatial_ref" in ds.data_vars or "spatial_ref" in ds.coords:
                ds = ds.drop_vars("spatial_ref", errors="ignore")

            if not static:
                if "lst_night" in ds.data_vars or "lst_night" in ds.coords:
                    ds = ds.drop_vars("lst_night", errors="ignore")
                ds = self._drop_competing_indices(
                    ds, target_variable=target_variable
                )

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
        if drop_list:
            base_ds = base_ds.drop_vars(drop_list, errors="ignore")

        return base_ds

    def calculate_static_means_ds(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: Optional[str] = None,
        global_means_bool: bool = False,
        pixel_means_bool: bool = True,
        train_spatial_mask: Optional[xr.DataArray] = None,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
    ) -> xr.Dataset:
        dynamic_ds = self._make_dataset(
            static=False,
            target_variable=target_variable,
            include_vars=include_dynamic_vars,
            exclude_vars=exclude_dynamic_vars,
        )

        holdout_years = test_years + val_years
        min_year = int(dynamic_ds["time.year"].min())
        max_train_year = (
            min(holdout_years) - 1
            if holdout_years
            else int(dynamic_ds["time.year"].max())
        )

        train_slice = dynamic_ds.sel(
            time=slice(f"{min_year}-01-01", f"{max_train_year}-12-31")
        )

        static_mean_vars = {}
        if pixel_means_bool:
            pixel_means = train_slice.mean(dim="time", skipna=True)
            for var in pixel_means.data_vars:
                da_pm = pixel_means[var]
                da_pm.attrs["source_dataset"] = "pixel_means"
                static_mean_vars[f"{var}_pixel_mean"] = da_pm

        if global_means_bool:
            global_src = (
                train_slice.where(train_spatial_mask)
                if train_spatial_mask is not None
                else train_slice
            )
            global_means = global_src.mean(dim=["lat", "lon", "time"], skipna=True)
            for var in global_means.data_vars:
                da_gm = global_means[var]
                da_gm.attrs["source_dataset"] = "global_means"
                static_mean_vars[f"{var}_global_mean"] = da_gm

        return xr.Dataset(static_mean_vars)

    def _process_static(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: Optional[str] = None,
        global_means: bool = False,
        pixel_means: bool = True,
        train_spatial_mask: Optional[xr.DataArray] = None,
        include_dynamic_vars: Optional[Sequence[str]] = None,
        exclude_dynamic_vars: Optional[Sequence[str]] = None,
        include_static_vars: Optional[Sequence[str]] = None,
        exclude_static_vars: Optional[Sequence[str]] = None,
    ) -> None:
        output_file = self.static_output_folder / "data.nc"

        try:
            static_ds = self._make_dataset(static=True)
        except (FileNotFoundError, ValueError):
            static_ds = xr.Dataset()

        static_means = self.calculate_static_means_ds(
            test_years=test_years,
            val_years=val_years,
            target_variable=target_variable,
            global_means_bool=global_means,
            pixel_means_bool=pixel_means,
            train_spatial_mask=train_spatial_mask,
            include_dynamic_vars=include_dynamic_vars,
            exclude_dynamic_vars=exclude_dynamic_vars,
        )

        if len(static_ds.data_vars) > 0 and len(static_means.data_vars) > 0:
            static_ds = xr.merge([static_ds, static_means], join="exact")
        elif len(static_means.data_vars) > 0:
            static_ds = static_means

        if len(static_ds.data_vars) > 0:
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

        if len(static_ds.data_vars) == 0:
            print(
                "[Info] No static variables selected or available; skipping static/data.nc creation."
            )
            return

        norm_source = (
            static_ds.where(train_spatial_mask)
            if train_spatial_mask is not None
            else static_ds
        )

        normalization_dict: DefaultDict[str, Dict[str, float]] = defaultdict(dict)
        for var in static_ds.data_vars:
            if "one_hot" in var or var == "soil_type":
                mean_val, std_val = 0.0, 1.0
            else:
                mean_val = float(norm_source[var].mean(skipna=True).values)
                std_val = float(norm_source[var].std(skipna=True).values)
                if std_val == 0.0 or np.isnan(std_val):
                    std_val = 1.0
            normalization_dict[var]["mean"] = mean_val
            normalization_dict[var]["std"] = std_val

        print(f"Saved static features ({list(static_ds.data_vars)}) -> {output_file}")
        static_ds.to_netcdf(output_file)
        with (self.static_output_folder / "normalizing_dict.pkl").open("wb") as f:
            pickle.dump(normalization_dict, f)

    def _process_dynamic(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: str,
        pred_months: int,
        forecast_horizon: int,
        expected_length: Optional[int],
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
        assert target_variable in data.data_vars, (
            f"Target variable {target_variable} not found. Available: {list(data.data_vars)}"
        )
        print(f"Engineered dynamic variables: {list(data.data_vars)}")

        split_masks: Optional[Dict[str, xr.DataArray]] = None
        if county_split is not None:
            if counties_path is None:
                counties_path = self.data_folder / "boundaries/kenya_counties.gpkg"
            split_masks = self.build_county_split_masks(
                ds=data,
                counties_path=counties_path,
                county_split=county_split,
                county_col=county_col,
                require_val=(len(val_years) > 0),
            )
            val_px = int(split_masks["val"].sum()) if "val" in split_masks else 0
            print(
                "Spatial county split active -> "
                f"Train pixels: {int(split_masks['train'].sum())}, "
                f"Val pixels: {val_px}, "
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

        norm_train_ds = (
            train_ds.where(split_masks["train"])
            if split_masks is not None
            else train_ds
        )

        normalization_dict: DefaultDict[str, Dict[str, float]] = defaultdict(dict)
        for var in train_ds.data_vars:
            mean_val = float(
                norm_train_ds[var].mean(dim=["lat", "lon", "time"], skipna=True).values
            )
            std_val = float(
                norm_train_ds[var].std(dim=["lat", "lon", "time"], skipna=True).values
            )
            if std_val == 0.0 or np.isnan(std_val):
                std_val = 1.0
            normalization_dict[var]["mean"] = mean_val
            normalization_dict[var]["std"] = std_val

        with (self.output_folder / "normalizing_dict.pkl").open("wb") as f:
            pickle.dump(normalization_dict, f)

        self._stratify_training_data(
            train_ds=train_ds,
            target_variable=target_variable,
            pred_months=pred_months,
            forecast_horizon=forecast_horizon,
            expected_length=expected_length,
            train_spatial_mask=(
                split_masks["train"] if split_masks is not None else None
            ),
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
        expected_length: Optional[int],
        split_masks: Optional[Dict[str, xr.DataArray]] = None,
    ) -> xr.Dataset:
        holdout_years = test_years + val_years
        if holdout_years:
            earliest_holdout_year = min(holdout_years)
            train_cutoff = np.datetime64(f"{earliest_holdout_year}-01-01")
            train_mask = ds.time.values < train_cutoff
            train_ds = ds.isel(time=train_mask)
        else:
            train_ds = ds

        split_plan: List[Tuple[str, List[int]]] = []
        if val_years:
            split_plan.append(("val", sorted(val_years)))
        if test_years:
            split_plan.append(("test", sorted(test_years)))

        for split_name, years in split_plan:
            spatial_mask = (
                split_masks.get(split_name) if split_masks is not None else None
            )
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
        expected_length: Optional[int],
        train_spatial_mask: Optional[xr.DataArray] = None,
    ) -> None:
        min_date = datetime.strptime(
            str(train_ds.time.values.min())[:10], "%Y-%m-%d"
        ).date()
        max_date = datetime.strptime(
            str(train_ds.time.values.max())[:10], "%Y-%m-%d"
        ).date()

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
                self._save(
                    arrays,
                    year=cur_year,
                    month=cur_month,
                    dataset_type="train",
                )
            cur_year, cur_month = cur_min_date.year, cur_min_date.month

    @staticmethod
    def _stratify_xy(
        ds: xr.Dataset,
        year: int,
        target_month: int,
        target_variable: str,
        pred_months: int = 3,
        forecast_horizon: int = 1,
        expected_length: Optional[int] = 3,
        spatial_mask: Optional[xr.DataArray] = None,
    ) -> Tuple[Optional[Dict[str, xr.Dataset]], date]:
        """
        Extracts antecedent sequence `[t - forecast_horizon - pred_months + 1, t - forecast_horizon]`
        for target month `t` at lead time `forecast_horizon` (in months).
        Returns `(sample_dict, prev_target_month_end_date)` so sequential stepping
        visits every target month `t` regardless of `forecast_horizon`.
        """
        max_target_date = date(
            year, target_month, calendar.monthrange(year, target_month)[1]
        )
        _, _, min_target_date = minus_months(year, target_month, diff_months=1)
        _, _, max_train_date = minus_months(
            year, target_month, diff_months=forecast_horizon
        )
        _, _, min_train_date = minus_months(
            year, target_month, diff_months=forecast_horizon + pred_months
        )

        min_np = np.datetime64(str(min_train_date))
        max_train_np = np.datetime64(str(max_train_date))
        min_target_np = np.datetime64(str(min_target_date))
        target_np = np.datetime64(str(max_target_date))

        x_cond = (ds.time.values > min_np) & (ds.time.values <= max_train_np)
        y_cond = (ds.time.values > min_target_np) & (ds.time.values <= target_np)

        if np.sum(y_cond) != 1:
            return None, min_target_date

        if expected_length is not None and np.sum(x_cond) != expected_length:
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