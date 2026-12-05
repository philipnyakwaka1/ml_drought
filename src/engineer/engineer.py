"""
src/engineer/engineer.py

Data engineering module updated for GEE preprocessed data, Lees et al. (2022),
and leakage-free spatiotemporal county splitting.
"""

import calendar
import pickle
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import shapely
import xarray as xr

from .utils import minus_months


# Stratified 47-county spatiotemporal split across Kenya's agro-ecological zones
# (8 Arid + 15 Semi-Arid = 23 NDMA ASAL counties + 24 Sub-Humid/Humid counties).
KENYA_COUNTY_SPLIT: Dict[str, List[str]] = {
    "train": [
        # Arid (3 of 8)
        "Garissa", "Samburu", "Tana River",
        # Semi-Arid (9 of 15)
        "Embu", "Lamu", "Makueni", "Meru", "Narok", "Nyeri",
        "Taita Taveta", "Tharaka Nithi", "West Pokot",
        # Non-ASAL / Sub-Humid & Humid (17 of 24)
        "Bomet", "Bungoma", "Busia", "Elgeyo Marakwet", "Homa Bay",
        "Kericho", "Kiambu", "Kirinyaga", "Kisii", "Migori",
        "Mombasa", "Nairobi", "Nandi", "Nyandarua", "Siaya",
        "Trans Nzoia", "Vihiga",
    ],
    "val": [
        # Arid (1 of 8)
        "Isiolo",
        # Semi-Arid (3 of 15)
        "Kajiado", "Laikipia", "Kilifi",
        # Non-ASAL / Sub-Humid & Humid (4 of 24)
        "Nakuru", "Kakamega", "Machakos", "Nyamira",
    ],
    "test": [
        # Arid (4 of 8 — retains your 4 core ASAL test counties)
        "Marsabit", "Mandera", "Turkana", "Wajir",
        # Semi-Arid (3 of 15)
        "Baringo", "Kitui", "Kwale",
        # Non-ASAL / Sub-Humid & Humid (3 of 24)
        "Uasin Gishu", "Kisumu", "Murang'a",
    ],
}


def _normalize_county_name(name: str) -> str:
    """Normalize county names across GPKG spelling/punctuation variants."""
    s = str(name).upper().strip()
    s = s.replace("'", "").replace("\u2019", "")
    s = re.sub(r"[-_/]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


class EALSTMDataEngineer:
    name = "one_month_forecast_VCI3M"

    def __init__(
        self,
        data_folder: Union[str, Path] = Path("data"),
        process_static: bool = True,
        name: Optional[str] = None,
    ) -> None:
        self.data_folder = Path(data_folder)
        self.process_static = process_static
        self.name = name if name is not None else self.name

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
    ) -> Dict[str, xr.DataArray]:
        """
        Rasterize county polygons onto the model (lat, lon) grid and return
        mutually exclusive 2D boolean DataArray masks for 'train', 'val', and 'test'.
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

        norm_splits: Dict[str, set] = {}
        for split_name in ("train", "val", "test"):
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

        # Enforce zero county overlap across train, val, and test
        assert norm_splits["train"].isdisjoint(norm_splits["val"]), (
            "County overlap between 'train' and 'val'!"
        )
        assert norm_splits["train"].isdisjoint(norm_splits["test"]), (
            "County overlap between 'train' and 'test'!"
        )
        assert norm_splits["val"].isdisjoint(norm_splits["test"]), (
            "County overlap between 'val' and 'test'!"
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

        # Guarantee zero pixel overlap across split masks
        assert not bool((masks["train"] & masks["val"]).any()), "Pixel overlap: train & val!"
        assert not bool((masks["train"] & masks["test"]).any()), "Pixel overlap: train & test!"
        assert not bool((masks["val"] & masks["test"]).any()), "Pixel overlap: val & test!"

        return masks

    def engineer(
        self,
        test_years: Union[int, List[int]] = [2023, 2024, 2025],
        val_years: Union[int, List[int]] = [2020, 2021, 2022],
        target_variable: str = "modis_VCI3M",
        pred_months: int = 3,
        expected_length: Optional[int] = 3,
        global_means: bool = False,
        pixel_means: bool = True,
        counties_path: Optional[Union[str, Path]] = None,
        county_split: Optional[Dict[str, List[str]]] = None,
        county_col: str = "adm1_name",
    ) -> None:
        if isinstance(test_years, int):
            test_years = [test_years]
        if isinstance(val_years, int):
            val_years = [val_years]

        print(f"--- Engineering Dynamic Data (Target: {target_variable}) ---")
        split_masks = self._process_dynamic(
            test_years=test_years,
            val_years=val_years,
            target_variable=target_variable,
            pred_months=pred_months,
            expected_length=expected_length,
            counties_path=counties_path,
            county_split=county_split,
            county_col=county_col,
        )

        if self.process_static:
            print("--- Engineering Static & Climatology Signatures ---")
            self._process_static(
                test_years=test_years,
                val_years=val_years,
                global_means=global_means,
                pixel_means=pixel_means,
                train_spatial_mask=(
                    split_masks["train"] if split_masks is not None else None
                ),
            )

    def _get_preprocessed_files(self, static: bool = False) -> List[Path]:
        interim = self.interim_folder / "static" if static else self.interim_folder
        nc_files: List[Path] = []
        for folder in sorted(interim.iterdir()):
            if folder.is_dir() and folder.name.endswith("_preprocessed"):
                nc_files.extend(sorted(list(folder.glob("*.nc"))))
        return nc_files

    def _make_dataset(self, static: bool = False) -> xr.Dataset:
        files = sorted(self._get_preprocessed_files(static=static))
        if not files:
            raise FileNotFoundError(
                f"No NetCDF files found in interim (static={static})"
            )

        datasets = []
        for f in files:
            ds = xr.open_dataset(f)
            if "spatial_ref" in ds.data_vars or "spatial_ref" in ds.coords:
                ds = ds.drop_vars("spatial_ref", errors="ignore")

            if "lst_night" in ds.data_vars or "lst_night" in ds.coords:
                ds = ds.drop_vars("lst_night", errors="ignore")
            if self.name.lower().endswith("vci3m"):
                ds = ds.drop_vars(["modis_VCI", "ndvi"], errors="ignore")
            elif self.name.lower().endswith("vci"):
                ds = ds.drop_vars(["modis_VCI3M", "ndvi"], errors="ignore")
            elif self.name.lower().endswith("ndvi"):
                ds = ds.drop_vars(["modis_VCI3M", "modis_VCI"], errors="ignore")

            datasets.append(ds)

        base_ds = datasets[0]
        for ds in datasets[1:]:
            base_ds = base_ds.merge(ds, join="inner")
        return base_ds

    def calculate_static_means_ds(
        self,
        test_years: List[int],
        val_years: List[int],
        global_means_bool: bool = False,
        pixel_means_bool: bool = True,
        train_spatial_mask: Optional[xr.DataArray] = None,
    ) -> xr.Dataset:
        dynamic_ds = self._make_dataset(static=False)

        # Exclude validation and test years from climatological normal calculations
        holdout_years = test_years + val_years
        min_year = int(dynamic_ds["time.year"].min())
        max_train_year = min(holdout_years) - 1

        train_slice = dynamic_ds.sel(
            time=slice(f"{min_year}-01-01", f"{max_train_year}-12-31")
        )

        static_mean_vars = {}
        if pixel_means_bool:
            # Compute 2002-2019 pixel climatologies across ALL pixels (unmasked spatially)
            # so test-county pixels retain their own historical climate normals at inference.
            pixel_means = train_slice.mean(dim="time", skipna=True)
            for var in pixel_means.data_vars:
                static_mean_vars[f"{var}_pixel_mean"] = pixel_means[var]

        if global_means_bool:
            global_src = (
                train_slice.where(train_spatial_mask)
                if train_spatial_mask is not None
                else train_slice
            )
            global_means = global_src.mean(dim=["lat", "lon", "time"], skipna=True)
            for var in global_means.data_vars:
                static_mean_vars[f"{var}_global_mean"] = global_means[var]

        return xr.Dataset(static_mean_vars)

    def _process_static(
        self,
        test_years: List[int],
        val_years: List[int],
        global_means: bool = False,
        pixel_means: bool = True,
        train_spatial_mask: Optional[xr.DataArray] = None,
    ) -> None:
        output_file = self.static_output_folder / "data.nc"

        try:
            static_ds = self._make_dataset(static=True)
        except (FileNotFoundError, ValueError):
            static_ds = xr.Dataset()

        static_means = self.calculate_static_means_ds(
            test_years=test_years,
            val_years=val_years,
            global_means_bool=global_means,
            pixel_means_bool=pixel_means,
            train_spatial_mask=train_spatial_mask,
        )

        if len(static_ds.data_vars) > 0:
            static_ds = xr.merge([static_ds, static_means], join="exact")
        else:
            static_ds = static_means

        # Compute scalar normalization statistics strictly on training counties
        # while saving unmasked static_ds so val/test pixels retain their local features.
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

        static_ds.to_netcdf(output_file)
        with (self.static_output_folder / "normalizing_dict.pkl").open("wb") as f:
            pickle.dump(normalization_dict, f)

    def _process_dynamic(
        self,
        test_years: List[int],
        val_years: List[int],
        target_variable: str,
        pred_months: int,
        expected_length: Optional[int],
        counties_path: Optional[Union[str, Path]] = None,
        county_split: Optional[Dict[str, List[str]]] = None,
        county_col: str = "adm1_name",
    ) -> Optional[Dict[str, xr.DataArray]]:
        data = self._make_dataset(static=False)
        assert target_variable in data.data_vars, (
            f"Target variable {target_variable} not found. Available: {list(data.data_vars)}"
        )

        split_masks: Optional[Dict[str, xr.DataArray]] = None
        if county_split is not None:
            if counties_path is None:
                counties_path = self.data_folder / "boundaries/kenya_counties.gpkg"
            split_masks = self.build_county_split_masks(
                ds=data,
                counties_path=counties_path,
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
            expected_length=expected_length,
            split_masks=split_masks,
        )

        # Dynamic normalization strictly over training years AND training counties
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

        # Stratify training pairs (masked to training counties if split_masks is set)
        self._stratify_training_data(
            train_ds=train_ds,
            target_variable=target_variable,
            pred_months=pred_months,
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
        expected_length: Optional[int],
        split_masks: Optional[Dict[str, xr.DataArray]] = None,
    ) -> xr.Dataset:
        earliest_holdout_year = min(test_years + val_years)

        train_cutoff = np.datetime64(f"{earliest_holdout_year}-01-01")
        train_mask = ds.time.values < train_cutoff
        train_ds = ds.isel(time=train_mask)

        split_plan = [("val", sorted(val_years)), ("test", sorted(test_years))]
        for split_name, years in split_plan:
            spatial_mask = (
                split_masks[split_name] if split_masks is not None else None
            )
            for yr in years:
                for mo in range(1, 13):
                    xy, _ = self._stratify_xy(
                        ds=ds,
                        year=yr,
                        target_month=mo,
                        target_variable=target_variable,
                        pred_months=pred_months,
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
        expected_length: Optional[int] = 3,
        spatial_mask: Optional[xr.DataArray] = None,
    ) -> Tuple[Optional[Dict[str, xr.Dataset]], date]:
        """
        Extracts antecedent sequence [t-pred_months, t-1] for target month t.
        When `spatial_mask` is provided, masks target `y` outside that split's
        assigned counties so DataLoader selects strictly disjoint spatial pixels.
        """
        max_target_date = date(
            year, target_month, calendar.monthrange(year, target_month)[1]
        )
        _, _, max_train_date = minus_months(year, target_month, diff_months=1)
        _, _, min_train_date = minus_months(
            year, target_month, diff_months=pred_months + 1
        )

        min_np = np.datetime64(str(min_train_date))
        max_train_np = np.datetime64(str(max_train_date))
        target_np = np.datetime64(str(max_target_date))

        x_cond = (ds.time.values > min_np) & (ds.time.values <= max_train_np)
        y_cond = (ds.time.values > max_train_np) & (ds.time.values <= target_np)

        if np.sum(y_cond) != 1:
            return None, max_train_date

        if expected_length is not None and np.sum(x_cond) != expected_length:
            return None, max_train_date

        x_ds = ds.isel(time=x_cond)
        y_ds = ds.isel(time=y_cond)[[target_variable]]

        if spatial_mask is not None:
            y_ds = y_ds.where(spatial_mask)

        return {"x": x_ds, "y": y_ds}, max_train_date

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


# """
# src/engineer/engineer.py

# Data engineering module updated for GEE preprocessed data and Lees et al. (2022).
# """

# import calendar
# import pickle
# from collections import defaultdict
# from datetime import date, datetime
# from pathlib import Path
# from typing import DefaultDict, Dict, List, Optional, Tuple, Union
# from .utils import minus_months

# import numpy as np
# import xarray as xr


# class EALSTMDataEngineer:
#     name = "one_month_forecast_VCI3M"

#     def __init__(
#         self,
#         data_folder: Union[str, Path] = Path("data"),
#         process_static: bool = True,
#         name: Optional[str] = None,
#     ) -> None:
#         self.data_folder = Path(data_folder)
#         self.process_static = process_static
#         self.name = name if name is not None else self.name

#         self.interim_folder = self.data_folder / "interim"
#         assert self.interim_folder.exists(), (
#             f"{self.interim_folder} does not exist. Run preprocessors first."
#         )

#         self.output_folder = self.data_folder / "features" / self.name
#         self.output_folder.mkdir(parents=True, exist_ok=True)

#         if self.process_static:
#             self.static_output_folder = self.data_folder / "features" / "static"
#             self.static_output_folder.mkdir(parents=True, exist_ok=True)

#     def engineer(
#         self,
#         test_years: Union[int, List[int]] = [2023, 2024, 2025],
#         val_years: Union[int, List[int]] = [2020, 2021, 2022],
#         target_variable: str = "modis_VCI3M",
#         pred_months: int = 3,
#         expected_length: Optional[int] = 3,
#         global_means: bool = False,
#         pixel_means: bool = True,
#     ) -> None:
#         if isinstance(test_years, int):
#             test_years = [test_years]
#         if isinstance(val_years, int):
#             val_years = [val_years]

#         print(f"--- Engineering Dynamic Data (Target: {target_variable}) ---")
#         self._process_dynamic(
#             test_years=test_years,
#             val_years=val_years,
#             target_variable=target_variable,
#             pred_months=pred_months,
#             expected_length=expected_length,
#         )

#         if self.process_static:
#             print("--- Engineering Static & Climatology Signatures ---")
#             self._process_static(
#                 test_years=test_years,
#                 val_years=val_years,
#                 global_means=global_means,
#                 pixel_means=pixel_means,
#             )

#     def _get_preprocessed_files(self, static: bool = False) -> List[Path]:
#         interim = self.interim_folder / "static" if static else self.interim_folder
#         nc_files: List[Path] = []
#         for folder in sorted(interim.iterdir()):
#             if folder.is_dir() and folder.name.endswith("_preprocessed"):
#                 nc_files.extend(sorted(list(folder.glob("*.nc"))))
#         return nc_files

#     def _make_dataset(self, static: bool = False) -> xr.Dataset:
#         files = sorted(self._get_preprocessed_files(static=static))
#         if not files:
#             raise FileNotFoundError(
#                 f"No NetCDF files found in interim (static={static})"
#             )

#         datasets = []
#         for f in files:
#             ds = xr.open_dataset(f)
#             # Drop spatial_ref CRS variable present in GEE exports
#             if "spatial_ref" in ds.data_vars or "spatial_ref" in ds.coords:
#                 ds = ds.drop_vars("spatial_ref", errors="ignore")

#             """drop 'ndvi, 'modis_VCI', or 'modis_VCI3M' dependent on the experiment,
#             if present, to avoid duplication"""

#             if self.name.lower().endswith("vci3m"):
#                 if "modis_VCI" in ds.data_vars or "modis_VCI" in ds.coords:
#                     ds = ds.drop_vars("modis_VCI", errors="ignore")
#                 if "ndvi" in ds.data_vars or "ndvi" in ds.coords:
#                     ds = ds.drop_vars("ndvi", errors="ignore")

#             if self.name.lower().endswith("vci"):
#                 if "modis_VCI3M" in ds.data_vars or "modis_VCI3M" in ds.coords:
#                     ds = ds.drop_vars("modis_VCI3M", errors="ignore")
#                 if "ndvi" in ds.data_vars or "ndvi" in ds.coords:
#                     ds = ds.drop_vars("ndvi", errors="ignore")

#             if self.name.lower().endswith("ndvi"):
#                 if "modis_VCI3M" in ds.data_vars or "modis_VCI3M" in ds.coords:
#                     ds = ds.drop_vars("modis_VCI3M", errors="ignore")
#                 if "modis_VCI" in ds.data_vars or "modis_VCI" in ds.coords:
#                     ds = ds.drop_vars("modis_VCI", errors="ignore")

#             datasets.append(ds)

#         base_ds = datasets[0]
#         for ds in datasets[1:]:
#             base_ds = base_ds.merge(ds, join="inner")
#         return base_ds

#     def calculate_static_means_ds(
#         self,
#         test_years: List[int],
#         val_years: List[int],
#         global_means_bool: bool = False,
#         pixel_means_bool: bool = True,
#     ) -> xr.Dataset:
#         dynamic_ds = self._make_dataset(static=False)

#         # Exclude both validation and test years from climatological normal calculations
#         holdout_years = test_years + val_years
#         min_year = int(dynamic_ds["time.year"].min())
#         max_train_year = min(holdout_years) - 1

#         train_slice = dynamic_ds.sel(
#             time=slice(f"{min_year}-01-01", f"{max_train_year}-12-31")
#         )

#         static_mean_vars = {}
#         if pixel_means_bool:
#             pixel_means = train_slice.mean(dim="time", skipna=True)
#             for var in pixel_means.data_vars:
#                 static_mean_vars[f"{var}_pixel_mean"] = pixel_means[var]

#         if global_means_bool:
#             global_means = train_slice.mean(dim=["lat", "lon", "time"], skipna=True)
#             for var in global_means.data_vars:
#                 static_mean_vars[f"{var}_global_mean"] = global_means[var]

#         return xr.Dataset(static_mean_vars)

#     def _process_static(
#         self,
#         test_years: List[int],
#         val_years: List[int],
#         global_means: bool = False,
#         pixel_means: bool = True,
#     ) -> None:
#         output_file = self.static_output_folder / "data.nc"

#         try:
#             static_ds = self._make_dataset(static=True)
#         except (FileNotFoundError, ValueError):
#             static_ds = xr.Dataset()

#         static_means = self.calculate_static_means_ds(
#             test_years=test_years,
#             val_years=val_years,
#             global_means_bool=global_means,
#             pixel_means_bool=pixel_means,
#         )

#         if len(static_ds.data_vars) > 0:
#             static_ds = xr.merge([static_ds, static_means],join="exact")
#         else:
#             static_ds = static_means

#         normalization_dict: DefaultDict[str, Dict[str, float]] = defaultdict(dict)
#         for var in static_ds.data_vars:
#             if "one_hot" in var or var == "soil_type":
#                 mean_val, std_val = 0.0, 1.0
#             else:
#                 mean_val = float(static_ds[var].mean(skipna=True).values)
#                 std_val = float(static_ds[var].std(skipna=True).values)
#                 if std_val == 0.0 or np.isnan(std_val):
#                     std_val = 1.0
#             normalization_dict[var]["mean"] = mean_val
#             normalization_dict[var]["std"] = std_val

#         static_ds.to_netcdf(output_file)
#         with (self.static_output_folder / "normalizing_dict.pkl").open("wb") as f:
#             pickle.dump(normalization_dict, f)

#     def _process_dynamic(
#         self,
#         test_years: List[int],
#         val_years: List[int],
#         target_variable: str,
#         pred_months: int,
#         expected_length: Optional[int],
#     ) -> None:
#         data = self._make_dataset(static=False)
#         assert target_variable in data.data_vars, (
#             f"Target variable {target_variable} not found. Available: {list(data.data_vars)}"
#         )

#         train_ds = self._train_test_split(
#             ds=data,
#             test_years=test_years,
#             val_years=val_years,
#             target_variable=target_variable,
#             pred_months=pred_months,
#             expected_length=expected_length,
#         )

#         # Dynamic normalization strictly over training periods
#         normalization_dict: DefaultDict[str, Dict[str, float]] = defaultdict(dict)
#         for var in train_ds.data_vars:
#             mean_val = float(
#                 train_ds[var].mean(dim=["lat", "lon", "time"], skipna=True).values
#             )
#             std_val = float(
#                 train_ds[var].std(dim=["lat", "lon", "time"], skipna=True).values
#             )
#             if std_val == 0.0 or np.isnan(std_val):
#                 std_val = 1.0
#             normalization_dict[var]["mean"] = mean_val
#             normalization_dict[var]["std"] = std_val

#         with (self.output_folder / "normalizing_dict.pkl").open("wb") as f:
#             pickle.dump(normalization_dict, f)

#         # Stratify training pairs
#         self._stratify_training_data(
#             train_ds=train_ds,
#             target_variable=target_variable,
#             pred_months=pred_months,
#             expected_length=expected_length,
#         )

#     def _train_test_split(
#         self,
#         ds: xr.Dataset,
#         test_years: List[int],
#         val_years: List[int],
#         target_variable: str,
#         pred_months: int,
#         expected_length: Optional[int],
#     ) -> xr.Dataset:
#         earliest_holdout_year = min(test_years + val_years)

#         # Training dataset cutoff strictly before holdout years
#         train_cutoff = np.datetime64(f"{earliest_holdout_year}-01-01")
#         train_mask = ds.time.values < train_cutoff
#         train_ds = ds.isel(time=train_mask)

#         # Generate holdout datasets (Validation and Testing)
#         split_plan = [("val", sorted(val_years)), ("test", sorted(test_years))]
#         for split_name, years in split_plan:
#             for yr in years:
#                 for mo in range(1, 13):
#                     xy, _ = self._stratify_xy(
#                         ds=ds,
#                         year=yr,
#                         target_month=mo,
#                         target_variable=target_variable,
#                         pred_months=pred_months,
#                         expected_length=expected_length,
#                     )
#                     if xy is not None:
#                         self._save(xy, year=yr, month=mo, dataset_type=split_name)

#         return train_ds

#     def _stratify_training_data(
#         self,
#         train_ds: xr.Dataset,
#         target_variable: str,
#         pred_months: int,
#         expected_length: Optional[int],
#     ) -> None:
#         min_date = datetime.strptime(
#             str(train_ds.time.values.min())[:10], "%Y-%m-%d"
#         ).date()
#         max_date = datetime.strptime(
#             str(train_ds.time.values.max())[:10], "%Y-%m-%d"
#         ).date()

#         cur_year, cur_month = max_date.year, max_date.month
#         cur_min_date = max_date

#         while cur_min_date >= min_date:
#             arrays, cur_min_date = self._stratify_xy(
#                 ds=train_ds,
#                 year=cur_year,
#                 target_month=cur_month,
#                 target_variable=target_variable,
#                 pred_months=pred_months,
#                 expected_length=expected_length,
#             )
#             if arrays is not None:
#                 self._save(
#                     arrays,
#                     year=cur_year,
#                     month=cur_month,
#                     dataset_type="train",
#                 )
#             cur_year, cur_month = cur_min_date.year, cur_min_date.month

#     @staticmethod
#     def _stratify_xy(
#         ds: xr.Dataset,
#         year: int,
#         target_month: int,
#         target_variable: str,
#         pred_months: int = 3,
#         expected_length: Optional[int] = 3,
#     ) -> Tuple[Optional[Dict[str, xr.Dataset]], date]:
#         """
#         Extracts antecedent sequence [t-pred_months, t-1] for target month t.
#         Uses diff_months = pred_months + 1 to correctly span 1st-of-month timestamps.
#         """
#         max_target_date = date(
#             year, target_month, calendar.monthrange(year, target_month)[1]
#         )
#         _, _, max_train_date = minus_months(year, target_month, diff_months=1)
#         _, _, min_train_date = minus_months(
#             year, target_month, diff_months=pred_months + 1
#         )

#         min_np = np.datetime64(str(min_train_date))
#         max_train_np = np.datetime64(str(max_train_date))
#         target_np = np.datetime64(str(max_target_date))

#         x_cond = (ds.time.values > min_np) & (ds.time.values <= max_train_np)
#         y_cond = (ds.time.values > max_train_np) & (ds.time.values <= target_np)

#         if np.sum(y_cond) != 1:
#             return None, max_train_date

#         if expected_length is not None and np.sum(x_cond) != expected_length:
#             return None, max_train_date

#         x_ds = ds.isel(time=x_cond)
#         y_ds = ds.isel(time=y_cond)[[target_variable]]

#         return {"x": x_ds, "y": y_ds}, max_train_date

#     def _save(
#         self,
#         ds_dict: Dict[str, xr.Dataset],
#         year: int,
#         month: int,
#         dataset_type: str,
#     ) -> None:
#         save_folder = self.output_folder / dataset_type / f"{year}_{month}"
#         save_folder.mkdir(parents=True, exist_ok=True)
#         for name, ds in ds_dict.items():
#             ds.to_netcdf(save_folder / f"{name}.nc")