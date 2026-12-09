from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import xarray as xr
from .base import BasePreProcessor


class MODISPETPreprocessor(BasePreProcessor):
    """
    Preprocess monthly MODIS MOD16A2GF Potential Evapotranspiration (PET) data
    exported from GEE.

    Expected input filenames (after `check_raw_files` GeoTIFF -> NetCDF conversion):
        pet_modis_kenya_200201.nc
        pet_modis_kenya_200202.nc
        ...

    Expected input:
        Band / Variable: `potential_evaporation` (or single `band_data` DataArray)
        Dimensions: (band, y, x) or (y, x) / (lat, lon)
        Spatial resolution: 500 m (native MOD16A2GF)
        Temporal resolution: Monthly total PET (mm/month)

    MODIS MOD16A2GF scaling & physical bounds:
        Valid raw DN range (if unscaled): 0 to 32700 (fill codes 32761..32767 masked)
        Scale factor (if unscaled): 0.1
        Kenya monthly terrestrial PET physical bounds: 0.0 to 600.0 mm/month
    """

    dataset = "modis_pet"
    static = False

    SCALE_FACTOR = 0.1
    DN_MAX = 32700.0
    PET_MIN = 0.0
    PET_MAX = 600.0

    OUTPUT_VARS = ("potential_evaporation",)

    def __init__(
        self,
        data_folder: Path = Path("data"),
        output_name: Optional[str] = None,
    ) -> None:
        self.static = False
        super().__init__(
            data_folder=data_folder,
            output_name=output_name,
        )

    @classmethod
    def create_new_dataset(
        cls,
        ds: xr.Dataset,
        timestamp: pd.Timestamp,
    ) -> xr.Dataset:
        """
        Standardize an individual monthly MODIS PET dataset into a named
        `potential_evaporation` variable on (time, lat, lon).
        """
        ds = BasePreProcessor.standardize_coordinates(ds)

        data_vars = [v for v in ds.data_vars if v != "spatial_ref"]
        if not data_vars:
            raise ValueError("No data variables found in MODIS PET dataset.")

        if "potential_evaporation" in data_vars:
            da = ds["potential_evaporation"]
        elif "PET" in data_vars:
            da = ds["PET"]
        elif len(data_vars) == 1:
            da = ds[data_vars[0]]
        else:
            raise ValueError(
                f"Expected 'potential_evaporation' or single band variable, found: {data_vars}"
            )

        if "band" in da.dims:
            if da.sizes["band"] != 1:
                raise ValueError(
                    f"Expected single band for MODIS PET, found {da.sizes['band']}."
                )
            da = da.squeeze("band", drop=True)

        da = da.astype("float32")
        if not {"lat", "lon"}.issubset(da.dims):
            raise ValueError(
                f"MODIS PET variable must have (lat, lon) dims. Found: {da.dims}"
            )

        # Guard against unscaled MOD16A2GF DN values (0..32700; >32700 = non-vegetated/fill)
        valid_vals = da.values[np.isfinite(da.values)]
        if valid_vals.size > 0 and np.nanmax(valid_vals) > 2000.0:
            da = da.where((da >= 0.0) & (da <= cls.DN_MAX))
            da = da * cls.SCALE_FACTOR

        # Physical sanity mask for monthly PET in terrestrial Kenya (0 to 600 mm/month)
        da = da.where((da >= cls.PET_MIN) & (da <= cls.PET_MAX))
        da = da.astype("float32").expand_dims(time=[timestamp])
        da.attrs = {
            "long_name": "MODIS Potential Evapotranspiration",
            "units": "mm/month",
            "source": "MODIS/061/MOD16A2GF",
            "temporal_aggregation": "Monthly total",
            "spatial_resolution": "500 m",
        }

        output = xr.Dataset({"potential_evaporation": da})
        if "spatial_ref" in ds:
            output = output.assign_coords(spatial_ref=ds["spatial_ref"])

        return output

    def _preprocess_single(
        self,
        netcdf_filepath: Path,
        reference_grid: xr.Dataset,
        subset_str: Optional[str] = "kenya",
        regrid_method: str = "bilinear",
    ) -> Path:
        """Preprocess one monthly MODIS PET NetCDF file."""
        print(f"Starting work on {netcdf_filepath.name}")

        timestamp = pd.Timestamp(
            self._parse_time_from_filename(netcdf_filepath.name)
        )

        with xr.open_dataset(netcdf_filepath) as source:
            ds = self.create_new_dataset(source, timestamp)
            ds.load()

        if subset_str is not None:
            ds = self.chop_roi(ds, subset_str)

        ds = self.regrid(
            ds,
            reference_grid,
            method=regrid_method,
        )
        ds.load()

        output_path = self.interim / netcdf_filepath.name
        print(f"Saving to {output_path}")

        encoding = {
            var: {
                "dtype": "float32",
                "zlib": True,
                "complevel": 4,
                "_FillValue": np.float32(np.nan),
            }
            for var in self.OUTPUT_VARS
        }
        ds.to_netcdf(output_path, encoding=encoding)
        print(f"** Done for MODIS PET {netcdf_filepath.name} **")

        return output_path

    def merge_files(
        self,
        subset_str: Optional[str] = "kenya",
        filename: Optional[str] = None,
    ) -> Path:
        """Merge monthly MODIS PET files along the time dimension."""
        files = self.get_filepaths("interim")
        if not files:
            raise FileNotFoundError(
                f"No interim NetCDF files found in {self.interim}"
            )

        print(f"Merging {len(files)} monthly MODIS PET files...")

        with xr.open_mfdataset(
            files,
            combine="by_coords",
            join="exact",
            compat="equals",
            chunks={"time": 12},
        ) as source:
            ds = source.sortby("time")
            self.validate_monthly_time(ds)

            if filename is None:
                filename = (
                    f"data_{self.dataset}_{subset_str}.nc"
                    if subset_str is not None
                    else f"data_{self.dataset}.nc"
                )

            output_path = self.out_dir / filename
            encoding = {
                var: {
                    "dtype": "float32",
                    "zlib": True,
                    "complevel": 4,
                    "_FillValue": np.float32(np.nan),
                }
                for var in self.OUTPUT_VARS
            }

            print("Writing merged MODIS PET dataset...")
            ds.to_netcdf(output_path, encoding=encoding)

        print(f"\n**** {output_path} Created! ****\n")
        return output_path

    def preprocess(
        self,
        regrid: Path,
        subset_str: Optional[str] = "kenya",
        regrid_method: str = "bilinear",
        n_processes: int = 1,
        cleanup: bool = False,
    ) -> Path:
        """Preprocess all monthly MODIS PET NetCDF files."""
        print(
            f"Reading data from {self.raw_folder}. "
            f"Writing to {self.interim}"
        )

        if n_processes != 1:
            raise ValueError(
                "MODIS PET regridding must use n_processes=1 to avoid "
                "concurrent access to xESMF weight files."
            )

        if regrid is None:
            raise ValueError(
                "A reference grid is required via the 'regrid' argument."
            )

        if not regrid.exists():
            raise FileNotFoundError(f"Reference grid not found: {regrid}")

        nc_files = self.get_filepaths("raw")
        if not nc_files:
            raise FileNotFoundError(
                f"No MODIS PET NetCDF files found in {self.raw_folder / self.dataset}"
            )

        reference_grid = self.load_reference_grid(regrid)

        outputs = []
        for ix, filepath in enumerate(nc_files):
            print(f"\nProcessing file {ix + 1}/{len(nc_files)}")
            output = self._preprocess_single(
                filepath,
                reference_grid=reference_grid,
                subset_str=subset_str,
                regrid_method=regrid_method,
            )
            outputs.append(output)

        outpath = self.merge_files(subset_str=subset_str)

        if cleanup:
            for filepath in outputs:
                filepath.unlink(missing_ok=True)

        return outpath