from pathlib import Path
import shutil
import tempfile
from typing import Optional
import netCDF4 as nc4
import numpy as np
import pandas as pd
import xarray as xr
from .base import BasePreProcessor


class MODISLSTPreprocessor(BasePreProcessor):
    """
    Preprocess monthly MODIS MOD11A2.061 Land Surface Temperature (LST) data
    exported from GEE.

    Expected input filenames:
        lst_modis_kenya_200201.nc
        lst_modis_kenya_200202.nc
        ...

    Expected input:
        Bands / Variables: LST_Day_1km, LST_Night_1km
        Dimensions: (band, y, x) or named variables on (y, x) / (lat, lon)
        Spatial resolution: 1000 m (1 km)
        Temporal resolution: Monthly mean of 8-day QA-masked composites

    MODIS MOD11A2.061 official scaling:
        LST (Kelvin)  = DN * 0.02
        LST (Celsius) = DN * 0.02 - 273.15
        Official MOD11A2 valid DN range: 7500 to 65535 (0 = official fill value)
    """

    dataset = "modis_lst"
    static = False

    SCALE_FACTOR = 0.02
    KELVIN_TO_CELSIUS = -273.15
    DN_MIN = 7500.0
    DN_MAX = 65535.0

    EXPECTED_BANDS = ("LST_Day_1km", "LST_Night_1km")
    OUTPUT_VARS = ("lst_day", "lst_night")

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
        Standardize an individual monthly MODIS LST dataset into named
        `lst_day` and `lst_night` variables on (time, lat, lon) without
        applying any unofficial value clipping or heuristic sanity masks.
        """
        ds = BasePreProcessor.standardize_coordinates(ds)

        data_vars = [v for v in ds.data_vars if v != "spatial_ref"]
        raw_bands = {}

        # Case 1: Multi-band DataArray (band, lat, lon) from rioxarray GeoTIFF conversion
        if len(data_vars) == 1 and "band" in ds[data_vars[0]].dims:
            da_multi = ds[data_vars[0]]
            band_names = da_multi.attrs.get("long_name")
            if band_names is None:
                raise ValueError(
                    "Multi-band MODIS LST variable lacks 'long_name' band metadata."
                )
            band_names = list(band_names)
            band_ids = da_multi["band"].values
            if len(band_names) != len(band_ids):
                raise ValueError(
                    "Band name count does not match band coordinate length."
                )
            for b_id, b_name in zip(band_ids, band_names):
                raw_bands[str(b_name)] = da_multi.sel(band=b_id, drop=True)
        else:
            # Case 2: Already separated into individual named variables
            for v in data_vars:
                da_v = ds[v]
                if "band" in da_v.dims:
                    if da_v.sizes["band"] != 1:
                        raise ValueError(
                            f"Expected single band for '{v}', found {da_v.sizes['band']}."
                        )
                    da_v = da_v.squeeze("band", drop=True)
                raw_bands[str(v)] = da_v

        missing = [b for b in cls.EXPECTED_BANDS if b not in raw_bands]
        if missing:
            raise ValueError(
                f"Missing expected MODIS LST bands: {missing}. "
                f"Found: {list(raw_bands.keys())}"
            )

        band_map = {
            "LST_Day_1km": ("lst_day", "MODIS Daytime Land Surface Temperature"),
            "LST_Night_1km": ("lst_night", "MODIS Nighttime Land Surface Temperature"),
        }

        out_vars = {}
        for src_band, (out_name, long_name) in band_map.items():
            da = raw_bands[src_band].astype("float32")
            if not {"lat", "lon"}.issubset(da.dims):
                raise ValueError(
                    f"Band '{src_band}' must have (lat, lon) dims. Found: {da.dims}"
                )

            # Convert unscaled DN (7500..65535; 0 = official fill) or pre-scaled Kelvin to degrees Celsius
            valid_vals = da.values[np.isfinite(da.values)]
            if valid_vals.size > 0 and np.nanmax(valid_vals) > 1000.0:
                da = da.where((da >= cls.DN_MIN) & (da <= cls.DN_MAX))
                da = da * cls.SCALE_FACTOR + cls.KELVIN_TO_CELSIUS
            elif valid_vals.size > 0 and np.nanmax(valid_vals) > 150.0:
                da = da + cls.KELVIN_TO_CELSIUS

            da = da.astype("float32").expand_dims(time=[timestamp])
            da.attrs = {
                "long_name": long_name,
                "units": "degC",
                "source": "MODIS/061/MOD11A2",
                "scale_factor_applied": cls.SCALE_FACTOR,
                "temporal_aggregation": "Monthly mean",
                "spatial_resolution": "1000 m",
            }
            out_vars[out_name] = da

        output = xr.Dataset(out_vars)
        if "spatial_ref" in ds:
            output = output.assign_coords(spatial_ref=ds["spatial_ref"])

        return output

    def _preprocess_single(
        self,
        netcdf_filepath: Path,
        reference_grid: Optional[xr.Dataset] = None,
        subset_str: Optional[str] = "kenya",
        regrid_method: Optional[str] = "bilinear",
    ) -> Path:
        """Preprocess one monthly MODIS LST NetCDF file."""
        print(f"Starting work on {netcdf_filepath.name}")

        timestamp = pd.Timestamp(
            self._parse_time_from_filename(netcdf_filepath.name)
        )

        with xr.open_dataset(netcdf_filepath) as source:
            ds = self.create_new_dataset(source, timestamp)
            ds.load()

        if subset_str is not None:
            ds = self.chop_roi(ds, subset_str)

        if reference_grid is not None:
            ds = self.regrid(
                ds,
                reference_grid,
                method=regrid_method or "bilinear",
            )
            ds.load()

        output_path = self.interim / netcdf_filepath.name
        print(f"Saving to {output_path}")

        encoding = {
            var: {
                "dtype": "float32",
                "zlib": True,
                "complevel": 1,
                "_FillValue": np.float32(np.nan),
            }
            for var in self.OUTPUT_VARS
        }
        ds.to_netcdf(output_path, encoding=encoding)
        print(f"** Done for MODIS LST {netcdf_filepath.name} **")

        return output_path

    def merge_files(
        self,
        subset_str: Optional[str] = "kenya",
        filename: Optional[str] = None,
    ) -> Path:
        """
        Sequentially merge monthly MODIS LST files along the time dimension
        with low memory overhead (<100 MB RAM) and local SSD staging to avoid
        Dask/HDF5 thread contention and Google Drive FUSE stalls.
        """
        if filename is None:
            filename = (
                f"data_{self.dataset}_{subset_str}.nc"
                if subset_str is not None
                else f"data_{self.dataset}.nc"
            )

        # Exclude any previously written or partial merged output file
        files = [
            f
            for f in self.get_filepaths("interim")
            if f.name != filename and not f.name.startswith(f"data_{self.dataset}")
        ]
        if not files:
            raise FileNotFoundError(
                f"No monthly interim NetCDF files found in {self.interim}"
            )

        files = sorted(
            files,
            key=lambda p: pd.Timestamp(self._parse_time_from_filename(p.name)),
        )
        timestamps = pd.DatetimeIndex(
            [pd.Timestamp(self._parse_time_from_filename(p.name)) for p in files],
            name="time",
        )
        self.validate_monthly_time(xr.Dataset(coords={"time": timestamps}))

        print(f"Merging {len(files)} monthly MODIS LST files sequentially...")

        with xr.open_dataset(files[0]) as ref:
            lat_vals = ref["lat"].values
            lon_vals = ref["lon"].values
            lat_attrs = dict(ref["lat"].attrs)
            lon_attrs = dict(ref["lon"].attrs)
            var_attrs = {v: dict(ref[v].attrs) for v in self.OUTPUT_VARS}
            spatial_ref_da = ref["spatial_ref"] if "spatial_ref" in ref else None

        output_path = self.out_dir / filename
        ref_epoch = pd.Timestamp("2002-01-01")
        time_nums = (timestamps - ref_epoch).days.to_numpy(dtype=np.int64)
        chunk_shape = (1, min(256, len(lat_vals)), min(256, len(lon_vals)))

        with tempfile.TemporaryDirectory() as tmpdir:
            stage_path = Path(tmpdir) / filename
            with nc4.Dataset(stage_path, "w", format="NETCDF4") as dst:
                dst.createDimension("time", len(files))
                dst.createDimension("lat", len(lat_vals))
                dst.createDimension("lon", len(lon_vals))

                t_var = dst.createVariable("time", "i8", ("time",))
                t_var.units = "days since 2002-01-01 00:00:00"
                t_var.calendar = "proleptic_gregorian"
                t_var[:] = time_nums

                lat_var = dst.createVariable("lat", "f8", ("lat",))
                lat_var.setncatts(lat_attrs)
                lat_var[:] = lat_vals

                lon_var = dst.createVariable("lon", "f8", ("lon",))
                lon_var.setncatts(lon_attrs)
                lon_var[:] = lon_vals

                if spatial_ref_da is not None:
                    sref_var = dst.createVariable("spatial_ref", "i4", ())
                    sref_var.setncatts(dict(spatial_ref_da.attrs))
                    sref_var.assignValue(int(spatial_ref_da.values))

                out_vars = {}
                for var in self.OUTPUT_VARS:
                    nc_v = dst.createVariable(
                        var,
                        "f4",
                        ("time", "lat", "lon"),
                        zlib=True,
                        complevel=1,
                        chunksizes=chunk_shape,
                        fill_value=np.float32(np.nan),
                    )
                    nc_v.setncatts(var_attrs[var])
                    if spatial_ref_da is not None:
                        nc_v.grid_mapping = "spatial_ref"
                    out_vars[var] = nc_v

                for idx, filepath in enumerate(files):
                    with xr.open_dataset(filepath) as src:
                        if src.sizes["lat"] != len(lat_vals) or src.sizes["lon"] != len(lon_vals):
                            raise ValueError(
                                f"Grid shape mismatch in {filepath.name}: "
                                f"expected ({len(lat_vals)}, {len(lon_vals)}), "
                                f"got ({src.sizes['lat']}, {src.sizes['lon']})."
                            )
                        for var in self.OUTPUT_VARS:
                            out_vars[var][idx, :, :] = (
                                src[var].isel(time=0).values.astype(np.float32)
                            )

                    if (idx + 1) % 48 == 0 or (idx + 1) == len(files):
                        print(f"  Written {idx + 1}/{len(files)} months...")

            print(f"Copying merged file to {output_path}...")
            shutil.copy2(stage_path, output_path)

        print(f"\n**** {output_path} Created! ****\n")
        return output_path

    def preprocess(
        self,
        regrid: Optional[Path] = None,
        subset_str: Optional[str] = "kenya",
        regrid_method: Optional[str] = "bilinear",
        n_processes: int = 1,
        cleanup: bool = False,
    ) -> Path:
        """Preprocess all monthly MODIS LST NetCDF files."""
        print(
            f"Reading data from {self.raw_folder}. "
            f"Writing to {self.interim}"
        )

        if regrid is not None and n_processes != 1:
            raise ValueError(
                "MODIS LST regridding must use n_processes=1 to avoid "
                "concurrent access to xESMF weight files."
            )

        reference_grid: Optional[xr.Dataset] = None
        if regrid is not None:
            if not regrid.exists():
                raise FileNotFoundError(f"Reference grid not found: {regrid}")
            reference_grid = self.load_reference_grid(regrid)
        else:
            print(
                "No reference grid provided; preserving native ~1 km MODIS LST "
                "grid as reference output."
            )

        nc_files = self.get_filepaths("raw")
        if not nc_files:
            raise FileNotFoundError(
                f"No MODIS LST NetCDF files found in {self.raw_folder / self.dataset}"
            )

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