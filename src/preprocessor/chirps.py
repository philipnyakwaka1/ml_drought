from functools import partial
from multiprocessing import Pool
from pathlib import Path
import re
from typing import Optional, Tuple

import numpy as np
import xarray as xr

from ..analysis.indices.spi import StandardizedPrecipitationIndex
from .base import BasePreProcessor


class CHIRPSPreprocessor(BasePreProcessor):
    """
    Preprocessor for monthly CHIRPS precipitation data.

    GEE performs the temporal aggregation before export.
    CHIRPS values represent monthly accumulated precipitation.

    This class performs:
    - Time coordinate assignment.
    - Spatial coordinate standardization.
    - ROI selection.
    - Optional spatial regridding.
    - Monthly file merging.
    - Monthly SPI (SPI-1) and optional trailing rolling SPI calculation.
    """

    dataset = "chirps"

    @staticmethod
    def create_new_dataset(
        ds: xr.Dataset,
    ) -> xr.Dataset:
        """
        Standardize an individual monthly CHIRPS dataset.

        Expected input:
            chirps(band, y, x)

        Expected output:
            chirps(time, lat, lon)
        """
        ds = BasePreProcessor.standardize_coordinates(ds)

        if "band" in ds.dims:
            if ds.sizes["band"] != 1:
                raise ValueError(
                    "Expected a singleton band dimension, "
                    f"found band={ds.sizes['band']}."
                )
            ds = ds.squeeze(
                dim="band",
                drop=True,
            )

        if "chirps" not in ds.data_vars:
            raise KeyError(
                "Expected a 'chirps' data variable in the input dataset."
            )

        time_period = ds.attrs.get("time_period")
        if time_period is None:
            raise ValueError(
                "Missing 'time_period' attribute in CHIRPS dataset."
            )

        if not re.fullmatch(r"\d{4}-\d{2}", str(time_period)):
            raise ValueError(
                f"Invalid time_period format: {time_period}. "
                "Expected YYYY-MM."
            )

        timestamp = np.datetime64(
            f"{time_period}-01",
            "ns",
        )

        ds.attrs.pop("time_period", None)
        ds = ds.expand_dims(time=[timestamp])
        return ds

    def _preprocess_single(
        self,
        netcdf_filepath: Path,
        subset_str: Optional[str] = "kenya",
        regrid: Optional[xr.Dataset] = None,
        regrid_method: str = "bilinear",
    ) -> Path:
        """
        Preprocess one monthly CHIRPS NetCDF file.
        """
        print(f"Starting work on {netcdf_filepath.name}")

        with xr.open_dataset(netcdf_filepath) as source:
            ds = self.create_new_dataset(source)

            if subset_str is not None:
                ds = self.chop_roi(
                    ds,
                    subset_str,
                )

            if regrid is not None:
                ds = self.regrid(
                    ds,
                    regrid,
                    method=regrid_method,
                )

            ds.load()

        filename = self.create_filename(
            netcdf_filepath.name,
            subset_name=subset_str,
        )

        output_path = self.interim / filename
        ds.to_netcdf(output_path)
        print(f"Saved: {output_path}")
        return output_path

    def _convert_to_SPI(
        self,
        ds: xr.Dataset,
        variable: str = "chirps",
        rolling_window: int = 3,
        reference_period: Optional[Tuple[str, str]] = None,
    ) -> xr.Dataset:
        """
        Calculate monthly SPI (`chirps_SPI`) and an optional trailing rolling
        average of SPI (`chirps_SPI{rolling_window}M`).
        """
        index = StandardizedPrecipitationIndex(ds=ds)
        index.fit(
            variable=variable,
            rolling_window=rolling_window,
            reference_period=reference_period,
        )

        result = index.index
        rename = {f"{variable}_spi": "chirps_SPI"}

        if rolling_window > 1:
            rolling_name = f"{variable}_spi_{rolling_window}"
            rename[rolling_name] = f"chirps_SPI{rolling_window}M"

        result = result.rename(rename)

        result["chirps_SPI"].attrs.update({
            "long_name": "CHIRPS Standardized Precipitation Index (SPI-1)",
            "units": "1",
        })

        if rolling_window > 1:
            rolling_variable = f"chirps_SPI{rolling_window}M"
            result[rolling_variable].attrs.update({
                "long_name": f"{rolling_window}-month rolling CHIRPS Standardized Precipitation Index",
                "units": "1",
                "rolling_window": rolling_window,
                "rolling_alignment": "trailing",
            })

        return result

    def merge_files(
        self,
        subset_str: Optional[str] = "kenya",
        filename: Optional[str] = None,
        reference_period: Optional[Tuple[str, str]] = ("2002", "2019"),
        rolling_window: int = 3,
    ) -> Path:
        """
        Merge monthly CHIRPS files, calculate SPI (`chirps_SPI`) and optional
        trailing rolling SPI (`chirps_SPI3M`), and save the combined dataset.
        """
        if rolling_window < 1:
            raise ValueError(
                "rolling_window must be greater than or equal to 1."
            )

        files = self.get_filepaths("interim")
        if not files:
            raise FileNotFoundError(
                f"No interim NetCDF files found in {self.interim}"
            )

        print(f"Merging {len(files)} monthly CHIRPS files...")

        with xr.open_mfdataset(
            files,
            combine="by_coords",
            join="exact",
            compat="equals",
            chunks={"time": 12},
        ) as source:
            ds = source.sortby("time")
            self.validate_monthly_time(ds)

            spi = self._convert_to_SPI(
                ds,
                variable="chirps",
                rolling_window=rolling_window,
                reference_period=reference_period,
            )

            ds = xr.merge(
                [ds, spi],
                join="exact",
                compat="no_conflicts",
            )

            if filename is None:
                filename = (
                    f"data_{self.dataset}_{subset_str}.nc"
                    if subset_str is not None
                    else f"data_{self.dataset}.nc"
                )

            output_path = self.out_dir / filename

            output_variables = ["chirps", "chirps_SPI"]
            if rolling_window > 1:
                output_variables.append(f"chirps_SPI{rolling_window}M")

            encoding = {
                variable: {
                    "dtype": "float32",
                    "zlib": True,
                    "complevel": 4,
                    "_FillValue": np.float32(np.nan),
                }
                for variable in output_variables
            }

            print("Writing merged CHIRPS and SPI dataset...")
            ds.to_netcdf(
                output_path,
                encoding=encoding,
            )

        print(f"\n**** {output_path} Created! ****\n")
        return output_path

    def preprocess(
        self,
        subset_str: Optional[str] = "kenya",
        regrid: Optional[Path] = None,
        regrid_method: str = "bilinear",
        reference_period: Optional[Tuple[str, str]] = ("2002", "2019"),
        rolling_window: int = 3,
        n_processes: int = 1,
        cleanup: bool = False,
    ) -> Path:
        """
        Preprocess all monthly CHIRPS NetCDF files and derive SPI products.
        """
        print(
            f"Reading data from {self.raw_folder}. "
            f"Writing to {self.interim}"
        )

        if rolling_window < 1:
            raise ValueError(
                "rolling_window must be greater than or equal to 1."
            )

        nc_files = self.get_filepaths("raw")
        if not nc_files:
            raise FileNotFoundError(
                f"No CHIRPS NetCDF files found in "
                f"{self.raw_folder / self.dataset}"
            )

        if regrid is not None:
            regrid = self.load_reference_grid(regrid)

        n_processes = max(1, int(n_processes))
        n_processes = min(n_processes, len(nc_files))

        if regrid is not None and n_processes > 1:
            raise ValueError(
                "Use n_processes=1 when regridding. "
                "This avoids concurrent access to xESMF weight files."
            )

        if n_processes > 1:
            print(
                f"Processing {len(nc_files)} files "
                f"using {n_processes} workers."
            )
            with Pool(processes=n_processes) as pool:
                outputs = pool.map(
                    partial(
                        self._preprocess_single,
                        subset_str=subset_str,
                        regrid=regrid,
                    ),
                    nc_files,
                )
        else:
            outputs = []
            for filepath in nc_files:
                output = self._preprocess_single(
                    filepath,
                    subset_str=subset_str,
                    regrid=regrid,
                    regrid_method=regrid_method,
                )
                outputs.append(output)

        merged_file = self.merge_files(
            subset_str=subset_str,
            reference_period=reference_period,
            rolling_window=rolling_window,
        )

        if cleanup:
            for filepath in outputs:
                filepath.unlink(missing_ok=True)
        return merged_file