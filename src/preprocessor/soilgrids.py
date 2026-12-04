from pathlib import Path
from typing import Dict, Optional
import numpy as np
import xarray as xr
from .base import BasePreProcessor


class SoilGridsPreprocessor(BasePreProcessor):
    """
    Preprocess static ISRIC SoilGrids v2.0 Volumetric Water Content data
    (`ISRIC/SoilGrids250m/v2_0`: `wv0010`, `wv0033`, `wv1500`) exported from GEE,
    replacing ERA5-Land static soil type.

    Expected raw directory:
        data/raw/soilgrids/soilgrids_kenya.nc

    Expected input bands (8 continuous root-zone hydraulic variables):
        - swc_10kpa_topsoil   (0-30 cm volumetric water content at 10 kPa)
        - swc_10kpa_subsoil   (30-100 cm volumetric water content at 10 kPa)
        - swc_33kpa_topsoil   (0-30 cm field capacity at 33 kPa)
        - swc_33kpa_subsoil   (30-100 cm field capacity at 33 kPa)
        - swc_1500kpa_topsoil (0-30 cm wilting point at 1500 kPa)
        - swc_1500kpa_subsoil (30-100 cm wilting point at 1500 kPa)
        - awc_topsoil         (0-30 cm plant-available water capacity: FC - WP)
        - awc_subsoil         (30-100 cm plant-available water capacity: FC - WP)

    Regridding strategy:
        - Continuous soil water variables -> 'bilinear' (or 'conservative')
    """

    dataset = "soilgrids"
    static = True

    SWC_SCALE_FACTOR = 0.001  # Used only if input is scaled x1000 (10^-3 cm3/cm3)

    CONTINUOUS_VARS: Dict[str, str] = {
        "swc_10kpa_topsoil": "SoilGrids 0-30 cm volumetric water content at 10 kPa (near saturation)",
        "swc_10kpa_subsoil": "SoilGrids 30-100 cm volumetric water content at 10 kPa (near saturation)",
        "swc_33kpa_topsoil": "SoilGrids 0-30 cm volumetric water content at 33 kPa (field capacity)",
        "swc_33kpa_subsoil": "SoilGrids 30-100 cm volumetric water content at 33 kPa (field capacity)",
        "swc_1500kpa_topsoil": "SoilGrids 0-30 cm volumetric water content at 1500 kPa (wilting point)",
        "swc_1500kpa_subsoil": "SoilGrids 30-100 cm volumetric water content at 1500 kPa (wilting point)",
        "awc_topsoil": "SoilGrids 0-30 cm plant-available water capacity (FC - WP)",
        "awc_subsoil": "SoilGrids 30-100 cm plant-available water capacity (FC - WP)",
    }

    def __init__(
        self,
        data_folder: Path = Path("data"),
        output_name: Optional[str] = None,
    ) -> None:
        self.static = True
        super().__init__(
            data_folder=data_folder,
            output_name=output_name,
        )

    @classmethod
    def create_new_dataset(
        cls,
        ds: xr.Dataset,
    ) -> xr.Dataset:
        """
        Parse raw SoilGrids v2.0 Volumetric Water Content NetCDF into a
        standardized xarray Dataset of 8 continuous variables (m3 m-3).
        """
        ds = BasePreProcessor.standardize_coordinates(ds)
        data_vars = [v for v in ds.data_vars if v != "spatial_ref"]
        raw_bands = {}

        if len(data_vars) == 1 and "band" in ds[data_vars[0]].dims:
            da_multi = ds[data_vars[0]]
            band_names = da_multi.attrs.get("long_name")
            if band_names is None:
                raise ValueError(
                    "Multi-band SoilGrids variable lacks 'long_name' band metadata."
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
            for v in data_vars:
                da_v = ds[v]
                if "band" in da_v.dims:
                    if da_v.sizes["band"] != 1:
                        raise ValueError(
                            f"Expected single band for '{v}', found {da_v.sizes['band']}."
                        )
                    da_v = da_v.squeeze("band", drop=True)
                raw_bands[str(v)] = da_v

        missing = [b for b in cls.CONTINUOUS_VARS if b not in raw_bands]
        if missing:
            raise ValueError(
                f"Missing expected SoilGrids VWC bands: {missing}. "
                f"Found: {list(raw_bands.keys())}"
            )

        out_vars = {}
        for var_name, long_name in cls.CONTINUOUS_VARS.items():
            da = raw_bands[var_name].astype("float32")
            # Mask GEE nodata sentinel (-9999.0 / -32768)
            da = da.where(da > -9000.0)

            # Support both native m3 m-3 floats (0..1) and scaled x1000 integers (0..1000)
            valid_vals = da.values[np.isfinite(da.values)]
            if valid_vals.size > 0 and np.nanmax(valid_vals) > 1.5:
                da = da * cls.SWC_SCALE_FACTOR

            # Physical volumetric water content bounds: 0 <= theta <= 1.0 m3 m-3
            da = da.where((da >= 0.0) & (da <= 1.0)).astype("float32")
            da.attrs = {
                "long_name": long_name,
                "units": "m3 m-3",
                "source": "ISRIC/SoilGrids250m/v2_0",
                "spatial_resolution": "250 m",
            }
            out_vars[var_name] = da

        out_ds = xr.Dataset(out_vars, attrs=ds.attrs)
        if "spatial_ref" in ds:
            out_ds["spatial_ref"] = ds["spatial_ref"]

        return out_ds

    def preprocess(
        self,
        subset_str: Optional[str] = "kenya",
        regrid: Optional[Path] = None,
        regrid_method: str = "bilinear",
    ) -> Path:
        """
        Preprocess static SoilGrids v2.0 Volumetric Water Content data.
        """
        print(
            f"Reading static SoilGrids data from "
            f"{self.raw_folder / self.dataset}"
        )

        nc_files = self.get_filepaths()
        if not nc_files:
            raise FileNotFoundError(
                f"No NetCDF files found for {self.dataset} in "
                f"{self.raw_folder / self.dataset}"
            )

        if len(nc_files) != 1:
            raise ValueError(
                "Expected exactly one static SoilGrids NetCDF file. "
                f"Found {len(nc_files)} files: {nc_files}"
            )

        reference_grid = None
        if regrid is not None:
            reference_grid = self.load_reference_grid(regrid)

        source_path = nc_files[0]
        print(f"Processing {source_path.name}")

        with xr.open_dataset(source_path) as source:
            ds = self.create_new_dataset(source)
            ds = self.chop_roi(ds, subset_str)

            if reference_grid is not None:
                ds = self.regrid(
                    ds,
                    reference_grid,
                    method=regrid_method,
                )

            # Enforce joint spatial validity mask across all 8 hydraulic channels
            valid_vars = [v for v in ds.data_vars if v != "spatial_ref"]
            joint_valid = ds[valid_vars[0]].notnull()
            for v in valid_vars[1:]:
                joint_valid = joint_valid & ds[v].notnull()

            for v in valid_vars:
                ds[v] = ds[v].where(joint_valid).astype("float32")

            ds.attrs.update({
                "description": (
                    "ISRIC SoilGrids v2.0 static root-zone volumetric water "
                    "content (10 kPa, 33 kPa, 1500 kPa) and plant-available "
                    "water capacity."
                ),
                "source": "ISRIC/SoilGrids250m/v2_0",
            })
            ds.load()

        filename = (
            f"data_{self.dataset}_{subset_str}.nc"
            if subset_str is not None
            else f"data_{self.dataset}.nc"
        )
        output_path = self.out_dir / filename

        print(f"Saving processed SoilGrids data to {output_path}")
        encoding = {
            var: {
                "dtype": "float32",
                "zlib": True,
                "complevel": 4,
                "_FillValue": np.float32(np.nan),
            }
            for var in ds.data_vars
            if var != "spatial_ref"
        }
        ds.to_netcdf(output_path, encoding=encoding)

        print(f"\n**** {output_path} Created! ****\n")
        return output_path