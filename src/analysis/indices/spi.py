from typing import Optional, Tuple
import warnings

import numpy as np
from scipy import special
import xarray as xr


class StandardizedPrecipitationIndex:
    """
    Standardized Precipitation Index (SPI; McKee et al., 1993; WMO, 2012).

    Fits a two-parameter Gamma distribution with mixed zero-precipitation
    probability H(x) = q + (1 - q) * G(x; alpha, beta) independently for each
    spatial pixel and calendar month (Jan..Dec) over a climatological reference
    period, then transforms cumulative probabilities to standard normal deviates
    Z = Phi^{-1}(H(x)).

    The class calculates:
        - Raw monthly SPI (SPI-1).
        - Optional trailing rolling mean of SPI (e.g., 3-month rolling average).
    """

    name = "spi"

    def __init__(self, ds: xr.Dataset) -> None:
        if not isinstance(ds, xr.Dataset):
            raise TypeError("ds must be an xarray Dataset.")

        if "time" not in ds.dims:
            raise ValueError("Input dataset must contain a time dimension.")

        self.ds = ds
        self.index: Optional[xr.Dataset] = None

    @staticmethod
    def rolling_mean(
        da: xr.DataArray,
        rolling_window: int = 3,
    ) -> xr.DataArray:
        if not isinstance(rolling_window, int) or isinstance(rolling_window, bool):
            raise TypeError("rolling_window must be an integer.")

        if rolling_window < 1:
            raise ValueError("rolling_window must be >= 1")

        if "time" not in da.dims:
            raise ValueError("DataArray must have a time dimension")

        return da.rolling(
            time=rolling_window,
            min_periods=rolling_window,
            center=False,
        ).mean()

    @staticmethod
    def standardized_precipitation_index(
        da: xr.DataArray,
        reference: Optional[xr.DataArray] = None,
    ) -> xr.DataArray:
        """
        Calculate monthly pixel-wise SPI-1 via calendar-month Gamma + zero-inflation
        probability fitting over `reference`.
        """
        if "time" not in da.dims:
            raise ValueError("Input DataArray must contain a time dimension.")

        if reference is None:
            reference = da

        if "time" not in reference.dims:
            raise ValueError("Reference DataArray must contain a time dimension.")

        da_f = da.astype("float32")
        ref_f = reference.astype("float32")

        all_vals = da_f.values
        ref_vals = ref_f.values

        all_months = da_f["time"].dt.month.values
        ref_months = ref_f["time"].dt.month.values

        spi_arr = np.full(all_vals.shape, np.nan, dtype=np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)

            for m in range(1, 13):
                m_ref_idx = np.where(ref_months == m)[0]
                m_all_idx = np.where(all_months == m)[0]

                if m_ref_idx.size == 0 or m_all_idx.size == 0:
                    continue

                ref_m = ref_vals[m_ref_idx]
                all_m = all_vals[m_all_idx]

                valid_ref = np.isfinite(ref_m)
                n_valid = valid_ref.sum(axis=0)

                zero_ref = valid_ref & (ref_m <= 0.0)
                pos_ref = valid_ref & (ref_m > 0.0)

                n_zero = zero_ref.sum(axis=0)
                n_pos = pos_ref.sum(axis=0)

                q = np.where(n_valid > 0, n_zero / np.maximum(n_valid, 1), np.nan)

                # Thom (1958) maximum-likelihood approximation for 2-parameter Gamma
                pos_vals = np.where(pos_ref, ref_m, np.nan)
                mean_pos = np.nanmean(pos_vals, axis=0)
                log_pos = np.where(pos_ref, np.log(np.maximum(ref_m, 1e-8)), np.nan)
                mean_log_pos = np.nanmean(log_pos, axis=0)

                a_stat = np.log(np.maximum(mean_pos, 1e-8)) - mean_log_pos
                a_stat = np.where(a_stat > 1e-8, a_stat, np.nan)

                alpha = (1.0 + np.sqrt(1.0 + 4.0 * a_stat / 3.0)) / (4.0 * a_stat)
                beta = mean_pos / alpha

                valid_fit = (
                    (n_valid >= 3)
                    & (n_pos >= 2)
                    & np.isfinite(alpha)
                    & np.isfinite(beta)
                    & (alpha > 0.0)
                    & (beta > 0.0)
                )

                x_scaled = np.where(
                    all_m > 0.0,
                    all_m / np.maximum(beta[None, ...], 1e-8),
                    0.0,
                )
                gamma_cdf = np.where(
                    all_m > 0.0,
                    special.gammainc(alpha[None, ...], x_scaled),
                    0.0,
                )
                h_cdf = q[None, ...] + (1.0 - q[None, ...]) * gamma_cdf

                # Handle hyper-arid calendar months where all reference observations were 0 mm
                all_zero_fit = (n_valid >= 3) & (n_pos == 0)
                h_cdf = np.where(
                    all_zero_fit[None, ...],
                    np.where(all_m <= 0.0, 0.5, 1.0 - 1e-4),
                    h_cdf,
                )

                usable = valid_fit[None, ...] | all_zero_fit[None, ...]
                h_clipped = np.clip(h_cdf, 1e-5, 1.0 - 1e-5)
                spi_m = special.ndtri(h_clipped)
                spi_m = np.where(np.isfinite(all_m) & usable, spi_m, np.nan)

                spi_arr[m_all_idx] = spi_m.astype(np.float32)

        result = xr.DataArray(
            spi_arr,
            dims=da.dims,
            coords=da.coords,
            name=f"{da.name or 'variable'}_{StandardPrecipitationIndex.name}",
            attrs={
                "long_name": "Monthly Standardized Precipitation Index (SPI-1)",
                "units": "1",
                "distribution": "Two-parameter Gamma with zero-precipitation probability",
                "climatology": "Calendar-month pixel-wise Gamma parameters",
            },
        )
        return result

    def fit(
        self,
        variable: str = "chirps",
        rolling_window: int = 3,
        reference_period: Optional[Tuple[str, str]] = None,
    ) -> None:
        """
        Calculate monthly SPI and optional trailing rolling mean of SPI.
        """
        if not isinstance(rolling_window, int) or isinstance(rolling_window, bool):
            raise TypeError("rolling_window must be an integer.")

        if rolling_window < 1:
            raise ValueError("rolling_window must be greater than or equal to 1.")

        if variable not in self.ds.data_vars:
            raise ValueError(
                f"Variable '{variable}' not found. "
                f"Available variables: {list(self.ds.data_vars)}"
            )

        print(f"Fitting {variable} Standardized Precipitation Index (SPI)")

        da = self.ds[variable]

        if reference_period is not None:
            if len(reference_period) != 2:
                raise ValueError(
                    "reference_period must contain a start and end date."
                )
            start, end = reference_period
            reference = da.sel(time=slice(start, end))
            if reference.sizes["time"] == 0:
                raise ValueError("Reference period contains no observations.")
        else:
            reference = da

        spi_1m = self.standardized_precipitation_index(
            da,
            reference=reference,
        )
        spi_1m.name = f"{variable}_{self.name}"

        output = {spi_1m.name: spi_1m}

        if rolling_window > 1:
            rolling_spi = self.rolling_mean(
                spi_1m,
                rolling_window,
            )
            rolling_name = f"{variable}_{self.name}_{rolling_window}"
            rolling_spi = rolling_spi.rename(rolling_name)
            rolling_spi.attrs = spi_1m.attrs.copy()
            rolling_spi.attrs.update({
                "long_name": f"{rolling_window}-month rolling Standardized Precipitation Index",
                "rolling_window": rolling_window,
                "rolling_alignment": "trailing",
            })
            output[rolling_name] = rolling_spi

        self.index = xr.Dataset(output)
        print(f"Fitted {variable} SPI and stored at `obj.index`")