import pandas as pd
import numpy as np
from lmfit.model import ModelResult
from typing import List, Optional, Sequence

from QEPKit.fitting_utils import fit_model, build_param_dict


def fit_peak_in_series(
        spectra_df_list: Sequence[pd.DataFrame],
        model_spec: str = 'gaussian+constant',
        peak_trajectory: Optional[float] = 0.0,
        roi_size: int = 20
) -> List[Optional[ModelResult]]:
    """
    Fit a spectral peak across a series of spectra using the specified lmfit model.
    Args:
        spectra_df_list (Sequence[pd.DataFrame]):
            List or sequence of pandas DataFrames, each containing `.lbd` and `.counts` columns.
        model_spec (str):
            specification for lmfit model to use for fitting (e.g., 'gaussian+constant').
        peak_wvl (float):
            Target peak wavelength (in the same units as `.lbd`), used to center the ROI for fitting.
        roi_size (int, optional):
            Number of points around the identified peak index to include in the ROI. Must be an integer > 1.
    Returns:
        List[Optional[ModelResult]]:
            List of fit results containing either an lmfit.ModelResult object or None if the fit was skipped or failed.
    """
    # initial input validation
    if spectra_df_list is None or len(spectra_df_list)==0:
        raise ValueError(f"No data in `spectra_df_list`")
    if isinstance(roi_size, int) and roi_size <= 1 or not isinstance(roi_size, int):
        raise ValueError(f"Invalid `roi_size` must be an integer > 1, got `{roi_size}`")

    # iterate over each spectrum and fit the given model to specified peak
    fit_results = []
    for df, peak_wvl in zip(spectra_df_list, peak_trajectory):
        wvl = df.lbd.values
        counts = df.counts.values
        # if invalid peak wavelength, no fit results so record None and continue
        if np.isnan(peak_wvl):
            fit_results.append(None)
            continue
        else:
            peak_idx = np.argmin(np.abs(wvl-peak_wvl))

        # if peak too close to edge, we skip the fit
        if peak_idx-roi_size//2 <= 0 or peak_idx+roi_size//2 >= len(wvl):
            fit_results.append(None)
            continue
        wvl_roi = wvl[peak_idx-roi_size//2:peak_idx+roi_size//2]
        counts_roi = counts[peak_idx-roi_size//2:peak_idx+roi_size//2]
        try:
            result = fit_model(x=wvl_roi, y=counts_roi, model_spec=model_spec, weights=None)
            fit_results.append(result)
        except (TypeError, ValueError, RuntimeError) as e:
            fit_results.append(None)
            continue
    return fit_results    


# def evaluate_power_series_fits(fit_results_list, x, return_components=False):
#     func_name = inspect.currentframe().f_code.co_name
#     if not fit_results_list:
#         logger.warning(f"<{func_name}> Skipping evaluation: no fit results")
#         return []
    
#     results = []
#     for fit in fit_results_list:
#         if fit is None:
#             results.append(None)
#         else:
#             if return_components:
#                 ydata = fit.eval_components(x=x)
#             else:
#                 ydata = fit.eval(x=x)
#             results.append(ydata)
#     return results
