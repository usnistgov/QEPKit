"""
Shared fitting utilities. This module contains universal functions and model generators
Intended for use across spectroscopy, localization, and further polarization/power analysis
"""

from .utils import (
    get_expected_param_names,
    fit_result_to_dict,
    is_covariance_bad,
    fit_dicts_to_df,
    df_params_to_numpy,
    delta_method_lmfit,
    fit_series_peaks,
    fit_series_analysis,
    add_metadata_to_df,
    fit_result_to_dict
)

from .fitting import fit_model, eval_model, make_params_from_dict, build_param_dict
from .models import make_model, gaussian2d_with_offset

__all__ = [
    # fitting
    "make_model",
    "make_params_from_dict",
    "fit_model",
    "eval_model",
    "build_param_dict",
    "get_expected_param_names",
    "fit_result_to_dict",
    "fit_dicts_to_df",
    "is_covariance_bad",
    "gaussian2d_with_offset",
    "df_params_to_numpy",
    "delta_method_lmfit",
    "fit_series_peaks",
    "fit_series_analysis",
    "add_metadata_to_df",
    "fit_result_to_dict"
]

