"""
Contains utilities for single-dot saturation curve analysis
Note: requires power series analysis data to exist
"""
import numpy as np
import pandas as pd
from pathlib import Path
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from typing import Optional, Union, Tuple, Literal

from ..defaults import DEFAULT_FONTS
from ..io_utils import load_analysis_result
from ..fitting_utils import fit_series_analysis, add_metadata_to_df
from ..plotting_utils import plot_series_analysis

def load_saturation_data(
    path: Path, 
    ext_filter: Optional[list] = None,
    pump: str = None
) -> Optional[pd.DataFrame]:
    """ Wrapper for loading power series fit results as the `data` for saturation analysis"""
    df = load_analysis_result(path, file_pattern='*power_series_fits*', ext_filter=ext_filter)
    if pump is not None:
        df = df[df['pump'] == pump.lower()]
    return df

def fit_saturation_data(
    df: pd.DataFrame,
    model_spec: str = 'saturation',
    peaks: list[int] = None,
    weighting: Literal['none', 'signal', 'inverse-variance'] = 'none'
) -> pd.DataFrame:
    """
    Detects all peaks and fits requested number of peaks in the power series with the given model
    """
    def pre_filter(df_group):
        df_group = df_group.sort_values('power')
        # mask to ignore spurious jumps (likely cosmic rays or peak latching)
        areas = df_group['peak1_area'].values
        powers = df_group['power'].values
        # areas = np.asarray(areas)
        # median = np.median(areas)
        # mad = np.median(np.abs(areas - median))
        # factor = 3
        # thresh = median + factor * mad
        # mask = areas < thresh
        # df_group = df_group.iloc[mask]
        if model_spec == 'linear' or model_spec=='proportional':
            areas = np.log10(areas)
            powers = np.log10(powers)
            n=10
            df_group = df_group.iloc[0:n]

        # if regular saturation or power-law, ignore any quenched datapoints
        elif model_spec == 'power_law':
            # only take first N datapoints?
            # n = 10
            # df_group = df_group.iloc[0:n]

            areas = df_group['peak1_area'].values
            imax = np.argmax(areas)

            df_group = df_group.iloc[:imax + 1].copy()

            # If there are more than 6 points, drop the first 2
            if len(df_group) > 6:
                df_group = df_group.iloc[2:].copy()
            elif len(df_group) > 8:
                df_group = df_group.iloc[3:].copy()

            # Make sure at least 4 points remain
            if len(df_group) < 4:
                df_group = df_group.iloc[:4]

        elif model_spec == 'linearized_power_law':
            areas = df_group['peak1_area'].values
            imax = np.argmax(areas)

            # Cut off data past maximum intensity (saturation peak)
            df_group = df_group.iloc[:imax + 1].copy()

            # Fixed logic: Check for larger dataset lengths FIRST
            # df_group.iloc[2:] drops 2 points (indices 0, 1), not 3
            if len(df_group) > 8:
                df_group = df_group.iloc[2:].copy()
            elif len(df_group) > 6:
                df_group = df_group.iloc[1:].copy()

            # Ensure at least 3 points remain for a 3-parameter fit
            if len(df_group) < 3:
                df_group = df_group.iloc[:3].copy()

        elif model_spec=='saturation':
            areas = df_group['peak1_area'].values
            powers = df_group['power'].values
            imax = np.argmax(areas)
            area_max = areas[imax]
            thresh = 0.95   # was 0.95
            drop_indices = np.where(areas[imax:] <= thresh*area_max)[0]
            if drop_indices.size>0:
                idx_cutoff = imax + drop_indices[0]
            else:
                idx_cutoff = len(areas)
            if idx_cutoff <= 2:
                idx_cutoff += 1
            df_group = df_group.iloc[:max(idx_cutoff,2)]
        return df_group.copy()

    fit_df, model_results = fit_series_analysis(
        df = df,
        x_col = 'power',
        y_col = 'peak1_area',
        yerr_col = 'peak1_area_stderr',
        peak_col = 'detected_peak',
        model_spec = model_spec,
        peaks = peaks,
        pre_filter = pre_filter,
        weighting = weighting
    )
    return fit_df

def plot_saturation_curve(
    data_df,
    fits_df = None,
    ax = None,
    peaks = None,
    ls = 'none',
    capsize = 2,
    alpha = 1,
    cmap = 'cool',
    xscale = 'linear',
    yscale = 'linear'
):
    fig, ax = plot_series_analysis(
        peak_fits_df = data_df,
        analysis_fits_df = fits_df,
        x_col = 'power',
        y_col = 'peak1_area',
        yerr_col = 'peak1_area_stderr',
        peaks = peaks,
        ax = ax,
        ls = ls,
        capsize = capsize,
        alpha = alpha,
        cmap = cmap
    )
    if ax is not None:
        ax.set_xscale(xscale)  # Apply the scales
        ax.set_yscale(yscale)
        ax.set_xlabel(r'Pump power ($\mathrm{\mu W}$)', fontsize=DEFAULT_FONTS['labels'])
        ax.set_ylabel("Integrated PL intensity (a.u.)", fontsize=DEFAULT_FONTS['labels'])
        ax.tick_params(axis='both', labelsize=DEFAULT_FONTS['xticks'])
    return (fig, ax)

def analyze_saturation(
    path: Path = None,
    base_dir: Union[str, Path] = None,
    data_df: Optional[pd.DataFrame] = None,
    make_plot: bool = True,
    pump: str = 'laser',
    fit_kwargs: Optional[dict] = None,
    plot_kwargs: Optional[dict] = None,
    ax = None
) -> Tuple[pd.DataFrame, Figure, Axes]:
    """
    High-level wrapper for a specific quantum dot: loads power series fit results and fits area vs. power data with given model
    """
    if data_df is None:
        data_df = load_saturation_data(path=path, pump=pump)

    # Ensure data is strictly sorted by power for both fitting and plotting routines
    if 'power' in data_df.columns:
        data_df = data_df.sort_values('power').reset_index(drop=True)
    
    fits_df = fit_saturation_data(
        df = data_df,
        **fit_kwargs if fit_kwargs else {}
    )
    if make_plot:
        fig, ax = plot_saturation_curve(
            data_df = data_df,
            fits_df = fits_df,
            ax = ax,
            **plot_kwargs if plot_kwargs else {}
        )
    else:
        fig, ax = None, None
    
    # we should already have metadata in power series fits df...
    if path is None or base_dir is None:
        row = data_df.iloc[0]
        # add metadata from data_df
        fits_df['relative_path'] = row.relative_path
        fits_df['dot_id'] = row.dot_id
        fits_df['image_filter'] = row.image_filter
        fits_df['field'] = row.field
        fits_df['grid'] = row.grid
        fits_df['dataset'] = row.dataset
    else:
        fits_df = add_metadata_to_df(fits_df, path=path, base_dir=base_dir)
    return (fits_df, fig, ax)



