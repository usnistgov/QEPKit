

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
from ..io_utils import load_analysis_result, load_series
from ..fitting_utils import fit_series_analysis, add_metadata_to_df
from ..plotting_utils import plot_series_analysis

DEF_RENAME_MAP = {'wavelength':'lbd'}

def load_stark_tuning_data(
    path: Path, 
    ext_filter: Optional[list] = None,
    pump: str = 'laser',
    file_pattern: str = '*voltage_series_fits*'
) -> Optional[pd.DataFrame]:
    """ Wrapper for loading power series fit results as the `data` for saturation analysis"""
    df = load_analysis_result(path, file_pattern=file_pattern, ext_filter=ext_filter)
    # df = load_series(path, subdir='voltage_series', ext_filter=ext_filter)
    if pump is not None:
        df = df[df['pump'] == pump.lower()]
    return df

def calc_detuning(df):
    # from ..spectroscopy_utils import wavelength_to_energy
    v_cutoff = 0.0
    for peak_idx, group in df.groupby('detected_peak'):
        group = group.sort_values('voltage')
        lam = group.peak1_center.values
        sigma_lam = group.peak1_center_stderr.values
        rel_errors = sigma_lam / lam
        voltages = group.voltage.values

        # apply some mask to consider only "good" fits
        mask = (rel_errors<1e-4) & (group.peak1_fwhm.values > 0.04) & (group.voltage.values>v_cutoff) & (~np.isnan(lam))#spike_mask
        # mask = ~np.isnan(lam)
        if all(~mask):
            df[['voltage_shifted', 'detuning', 'detuning_stderr', 'voltage_ref']] = np.nan
            continue

        # reference peak (unshifted peak)
        ref_idx = np.argmax(lam[mask])
        ref_lam = lam[mask][ref_idx]
        sigma_ref_lam = sigma_lam[mask][ref_idx]
        V_ref = voltages[mask][ref_idx]

        # calculate detunings and uncertainties
        detuning = lam[mask] - ref_lam
        detuning_stderr = np.sqrt(sigma_lam[mask]**2+sigma_ref_lam**2)
        voltages_shifted = np.full_like(voltages, np.nan, dtype=float)

        # if len(detuning) > 1:
        #     # another mask to help ignore erroneous "jumps" in detuning from peak latching
        #     diff = np.diff(detuning)
        #     jump_thresh = 0.1
        #     jump_mask = np.concatenate([[False], np.abs(diff)>jump_thresh])
        #     detuning[jump_mask] = np.nan
        #     detuning_stderr[jump_mask] = np.nan

        # mask = mask & jump_mask
        # voltages = voltages[mask]
        voltages_shifted[mask] = voltages[mask]- V_ref

        # add to dataframe for fitting/plotting
        valid_idx = group.index[mask]
        df.loc[valid_idx, 'reference_wvl'] = ref_lam
        df.loc[valid_idx, 'detuning'] = detuning
        df.loc[valid_idx, 'detuning_stderr'] = detuning_stderr
        df.loc[valid_idx, 'voltage_ref'] = V_ref          # reference voltage for this peak
        # assign NaN to all rows first
        df.loc[valid_idx, 'voltage_shifted'] = voltages[mask] - V_ref
        # df.loc[group.index, 'voltage_shifted'] = voltages_shifted
    return df

def fit_stark_tuning_data(
    df: pd.DataFrame,
    model_spec: str = 'quadratic',
    peaks: list[int] = None,
    weighting: Literal['none', 'signal', 'inverse-variance'] = 'none'
) -> pd.DataFrame:
    """
    Detects all peaks and fits requested number of peaks in the power series with the given model
    """
    fit_df = calc_detuning(df = df)
    # always fits in nm-voltage space
    fit_df, model_results = fit_series_analysis(
        df = fit_df,
        x_col = 'voltage',
        y_col = 'detuning',
        yerr_col = 'detuning_stderr',
        peak_col = 'detected_peak',
        model_spec = model_spec,
        peaks = peaks,
        pre_filter = None,#preprocess,#pre_filter,
        weighting = weighting
    )
    return fit_df

def plot_stark_tuning_curve(
    data_df,
    fits_df = None,
    ax = None,
    peaks = None,
    ls = 'none',
    capsize = 2,
    alpha = 1,
    cmap = 'cool',
    units = 'nm'
):
    # unit conversion
    def data_transform(peak_df, x, y, yerr, fit_params=None, model_spec=None):
    # def data_transform(x, y, yerr=None, units=units, fit_params=None, model_spec=None):
        from ..spectroscopy_utils import wavelength_to_energy
        hc = 1.239841984e3
        # if already nm, don't do anything
        if units=='nm':
            return x, y, yerr
        
        if peak_df.dropna().empty:
            return x,y,yerr
        
        # using reference index, can convert nm-detuning to energy
        ref_lam = peak_df.dropna().iloc[0].reference_wvl
        ref_lam_stderr = peak_df[peak_df.reference_wvl==ref_lam].iloc[0].peak1_center_stderr.item()   

        # absolute wavelengths
        lam = ref_lam+y
        y_E = wavelength_to_energy(lam) - wavelength_to_energy([ref_lam])

        # uncertainty unit conversion
        if yerr is not None:
            sigma_E = (hc/lam**2)*yerr
            sigma_E_ref = (hc/ref_lam**2) * ref_lam_stderr
            yerr_E = np.sqrt(sigma_E**2+sigma_E_ref**2)
        else:
            yerr_E = None

        # scaling
        if units == 'meV':
            y_E *= 1e3
            yerr_E = yerr_E * 1e3 if yerr_E is not None else None
        elif units == 'ueV':
            y_E *= 1e6
            yerr_E = yerr_E * 1e6 if yerr_E is not None else None
        return x, y_E, yerr_E

    data_df = calc_detuning(data_df)
    fig, ax = plot_series_analysis(
        peak_fits_df = data_df,
        analysis_fits_df = fits_df,
        x_col = 'voltage',
        y_col = 'detuning',
        yerr_col = 'detuning_stderr',
        data_transform = data_transform,
        peaks = peaks,
        ax = ax,
        ls = ls,
        capsize = capsize,
        alpha = alpha,
        cmap = cmap
    )
    unit_label = r'$\mu eV$' if units=='ueV' else 'meV' if units=='meV' else 'eV' if units=='eV' else 'nm' if units=='nm' else ""
    ylabel = f'Stark Shift ({unit_label})'
    if fig is not None:
        ax.set_xlabel(r'Bias Voltage (V)', fontsize=DEFAULT_FONTS['labels'])
        ax.set_ylabel(ylabel, fontsize=DEFAULT_FONTS['labels'])
        ax.tick_params(axis='both', labelsize=DEFAULT_FONTS['xticks'])
        # ax.set_xlim(np.min(data_df.voltage), np.max(data_df.voltage))
        # ax.set_ylim(np.min(data_df.detuning), np.max(data_df.detuning))
    return (fig, ax)

def analyze_stark_tuning(
    path: Path = None,
    base_dir: Union[str, Path] = None,
    data_df: Optional[pd.DataFrame] = None,
    make_plot: bool = True,
    pump: str = 'laser',
    fit_kwargs: dict = None,
    plot_kwargs: dict = None,
    rename_map: Optional[dict] = DEF_RENAME_MAP,
    ax = None
):
    if data_df is None:
        data_df = load_stark_tuning_data(path=path, pump=pump)
    else:
        data_df = data_df.rename(columns=rename_map) 

    fits_df = fit_stark_tuning_data(
        df = data_df,
        **fit_kwargs if fit_kwargs else {}
    )
    if make_plot:
        fig, ax = plot_stark_tuning_curve(
            data_df = data_df,
            fits_df = fits_df,
            ax = ax,
            **plot_kwargs if plot_kwargs else {}
        )
    else:
        fig, ax = None, None

    if path is None or base_dir is None:
        row = data_df.iloc[0]
        # add metadata from data_df
        fits_df['relative_path'] = row.relative_path
        fits_df['dot_id'] = row.dot_id
        fits_df['bpf'] = row.bpf
        fits_df['field'] = row.field
        fits_df['grid'] = row.grid
        fits_df['dataset'] = row.dataset
    else:
        fits_df = add_metadata_to_df(fits_df, path=path, base_dir=base_dir)
    return (fits_df, fig, ax)



