"""
Contains utilities for single-dot fss curve analysis
Note: requires polarization series analysis data to exist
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

DEF_RENAME_MAP = {'phi':'hwp_angle', 'wavelength':'lbd'}

def load_fss_data(
    path: Path, 
    ext_filter: Optional[list] = None,
    pump: str = 'laser',
    file_pattern: str = '*polarization_series_fits*',
    rename_map: dict = DEF_RENAME_MAP,
) -> Optional[pd.DataFrame]:
    """ Wrapper for loading polarization series fit results as the `data` for fss analysis"""
    df = load_analysis_result(path, file_pattern=file_pattern, ext_filter=ext_filter, rename_map=rename_map)
    if pump is not None:
        df = df[df['pump'] == pump.lower()]
    return df

def fit_fss_data(
    df: pd.DataFrame,
    model_spec: str = 'sine+linear',
    peaks: list[int] = None,
    weighting: Literal['none', 'signal', 'inverse-variance'] = 'none',
) -> pd.DataFrame:
    """
    Detects all peaks and fits requested number of peaks in the polarization series with the given model
    """
    def pre_filter(df_group):
        # df_group = df_group.dropna().reset_index(drop=True)
        return df_group.copy()

    # introduce polarization angle (2*phi) to use
    df['polarization_angle'] = df['hwp_angle']*2
    fit_df, model_results = fit_series_analysis(
        df = df,
        x_col = 'polarization_angle',
        y_col = 'peak1_center',
        yerr_col = 'peak1_center_stderr',
        peak_col = 'detected_peak',
        model_spec = model_spec,
        peaks = peaks,
        pre_filter = None,#pre_filter,
        weighting = weighting
    )

    # add in calculated FSS
    fit_df = calc_fss(fss_fits_df=fit_df, peak_fits_df=df, model_results=model_results)
    return fit_df

def plot_fss_curve(
    data_df,
    fits_df = None,
    ax = None,
    peaks = None,
    ls = 'none',
    capsize = 2,
    alpha = 1,
    cmap = 'cool',
    units = 'nm',
    remove_baseline: bool = True
):
    from ..spectroscopy_utils import wavelength_to_energy
    # a helper to remove linear component from data + fit for FSS plotting
    def data_transform(peak_df, x, y, yerr=None, fit_params=None, model_spec=None):
        """
        Baseline removal and unit conversion
        """
        from ..fitting_utils import eval_model
        if fit_params is not None:
            try:
                fit = eval_model(x, param_dict=fit_params, model_spec=model_spec, return_components=True)
                baseline = fit['back_']
            except:
                baseline = np.array(np.mean(y))
        else:
            baseline = np.array(np.mean(y))

        # handle wavelength units
        if units in ['nm', 'pm']:
            y = y-baseline if remove_baseline else y
            if units=='nm':
                return x, y, yerr
            elif units=='pm':
                if yerr is not None:
                    return x, y*1e3, yerr*1e3
                else:
                    return x, y*1e3, yerr

        # otherwise handle in energy units
        elif 'eV' in units:
            baseline = wavelength_to_energy(baseline)#*1e6
            if yerr is not None:
                yerr = np.abs(wavelength_to_energy(y+yerr) - wavelength_to_energy(y-yerr))#*1e6
            y = wavelength_to_energy(y)#*1e6
            if units == 'ueV':
                y = y*1e6
                yerr = yerr*1e6 if yerr is not None else None
                baseline = baseline*1e6
            y = y-baseline if remove_baseline else y
            return x, y, yerr
        
        else:
            raise NotImplementedError(f"Units `{units}` not implmented.")


    fig, ax = plot_series_analysis(
        peak_fits_df = data_df,
        analysis_fits_df = fits_df,
        x_col = 'polarization_angle',
        y_col = 'peak1_center',
        yerr_col = 'peak1_center_stderr',
        data_transform = data_transform,
        peaks = peaks,
        ax = ax,
        ls = ls,
        capsize = capsize,
        alpha = alpha,
        cmap = cmap,
    )
    if fig is not None:
        unit_label = r'$\mu eV$' if units=='ueV' else 'meV' if units=='meV' else 'eV' if units=='eV' else 'nm' if units=='nm' else "pm" if units=='pm' else ''
        ylabel = f'Peak shift ({unit_label})'
        ax.set_xlabel(r'Polarization angle (Deg)', fontsize=DEFAULT_FONTS['labels'])
        ax.set_ylabel(ylabel, fontsize=DEFAULT_FONTS['labels'])
        ax.tick_params(axis='both', labelsize=DEFAULT_FONTS['xticks'])
        ax.set_xlim(np.min(data_df['polarization_angle']), np.max(data_df['polarization_angle']))
    return (fig, ax)

def analyze_fss(
    path: Path = None,
    base_dir: Union[str, Path] = None,
    data_df: Optional[pd.DataFrame] = None,
    pump: str = 'laser',
    make_plot: bool = True,
    fit_kwargs: Optional[dict] = None,
    plot_kwargs: Optional[dict] = None,
    rename_map: Optional[dict] = DEF_RENAME_MAP,
    ax = None
) -> Tuple[pd.DataFrame, Figure, Axes]:
    """
    High-level wrapper for a specific quantum dot: loads polarization series fit results and fits area vs. polarization data with given model
    """
    if data_df is None:
        data_df = load_fss_data(path=path, rename_map=rename_map, pump=pump)
    else:
        data_df = data_df.rename(columns=rename_map)
        
    fits_df = fit_fss_data(
        df = data_df,
        **fit_kwargs if fit_kwargs else {}
    )
    if make_plot:
        fig, ax = plot_fss_curve(
            data_df = data_df,
            fits_df = fits_df,
            ax = ax,
            **plot_kwargs if plot_kwargs else {}
        )
    else:
        fig, ax = None, None
    # add metadata and derived FSS values to output dataframe
    # fits_df = add_metadata_to_df(df=fits_df, path=path, base_dir=base_dir)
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

def calc_fss(
    fss_fits_df: pd.DataFrame,
    peak_fits_df: pd.DataFrame,
    model_results: dict
):
    """ Calculates FSS and uncertainty for fitted peaks """
    fss_keys = ['fss_pm', 'fss_uev', 'fss_relerr']
    if fss_fits_df is None or fss_fits_df.empty or peak_fits_df is None or peak_fits_df.empty:
        return {key: np.nan for key in fss_keys}
    # physical constants
    hc_eVnm = 1239.841984
    eV_to_ueV = 1e6
    # extract data
    hwp_angles = peak_fits_df['hwp_angle'].values
    pol_angles = 2 * hwp_angles
    theta_bar = np.mean(pol_angles)
    for peak_idx, group in fss_fits_df.groupby('detected_peak'):
        model_spec = group.model_spec.item()
        model_result = model_results[peak_idx]

        # if invalid fits, just assign NaN
        if model_result is None:
            fss_fits_df.loc[group.index, ['fss_pm','fss_uev','fss_relerr']] = np.nan
            continue

        # extract params from linear/constant baseline
        try:
            A = model_result.params['amplitude'].value
            if 'linear' in model_spec:
                lam0 = model_result.params['back_intercept'].value
                m = model_result.params['back_slope'].value
            else:
                lam0 = model_result.params['back_c'].value
                m = 0
        except KeyError as e:
            raise KeyError(f"Expected parameter missing in fit_result: {e}")
       
        lam_ref = lam0 + m * theta_bar
        den = lam_ref**2 - A**2
        if den <= 0:
            fss_fits_df.loc[group.index, ['fss_pm','fss_uev','fss_relerr']] = np.nan
            continue
        # compute partial derivatives
        dE_dA = 2 * hc_eVnm * (lam_ref**2 + A**2) / den**2
        dE_dlamref = -4 * hc_eVnm * (A * lam_ref) / den**2
        # map to individual parameters
        dE_dlam0 = dE_dlamref * 1.0
        dE_dm = dE_dlamref * theta_bar
        varnames = list(model_result.var_names)
        idx = {n: i for i, n in enumerate(varnames)}
        J = np.zeros(len(varnames), dtype=float)
        if 'amplitude' in idx:
            J[idx['amplitude']] = dE_dA
        if 'back_intercept' in idx:
            J[idx['back_intercept']] = dE_dlam0
        if 'back_slope' in idx:
            J[idx['back_slope']] = dE_dm

        # propogate using covariance
        cov = model_result.covar
        if cov is None:
            sigmaE = np.nan
        else:
            varE = float(J @ cov @ J)
            varE = max(varE, 0.0)
            sigmaE = np.sqrt(varE)
        # convert to desired outputs
        fss_pm = (2.0*A) * 1e3
        fss_eV = hc_eVnm * (2.0 * A) / den
        fss_ueV = fss_eV * eV_to_ueV
        sigma_ueV = sigmaE * eV_to_ueV
        fss_relerr = sigma_ueV / fss_ueV if fss_ueV != 0 and ~np.isnan(fss_ueV) else np.nan
        fss_fits_df.loc[group.index, 'fss_pm'] = fss_pm
        fss_fits_df.loc[group.index, 'fss_uev'] = fss_ueV
        fss_fits_df.loc[group.index, 'fss_relerr'] = fss_relerr
    return fss_fits_df