import numpy as np
import pandas as pd
from pathlib import Path
# from matplotlib import cm
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from typing import Optional, Union, Tuple

from ..defaults import DEFAULT_FONTS
from ..io_utils import load_series
from ..fitting_utils import fit_series_peaks, add_metadata_to_df
from ..plotting_utils import add_continuous_colorbar, plot_series_heatmap, heatmap_arrays_from_df

DEF_RENAME_MAP = {'voltage_V':'voltage', 'wavelength':'lbd'}

def load_voltage_series_data(
    path: Path,
    pump: str = 'laser',
    rename_map: Optional[dict] = DEF_RENAME_MAP,
    ext_filter: Optional[list] = None
) -> pd.DataFrame:
    """ Loads raw voltage series spectra for a specific quantum dot"""
    df = load_series(path, subdir='voltage_series', ext_filter=ext_filter, rename_map=rename_map)
    # optionally select only certain pump type (laser or LED)
    if pump is not None:
        df = df[df['pump'] == pump.lower()]
    return df

def fit_voltage_series_peaks(
    df: pd.DataFrame,
    model_spec: str = 'gaussian+constant',
    detect_kwargs: Optional[dict] = None,
    roi_size = 50,
    n_peaks = 1,
) -> pd.DataFrame:
    """
    Detects all peaks and fits requested number of peaks in the voltage series with the given model
    """
    fit_df = fit_series_peaks(
        df = df,
        n_peaks = n_peaks,
        detect_kwargs = detect_kwargs,
        model_spec = model_spec,
        roi_size = roi_size,
        group_col = 'voltage'
    )
    return fit_df

def plot_voltage_series(
    data_df: pd.DataFrame,
    fit_results_df: pd.DataFrame = None,
    ax = None,
    cmap = 'viridis',
    slice_voltage = None,   
    slice_color = 'white',
    slice_alpha = 1,
    cbar = True,
    annotate = True,
    normalization = 'global',
    units = 'nm'
) -> Tuple[Figure, Axes]:
    from ..spectroscopy_utils import wavelength_to_energy
    try:
        X, voltages, counts = heatmap_arrays_from_df(data_df, x_col='lbd', y_col='voltage', z_col='counts', normalization=normalization, units=units)
    except Exception as e:
        return None, None
    
    fig, ax = plot_series_heatmap(
        X = X,
        Y = voltages,
        Z = counts,
        ax = ax,
        cmap = cmap,
    )
    # skip formatting if no plot
    if fig is None:
        return None, None

    if slice_voltage is not None:
        ax2 = ax.twinx()
        idx = np.argmin(np.abs(np.array(voltages)-slice_voltage))
        ax.axhline(y=voltages[idx], ls='--', color=slice_color, alpha=slice_alpha, lw=1)
        ax2.plot(X, counts[idx]/np.max(counts[idx]), color=slice_color, lw=1, alpha=slice_alpha)
        ax2.set_ylim(0,4)
        ax2.axis('off')
        if fit_results_df is not None:
            fit_results_df = fit_results_df.dropna(subset=['peak1_center'])
            if not fit_results_df.empty:
                # return fig, ax
                # peak_wvls = []
                peak_wvls = [df.peak1_center.values.mean() for _, df in fit_results_df.groupby('detected_peak')]
                # print(peak_wvls)
                peak_centers = peak_wvls if units=='nm' else wavelength_to_energy(peak_wvls)
                # peak_cmap = cm.get_cmap('cool')
                peak_cmap = mpl.colormaps['cool']
                peak_colors = peak_cmap(np.linspace(0, 1.0, len(peak_centers)))
                if annotate:
                    for j, peak_center in enumerate(peak_centers):
                        peak_idx = np.argmin(np.abs(X-peak_center))
                        peak_cts = np.max(counts[idx][peak_idx-3:peak_idx+3])
                        ax2.plot(X[peak_idx], peak_cts/np.max(counts[idx]), c=peak_colors[j], ls='none', marker='x')
    # if cbar:
            # for _, df_peak in fit_results_df.groupby('detected_peak'):
            #     # vals = df_peak[df_peak.voltage==voltages[idx]].peak1_center.values
            #     vals = df_peak.peak1_center.values
            #     vals = vals[~np.isnan(vals)]
            #     if len(vals)>0:
            #         # peak_wvls.append(vals[0])
            #         peak_wvls.append(np.mean(vals))
            #     else:
            #         peak_wvls.append(np.nan)

            # # peak_wvls = [df[df.voltage==voltages[idx]].peak1_center.values[0] for _, df in fit_results_df.groupby('detected_peak')]
            # peak_centers = peak_wvls if units=='nm' else wavelength_to_energy(peak_wvls)
            # peak_cmap = cm.get_cmap('cool')
            # peak_colors = peak_cmap(np.linspace(0, 1.0, len(peak_centers)))
            # # peak_centers = peak_centers[~np.isnan(peak_centers)]
            # # peak_center = np.mean(peak_centers)
            # for j, peak_center in enumerate(peak_centers):
            #     if np.isnan(peak_center):
            #         continue
            #     peak_idx = np.argmin(np.abs(X-peak_center))
            #     peak_cts = np.max(counts[idx][peak_idx-3:peak_idx+3])
            #     ax2.plot(X[peak_idx], peak_cts/np.max(counts[idx]), c=peak_colors[j], ls='none', marker='x')
    if cbar:
        fig, cbar = add_continuous_colorbar(fig, cmap=cmap, vmin=np.min(counts), vmax=np.max(counts), location='right')
        cbar.set_label('Normalized counts', fontsize=DEFAULT_FONTS['labels'])
        cbar.ax.tick_params(labelsize=DEFAULT_FONTS['yticks'])

    # final axis formatting
    xlabel = "Wavelength (nm)" if units=='nm' else "Energy (eV)"
    ax.set_xlabel(xlabel, fontsize=DEFAULT_FONTS['labels'])
    ax.set_ylabel(r'Voltage (V)', fontsize=DEFAULT_FONTS['labels'])
    ax.set_yscale('linear')
    ax.set_ylim(np.min(voltages), np.max(voltages))
    ax.tick_params(axis='both', labelsize=DEFAULT_FONTS['xticks'])
    return (fig, ax)

def analyze_voltage_series(
    path: Path,
    base_dir: Union[str, Path],
    pump: str = 'laser',
    make_plot: bool = True,
    plot_kwargs: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    rename_map: Optional[dict] = DEF_RENAME_MAP,
    ax = None
) -> Tuple[pd.DataFrame, Optional[Tuple[Figure, Axes]]]:
    """
    High-level wrapper for a specific quantum dot: loads voltage series, detects common peaks, and fits specified peaks with given model
    Returns:
        pd.DataFrame of voltage series fit results, fig/ax with plotted data
    """
    # load data
    data_df = load_voltage_series_data(path=path, pump=pump, rename_map=rename_map)

    # fit peaks
    fits_df = fit_voltage_series_peaks(
        df = data_df,
        **fit_kwargs if fit_kwargs else {}
    )
    # add metadata (dot_id, field, grid, dataset) to the dataframe for downstream analysis
    fits_df  = add_metadata_to_df(fits_df, path=path, base_dir=base_dir)

    # optionally plot
    if make_plot:
        fig, ax = plot_voltage_series(
            data_df = data_df,
            fit_results_df = fits_df,
            ax = ax,
            **plot_kwargs if plot_kwargs else {}
        )
    else:
        fig, ax = None, None

    return fits_df, fig, ax