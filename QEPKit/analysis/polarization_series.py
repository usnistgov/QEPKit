"""
Contains utilities for single-dot polarization series analysis:
    raw data loading, peak fitting, and plotting
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Union, Tuple

# from matplotlib import cm
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from mpl_toolkits.axes_grid1.inset_locator import inset_axes#,mark_inset
from matplotlib.ticker import MaxNLocator

from ..defaults import DEFAULT_FONTS
from ..io_utils import load_series
from ..fitting_utils import fit_series_peaks, add_metadata_to_df
from ..plotting_utils import add_continuous_colorbar, plot_series_heatmap, heatmap_arrays_from_df
from ..spectroscopy_utils import wavelength_to_energy

RENAME_MAP = {'hwp_angle': 'phi', 'theta':'phi', 'wavelength':'lbd'}

def load_polarization_series_data(
    path: Path,
    pump: str = 'laser',
    rename_map: Optional[dict] = RENAME_MAP,
    ext_filter: Optional[list] = None
) -> pd.DataFrame:
    """ Loads raw polarization series spectra for a specific quantum dot"""
    df = load_series(path, subdir='polarization_series', ext_filter=ext_filter, rename_map=rename_map)
    # optionally select only certain pump type (laser or LED)
    if pump is not None:
        df = df[df['pump'] == pump.lower()]
    return df

def fit_polarization_series_peaks(
    df: pd.DataFrame,
    model_spec: str = 'gaussian+constant',
    detect_kwargs: Optional[dict] = None,
    roi_size = 50,
    n_peaks = 1,
) -> pd.DataFrame:
    """
    Detects all peaks and fits requested number of peaks in the polarization series with the given model
    """
    # if 'phi' in df.columns.to_list():
    #     group_col = 'phi'
    # else:
    #     group_col = 'hwp_angle'
    df = df.rename(columns=dict(
        hwp_angle = 'phi',
    ))
    fit_df = fit_series_peaks(
        df = df,
        n_peaks = n_peaks,
        detect_kwargs = detect_kwargs,
        model_spec = model_spec,
        roi_size = roi_size,
        group_col = 'phi'
    )
    return fit_df

def plot_polarization_series(
    data_df: pd.DataFrame,
    fit_results_df: pd.DataFrame = None,
    ax = None,
    cmap = 'viridis',
    slice_angle = None, 
    slice_color = 'white',
    slice_alpha = 1,
    inset_peak = None,
    annotate = True,
    cbar = True,
    normalization = 'slice',
    units = 'nm',
) -> Tuple[Figure, Axes]:
    try:
        X, angles, counts = heatmap_arrays_from_df(data_df, x_col='lbd', y_col='phi', z_col='counts', normalization=normalization, units=units)
    except Exception as e:
        return None, None
    fig, ax = plot_series_heatmap(X=X, Y=angles, Z=counts, ax=ax, cmap=cmap)
    # skip formatting if no plot
    if fig is None:
        return None, None
    # ax.xaxis.set_major_locator(plt.MaxNLocator(7))
    if cbar:
        fig, cbar = add_continuous_colorbar(fig, cmap=cmap, vmin=0, vmax=1, location='right')
        cbar.set_label('Normalized counts', fontsize=DEFAULT_FONTS['labels'])
        cbar.ax.tick_params(labelsize=DEFAULT_FONTS['yticks'])
    xlabel = "Wavelength (nm)" if units=='nm' else 'Energy (eV)'
    ax.set_xlabel(xlabel, fontsize=DEFAULT_FONTS['labels'])
    ax.set_ylabel(r'HWP angle (deg)', fontsize=DEFAULT_FONTS['labels'])
    ax.set_ylim(np.min(angles), np.max(angles))
    ax.tick_params(axis='both', labelsize=DEFAULT_FONTS['xticks'])
    # optional slice overlay at specific angle
    if slice_angle is not None:
        ax2 = ax.twinx()
        idx = np.argmin(np.abs(np.array(angles)-slice_angle))
        ax.axhline(y=angles[idx], ls='--', color=slice_color, alpha=slice_alpha, lw=1)
        ax2.plot(X, counts[idx]/np.max(counts[idx]), color=slice_color, lw=1, alpha=slice_alpha)
        ax2.set_ylim(0,4)
        ax2.axis('off')

    # optional peak annotation on slice
    # only annotate the peaks if showing a slice overlay
    if fit_results_df is not None and slice_angle is not None:
        fit_results_df = fit_results_df.dropna(subset=['peak1_center'])
        
        # don't return early, just only annotate if we are able
        if not fit_results_df.empty:
            # return fig, ax
            peak_wvls = [df.peak1_center.values.mean() for _, df in fit_results_df.groupby('detected_peak')]
            peak_centers = peak_wvls if units=='nm' else wavelength_to_energy(peak_wvls)
            if annotate:
                # peak_cmap = cm.get_cmap('cool')
                peak_cmap = mpl.colormaps['cool']
                peak_colors = peak_cmap(np.linspace(0, 1.0, len(peak_centers)))
                for j, peak_center in enumerate(peak_centers):
                    peak_idx = np.argmin(np.abs(X-peak_center))
                    peak_cts = np.max(counts[idx][peak_idx-3:peak_idx+3])
                    ax2.plot(X[peak_idx], peak_cts/np.max(counts[idx]), c=peak_colors[j], ls='none', marker='x')
        # auto scale axes to detected peaks?
        # xmin, xmax = np.min(peak_centers), np.max(peak_centers)
        # ax.set_xlim(xmin-0.005*xmin, xmax+0.005*xmax)

    # the inset wvl will be detected automatically from fit results, or passed manually to override
    if inset_peak is None and fit_results_df is not None:
        fit_results_df = fit_results_df.dropna(subset=['peak1_center'])
        if not fit_results_df.empty:
            inset_peak = 1#fit_results_df.groupby('detected_peak').peak1_center.mean().values[0]
    elif inset_peak is not None:
        inset_peak = inset_peak
    inset_center = fit_results_df[fit_results_df.detected_peak==inset_peak].peak1_center.mean()#.values[0]
    # else:
    #     inset_center = 
    # if valid inset_center, show the inset and annotate with an arrow pointing to inset peak
    if inset_center is not None and not np.isnan(inset_center):
        inset_center = inset_center if units=='nm' else wavelength_to_energy([inset_center])
        idx = np.argmin(np.abs(inset_center-X))
        x_roi = X[idx-15:idx+15]
        counts_roi = [c[idx-15:idx+15] for c in counts]
        counts_roi = [c-np.min(c) for c in counts_roi]
        counts_roi = [c/np.max(c) for c in counts_roi]
        inset = inset_axes(ax, width="40%", height="40%", loc='upper right')
        im2 = inset.pcolormesh(x_roi, angles, counts_roi, cmap=cmap, shading='nearest', rasterized=True)
        for spine in inset.spines.values():
            spine.set_edgecolor('white')
            spine.set_linewidth(1)
        inset.tick_params(axis='both', which='both', direction='in', labelsize=8, color='white', labelcolor='white')
        inset.xaxis.set_major_locator(MaxNLocator(nbins=1))
        inset.yaxis.set_major_locator(MaxNLocator(nbins=4))
        # phi_idx = np.argmin(np.abs(45-np.array(angles)))
        if annotate:
            ax.annotate(
                '',
                xy=(inset_center, angles[len(angles)//2]),
                xytext=(inset_center-0.001*inset_center, angles[len(angles)//2]),
                arrowprops=dict(
                    facecolor='white',
                    edgecolor='white',
                    arrowstyle="->",
                    lw = 2
                )
            )
        # mark_inset(ax, inset, loc1=2, loc2=3, fc="none", ec='white', lw=1)
    return (fig, ax)


def analyze_polarization_series(
    path: Path,
    base_dir: Union[str, Path],
    pump: str = 'laser',
    make_plot: bool = True,
    plot_kwargs: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    rename_map: Optional[dict] = RENAME_MAP,
    ax = None
) -> Tuple[pd.DataFrame, Figure, Axes]:
    """
    High-level wrapper for a specific quantum dot: loads polarization series, detects common peaks, and fits specified peaks with given model
    Returns:
        pd.DataFrame of angleseries fit results, fig/ax with plotted data
    """
    # load data
    data_df = load_polarization_series_data(path=path, pump=pump, rename_map=rename_map)

    # fit peaks
    fits_df = fit_polarization_series_peaks(
        df = data_df,
        **fit_kwargs if fit_kwargs else {}
    )
    # add metadata (dot_id, field, grid, dataset) to the dataframe for downstream analysis
    fits_df  = add_metadata_to_df(fits_df, path=path, base_dir=base_dir)

    # optionally plot
    if make_plot:
        fig, ax = plot_polarization_series(
            data_df = data_df,
            fit_results_df = fits_df,
            ax = ax,
            **plot_kwargs if plot_kwargs else {}
        )
    else:
        fig, ax = None, None

    return (fits_df, fig, ax)