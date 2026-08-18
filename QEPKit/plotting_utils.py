import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib import colors#, cm
from matplotlib import pyplot as plt
from typing import Literal

from .spectroscopy_utils import remove_cosmic_rays_2d, remove_cosmic_rays_2d_fast
from .fitting_utils import get_expected_param_names
from .fitting_utils import eval_model
from .defaults import DEFAULT_MARKERS

# def add_discrete_colorbar(fig, cmap_dict):
def add_discrete_colorbar(fig, values=None, cmap="viridis", cmap_dict=None):
    if fig is None:
        raise TypeError(f"No figure generate colorbar on")
    
    # get largest axis to anchor colorbar extents
    bboxes = [ax.get_position() for ax in fig.axes]
    vmin = np.min([bbox.y0 for bbox in bboxes])
    vmax = np.max([bbox.y1 for bbox in bboxes])
    
    if cmap_dict is not None:
        values = list(cmap_dict.keys())
        color_list = list(cmap_dict.values())
        n = len(values)
    elif values is not None and cmap_dict is None:
        n = len(values)
        color_list = plt.colormaps[cmap]
        color_list = color_list(np.linspace(0, 1, n))
    sm = plt.cm.ScalarMappable(cmap=colors.ListedColormap(color_list),
                               norm=colors.BoundaryNorm(np.arange(n+1)-0.5, n))
    sm.set_array([])
    cax = fig.add_axes([0.92, vmin, 0.02, vmax-vmin])
    cbar = fig.colorbar(sm, cax=cax, ticks=np.arange(n))
    cbar.ax.set_yticklabels([f'{p:0.3f}' for p in values])
    cbar.ax.minorticks_off()
    return fig, cbar


def add_continuous_colorbar(fig, cmap='viridis', vmin=0, vmax=1, location='right', pad=0.02, thickness=0.02):
    # get largest axis to anchor colorbar extents
    bboxes = [ax.get_position() for ax in fig.axes]
    top = np.max([bbox.y1 for bbox in bboxes])
    bottom = np.min([bbox.y0 for bbox in bboxes])
    left = np.min([bbox.x0 for bbox in bboxes])
    right = np.max([bbox.x1 for bbox in bboxes])
    # cmap = cm.get_cmap(cmap)
    cmap = mpl.colormaps[cmap]
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=norm)
    if location in ['right', 'left']:
        if location == 'right':
            x0 = right+pad
        else:
            x0 = left - pad - thickness
        cax = fig.add_axes([x0, bottom, thickness, top-bottom])
        cbar = fig.colorbar(sm, cax=cax, orientation='vertical')

    elif location in ['top', 'bottom']:
        if location == 'top':
            y0 = top+pad
        else:
            y0 = bottom - pad - thickness
        cax = fig.add_axes([left, y0, right-left, thickness])
        cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
        cbar.ax.xaxis.set_ticks_position(location)
        cbar.ax.xaxis.set_label_position(location)  # if you also want the label on top
    # sm.set_array([])
    # cax = fig.add_axes([0.92, bmin, 0.02, bmax-bmin])
    # cbar = fig.colorbar(sm, cax=cax)
    # cbar.ax.set_yticks(ticks=np.linspace(0,1, 5))
    cbar.ax.minorticks_off()
    return fig, cbar


def heatmap_arrays_from_df(
    df: pd.DataFrame,
    x_col: str = 'lbd',
    y_col: str = None,
    z_col: str = 'counts',
    normalization: Literal['none', 'slice', 'global'] = 'none',
    units = 'nm',
    remove_cosmic_rays = True
):
    """ Small helper to extract x,y,z arrays for heatmap plotting """
    from .spectroscopy_utils import wavelength_to_energy
    from scipy.interpolate import interp1d


    if df is None or df.empty:
        raise ValueError(f"No valid dataframe for array extraction.")
    if y_col is None or y_col not in df.columns:
        raise ValueError(f"y column '{y_col}' must be provided and exist in dataframe.")
    
    if remove_cosmic_rays:
        # try:
        # df = remove_cosmic_rays_2d_fast(df, col_name=y_col)
            df = remove_cosmic_rays_2d(df, sigma_threshold=5, col_name=y_col)
        # except:
        #     print('could not remove cosmis rays')
    df_list = [d for _, d in df.groupby(y_col, sort=True)]
    wvl = np.array(df_list[0][x_col].values)
    values = np.array(df[y_col].unique())

    all_counts = []
    for df_slice in df_list:
        counts = df_slice[z_col].values
        # should scale peaks for energy units? this created some weird color scaling
        # if units == 'eV':
        #     counts = counts * (wvl**2 / 1240)
        all_counts.append(counts)
    counts = np.array(all_counts)

    # if eV, interpolate x-axis to a uniform grid
    if units == 'eV':
        x_vals = wavelength_to_energy(wvl)
        x_uniform = np.linspace(x_vals.min(), x_vals.max(), len(x_vals))
        f = interp1d(x_vals, counts, kind='linear', axis=1, bounds_error=False, fill_value="extrapolate")
        counts = f(x_uniform)
        x_vals = x_uniform
    else:
        x_vals = wvl
    if normalization == 'slice':
        counts = counts - counts.min(axis=1, keepdims=True)
        counts = counts / counts.max(axis=1, keepdims=True)
    elif normalization == 'global':
        counts = counts - counts.min()
        counts = counts / counts.max()
    # elif normalization == '5th_highest':
    #     counts = counts - counts.min()
    #     # normalize by not the max, but 99% most intense pixel
    #     sorted_counts = np.sort(counts)
    #     max_val = sorted_counts[-5]
    #     counts = counts/max_val
    # elif normalization == '99%':
    #     counts = counts - counts.min()
    #     max_val = np.percentile(counts, 0.99)
    #     counts = counts/max_val
    return x_vals, values, counts


def plot_series_heatmap(X, Y, Z, ax = None, cmap:str = 'viridis', rasterized=True):
    """
    Generic plotter for a spectral series
    Returns (Figure, Axis, X, Y, counts). Formatting is done downstream.
    """
    if ax is None:
        fig, ax = plt.subplots(1,1,figsize=(5,4))
    else:
        fig = ax.get_figure()
    

    # I think sorted is required, or at least sometimes this throw errors if not sorted
    # probably best just to do it anyway
    # X, Y = np.meshgrid(X, Y)
    x_order = np.argsort(X)
    y_order = np.argsort(Y)
    Xs = X[x_order]
    Zs = Z[:, x_order]
    Ys = Y[y_order]
    Zs = Zs[y_order, :]
    X = np.sort(Xs)
    Y = np.sort(Ys)
    # X, Y = np.meshgrid(X_sorted, Y_sorted)
    c = ax.pcolormesh(X, Y, Zs, shading='nearest', cmap=cmap, vmin=np.min(Z), vmax=np.max(Z), rasterized=True)
    return fig, ax


def plot_series_analysis(
    peak_fits_df,
    analysis_fits_df,
    x_col,
    y_col,
    yerr_col,
    data_transform: callable = None,
    peaks: list[int] = None,
    ax = None,
    cmap = 'cool',
    alpha = 1,
    capsize = 2,
    ls = 'none',
):
    # if no valid peak fits, nothing to plot
    if peak_fits_df is None or peak_fits_df.empty or peak_fits_df.dropna(subset=[x_col, y_col]).empty:
        return None, None

    # import matplotlib.markers as 
    if ax is None:
        fig, ax = plt.subplots(1,1,figsize=(5,4))
    else:
        fig = ax.get_figure()

    # clean data for plotting
    # peak_fits_df = peak_fits_df.dropna().reset_index(drop=True)
    valid_peaks = peak_fits_df.detected_peak.unique().tolist()
    peaks = peaks or valid_peaks#peak_fits_df.detected_peak.unique().tolist()
    # peak_cmap = cm.get_cmap(cmap)
    peak_cmap = mpl.colormaps[cmap]
    colors = peak_cmap(np.linspace(0,1, len(peak_fits_df.detected_peak.unique().tolist())))
    ybounds = []
    xbounds = []
    for i, peak_idx in enumerate(peaks):
        param_dict = None   # initialize this for a fallback
        if peak_idx not in valid_peaks:
            continue
        peak_df = peak_fits_df[peak_fits_df.detected_peak==peak_idx]
        x = peak_df[x_col].values
        y = peak_df[y_col].values
        yerr = peak_df[yerr_col].values
        mask = (~np.isnan(x)) & (~np.isnan(y))# & (~np.isnan(yerr))# & (yerr/y<1)
        # mask = mask & (yerr/y < 0.5) if yerr is not None else mask

        x_valid, y_valid = x[mask], y[mask]#, yerr[mask]
        if yerr is not None:
            yerr_valid = yerr[mask]# if yerr else None

        # # overlay fit result if given
        # if analysis_fits_df is not None and not analysis_fits_df.empty:
        #     fit_df = analysis_fits_df[analysis_fits_df.detected_peak==peak_idx].dropna()
        #     if fit_df.empty:
        #         continue

        #     # evaluate fit on fine grid
        #     model_spec = fit_df.model_spec.item()
        #     param_names = get_expected_param_names(model_spec)
        #     param_dict = {col: fit_df[col].iloc[0] for col in fit_df if col in param_names}
            
        #     # evaluate over the full range or just valid x?
        #     # x_fine = np.linspace(np.nanmin(x), np.nanmax(x), 1000)
        #     x_fine = np.linspace(np.min(x_valid), np.max(x_valid), 1000)
        #     fit = eval_model(x=x_fine, model_spec=model_spec, param_dict=param_dict)
            
        #     # optional transform to fit values for plotting
        #     if data_transform is not None:
        #         x_fine, fit, _ = data_transform(peak_df=peak_df, x=x_fine, y=fit, yerr=None, fit_params=param_dict, model_spec=model_spec)
        #         # x_fine, fit, _ = data_transform(x_fine, fit, yerr=None, fit_params=param_dict, model_spec=model_spec)
        #     ax.plot(x_fine, fit, color=colors[peak_idx-1], label='fit', alpha=alpha)
        # else:
        #     param_dict = None
        #     model_spec = None
        # overlay fit result if given
        if analysis_fits_df is not None and not analysis_fits_df.empty:
            fit_df = analysis_fits_df[analysis_fits_df.detected_peak==peak_idx]
            
            if not fit_df.empty:
                model_spec = fit_df.model_spec.iloc[0]
                # Only proceed if we have a valid model_spec (not NaN)
                if pd.notna(model_spec):
                    param_names = get_expected_param_names(model_spec)
                    
                    # Check if the REQUIRED parameters for the fit line are present and valid
                    if not fit_df[param_names].isna().any().any():
                        param_dict = {col: fit_df[col].iloc[0] for col in fit_df if col in param_names}
                        
                        x_fine = np.linspace(np.min(x_valid), np.max(x_valid), 1000)
                        fit = eval_model(x=x_fine, model_spec=model_spec, param_dict=param_dict)
                        
                        if data_transform is not None:
                            x_fine, fit, _ = data_transform(peak_df=peak_df, x=x_fine, y=fit, yerr=None, fit_params=param_dict, model_spec=model_spec)
                            
                        ax.plot(x_fine, fit, color=colors[peak_idx-1], label='fit', alpha=alpha)
                    else:
                        param_dict = None
                        # Optional: Add a debug print to let you know a fit failed for a specific peak
                        # print(f"Warning: Fit parameters missing for peak {peak_idx}. Skipping fit line.")
                        # pass

        # optional transform to data values for plotting
        if data_transform is not None:
            x_valid, y_valid, yerr_valid = data_transform(peak_df=peak_df, x=x_valid, y=y_valid, yerr=yerr_valid, fit_params=param_dict, model_spec=model_spec)
        
        ax.errorbar(x_valid, y_valid, yerr=yerr_valid, ls=ls, marker=DEFAULT_MARKERS[peak_idx-1], capsize=capsize, alpha=alpha, color=colors[peak_idx-1], markersize=3, label=f"data")
    #     ybounds.append((np.min(y), np.max(y)))
    #     xbounds.append((np.min(x), np.max(x)))

    # xbounds = np.array(xbounds)
    # ybounds = np.array(ybounds)
    # ax.set_ylim(np.min(ybounds)-np.min(ybounds)*0.75, np.max(ybounds)*1.25)
    return fig, ax