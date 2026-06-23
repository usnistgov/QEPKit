import numpy as np
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN
from scipy.ndimage import gaussian_filter1d
import pandas as pd
from scipy.integrate import trapezoid
from ..fitting_utils import is_covariance_bad, get_expected_param_names, eval_model

from typing import Sequence, Tuple, Union, Literal


def eval_peak_fits(fits_df, x=None, peak_idx=1, peak_num=1, return_components=False, d_wvl=0.25, n=500):
    """
    Evaluates all peak fits given in `fits_df`
    Returns list of evaluated fit data and x used for evaluation
    """
    eval_fits = []
    # if not passed x values for evaluation, create range around peak center
    if peak_idx not in fits_df.detected_peak.values:
        raise ValueError(f"Peak {peak_idx} not in detected peaks")
    
    fits_df = fits_df[fits_df.detected_peak==peak_idx].reset_index(drop=True)
    if x is None:
        wvl0 = fits_df[f'peak{peak_num}_center'].values
        wvl0 = np.mean(wvl0[~np.isnan(wvl0)])
        x = np.linspace(wvl0-d_wvl, wvl0+d_wvl, n)
    for i, fit in fits_df.iterrows():
        param_names = get_expected_param_names(model_spec=fit.model_spec)
        params_dict = {p: fit[p] for p in param_names}
        fit_eval = eval_model(x=x, return_components=return_components, model_spec=fit.model_spec, param_dict=params_dict)
        if return_components:
            if all(np.isnan(val) for val in fit_eval['back_']):
                fit_eval = None
        else:
            if all([np.isnan(val) for val in fit_eval]):
                fit_eval = None
        eval_fits.append(fit_eval)
    return eval_fits, x

def detect_recurring_peaks(
    spectra_df_list,
    min_samples,
    cluster_eps,
    wvl_bounds,
    find_peaks_kwargs
):
    """
    Detects peaks in all slices and identifies recurring peaks using DBSCAN clustering
    Returns 1D array (for fixed fitting windows across series)
    """
    all_peaks = []
    for i, df in enumerate(spectra_df_list):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Item {i} in spectra_df_list is not a pandas DataFrame.")
        if not {"lbd", "counts"}.issubset(df.columns):
            raise ValueError(f"DataFrame at index {i} is missing required columns ['lbd', 'counts'].")
        counts = df.counts.values
        wvl = df.lbd.values
        mask = (wvl>=wvl_bounds[0]) & (wvl<=wvl_bounds[1])
        wvl = wvl[mask]
        counts = counts[mask]
        counts_smooth = gaussian_filter1d(counts, sigma=1)
        peaks, _ = find_peaks(counts_smooth, **find_peaks_kwargs)
        exclude_border = 0
        peaks = peaks[(peaks>0+exclude_border) & (peaks<len(counts)-exclude_border)]
        peak_positions = wvl[peaks]
        all_peaks.extend(peak_positions)
    # if no detected peaks, exit early
    if len(all_peaks) == 0:
        return np.array([])
    all_peaks = np.array(all_peaks).reshape(-1, 1)  # sklearn expects 2D array
    # if single slice, skip clustering
    if len(spectra_df_list) == 1:
        cluster_centers = np.sort(all_peaks.flatten())
        labels = np.arange(len(cluster_centers))
        return cluster_centers#, labels
    # cluster with DBSCAN
    n_slices = len(spectra_df_list)
    min_samples = min_samples or max(2, int(np.ceil(0.3*n_slices)))
    clustering = DBSCAN(eps=cluster_eps, min_samples=min_samples)
    labels = clustering.fit_predict(all_peaks)
    # calc cluster centers
    unique_labels = np.unique(labels[labels >= 0])  # exclude noise (-1)
    cluster_centers = []
    for label in unique_labels:
        cluster_peaks = all_peaks[labels == label]
        center = np.mean(cluster_peaks)
        cluster_centers.append(center)
    cluster_centers = np.sort(np.array(cluster_centers))
    return cluster_centers #, labels

def track_peaks_from_reference(
    spectra_df_list,
    wvl_bounds,
    find_peaks_kwargs,
    reference_idx = 0,
    window = 0.5
):
    """
    Detects peaks using a single reference slice to fit across series
    """
    # === reference-based tracking ===
    # reference_idx = len(spectra_df_list)//2
    reference_df = spectra_df_list[reference_idx]
    counts, wvl = reference_df.counts.values, reference_df.lbd.values
    mask = (wvl>=wvl_bounds[0]) & (wvl<=wvl_bounds[1])
    counts, wvl = counts[mask], wvl[mask]
    counts_smooth = gaussian_filter1d(counts, sigma=1)
    ref_peaks, _ = find_peaks(counts_smooth, **find_peaks_kwargs)
    ref_peak_positions = wvl[ref_peaks]
    n_spectra = len(spectra_df_list)
    # now track each peak across spectra
    tracked_peaks = []
    for ref_peak in ref_peak_positions:
        trajectory = []
        last_position = ref_peak
        # small search window around reference, traverse backward?
        for df in spectra_df_list[::-1]:
            counts, wvl = df.counts.values, df.lbd.values
            mask = (wvl>=last_position-window) & (wvl<=last_position+window)
            if not np.any(mask):
                trajectory.append(np.nan)
                continue
            counts_smooth = gaussian_filter1d(counts[mask], sigma=1)
            peaks, _ = find_peaks(counts_smooth, **find_peaks_kwargs)
            if len(peaks)==0:
                trajectory.append(np.nan)
                continue
            candidate_wvl = wvl[mask][peaks]
            d = np.abs(candidate_wvl - last_position)
            closest_idx = np.argmin(d)
            last_position = candidate_wvl[closest_idx]
            trajectory.append(last_position)
            # print(last_position)
        # print(trajectory)
        # tracked_peaks.append(trajectory[::-1])
        tracked_peaks.append(trajectory[::-1])
    # shape (n_peaks, n_spectra) 
    return np.array(tracked_peaks)  


def detect_peaks(
    spectra_df_list: Union[pd.DataFrame, Sequence[pd.DataFrame]],
    wvl_bounds: Tuple[float, float] = (750, 800),
    find_peaks_kwargs: dict = None,
    cluster_eps: float = 1.0,
    min_samples: int = 3,
    detect_mode: Literal['cluster', 'tracking'] = 'cluster',
    # reference_idx: int = 0,
) -> np.ndarray:
    if spectra_df_list is None:
        raise ValueError("No spectra provided.")
    if isinstance(spectra_df_list, pd.DataFrame):
        spectra_df_list = [spectra_df_list]
    if not isinstance(spectra_df_list, Sequence) or len(spectra_df_list) == 0:
        raise ValueError("spectra_df_list must be a non-empty sequence of DataFrames.")

    # clustering-based peak detection
    if detect_mode == 'cluster':
        peak_centers = detect_recurring_peaks(
            spectra_df_list = spectra_df_list,
            wvl_bounds = wvl_bounds,
            min_samples = min_samples,
            cluster_eps = cluster_eps,
            find_peaks_kwargs = find_peaks_kwargs
        )
        return peak_centers

    elif detect_mode == 'tracking':
        peak_centers = track_peaks_from_reference(
            spectra_df_list = spectra_df_list,
            wvl_bounds = wvl_bounds,
            find_peaks_kwargs = find_peaks_kwargs,
            reference_idx = len(spectra_df_list)-1,    # always use this?
            window = 0.5
        )
        return peak_centers

    else:
        raise ValueError(f"Unknown detect_mode: {detect_mode}")


# just a helper, takes smallest wavelength
def infer_exciton_peak(peak_centers):
    if peak_centers is None or len(peak_centers)==0:
        return np.nan
    else:
        peak_centers = np.sort(peak_centers)
        return peak_centers[0]

# actually don't need this for built-in lmfit peak models!!
# see here: https://groups.google.com/g/lmfit-py/c/h9cRvr_8e2Q/m/Deljy0DrCAAJ
def get_peak_area(fit_result, n_samples=500, peak_num=1):
    """
    Extracts peak area and std_err from fit_results
    Repurposed from monte-carlo version
    """
    if fit_result is None or fit_result.covar is None:
        return np.nan, np.nan

    area = fit_result.params[f'peak{peak_num}_amplitude'].value
    area_stderr = fit_result.params[f'peak{peak_num}_amplitude'].stderr
    # temporary hardcoded area filter
    if np.abs(area-1e-8)<0 or area_stderr/area > 2:
        return np.nan, np.nan
    return area, area_stderr


def wavelength_to_energy(wavelength_nm: np.ndarray) -> np.ndarray:
    """ converts wavelength in nm to eV """
    wavelength_nm = np.array(wavelength_nm)
    hc_ev_nm = 1239.841984
    return hc_ev_nm/wavelength_nm




from scipy.ndimage import gaussian_filter, median_filter, binary_dilation
def remove_cosmic_rays(
    counts,
    window_size=5,
    sigma_threshold=5.0,
    grow=1
):
    counts = np.asarray(counts, dtype=float)
    med = median_filter(counts, size=2*window_size+1, mode='reflect')
    diff = np.abs(counts - med)
    sigma = median_filter(diff, size=2*window_size+1, mode='reflect')
    sigma[sigma == 0] = np.median(sigma)
    mask = (counts - med) > (sigma_threshold * sigma)
    if grow > 0:
        mask = binary_dilation(mask, structure=np.ones(grow*2+1))
    cleaned = counts.copy()
    if mask.any():
        good = np.where(~mask)[0]
        bad  = np.where(mask)[0]
        cleaned[bad] = np.interp(bad, good, cleaned[good])
    return cleaned, mask

def remove_cosmic_rays_2d(spec_df, col_name='power', sigma_threshold=5):
    """Remove cosmic rays by analyzing the same individual pixel in different spectra."""

    # --- 1. Build intensity array (power x wavelength) ---
    intensity = []
    groups = []
    for _, df_group in spec_df.groupby(col_name):
        groups.append(df_group)  # keep for rebuilding later
        intensity.append(df_group['counts'].values)
    intensity = np.array(intensity)  # shape (n_power, n_wavelength)
    # --- 2. Clean across power (per wavelength) ---
    temp = []
    for pixel in intensity.T:
        cleaned_pixel, _ = remove_cosmic_rays(
            pixel,
            grow=0,
            window_size=2,
            sigma_threshold=sigma_threshold
        )
        temp.append(cleaned_pixel)

    intensity_clean = np.array(temp).T  # back to (n_power, n_wavelength)

    # --- 3. Rebuild DataFrame ---
    out_dfs = []
    for df_group, spec in zip(groups, intensity_clean):
        df_clean = df_group.copy()
        df_clean['counts'] = spec
        out_dfs.append(df_clean)

    return pd.concat(out_dfs, ignore_index=True)


def remove_cosmic_rays_2d_fast(
    spec_df,
    sigma_threshold=5,
    window_size=2,
    grow=0,
    col_name = 'power'
):
    # --- 1. Pivot to 2D array ---
    # pivot = spec_df.pivot(index=col_name, columns='wavelength', values='counts')
    pivot = spec_df.pivot_table(
        index=col_name,
        columns='lbd',
        values='counts',
        aggfunc='mean'  # or 'median', or whatever makes sense
    )
    intensity = pivot.values  # shape (n_power, n_wavelength)

    # --- 2. Vectorized filtering along power axis ---
    size = (2 * window_size + 1, 1)

    med = median_filter(intensity, size=size, mode='reflect')
    diff = np.abs(intensity - med)
    sigma = median_filter(diff, size=size, mode='reflect')

    sigma[sigma == 0] = np.median(sigma)

    mask = (intensity - med) > (sigma_threshold * sigma)

    if grow > 0:
        mask = binary_dilation(mask, structure=np.ones((2 * grow + 1, 1)))

    # --- 3. Interpolate (column-wise) ---
    cleaned = intensity.copy()
    x = np.arange(intensity.shape[0])

    for j in range(intensity.shape[1]):
        bad = mask[:, j]
        if np.any(bad):
            good = ~bad
            cleaned[bad, j] = np.interp(x[bad], x[good], cleaned[good, j])

    # --- 4. Rebuild DataFrame ---
    cleaned_df = (
        pd.DataFrame(cleaned, index=pivot.index, columns=pivot.columns)
        .stack()
        .rename('counts')
        .reset_index()
    )

    return cleaned_df