import re
import os, sys
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from typing import Union, List, Dict
from collections import defaultdict

from concurrent.futures import ThreadPoolExecutor, as_completed

# from QEPKit.localization_utils import CalibrationModel, FieldLocalizer
from ..io_utils import (
    # serial_loader,
    parallel_loader,
    load_file,
    iter_field_paths,
    iter_dot_paths,
    extract_path_metadata
)
# from ..spectroscopy_utils import remove_cosmic_rays_2d


HIERARCHY_KEYS = ['dataset', 'grid', 'field', 'image_filter', 'dot']
CSS_CLASSES = {
    'dataset': 'dataset',
    'grid': 'grid',
    'field': 'field',
    'image_filter': 'image_filter',
    'dot': 'dot'
}
# CSS formatting for the html galleries
GALLERY_CSS = """
details > summary {
    display: list-item;
    list-style: disclosure-closed inside;
    cursor: pointer;
    margin: 2px 0;
}
details[open] > summary {
    list-style: disclosure-open inside;
}

.dataset > summary { font-weight: bold; font-size: 1.2em; }
.grid > summary { font-weight: bold; font-size: 1.1em; }
.field > summary { font-weight: normal; font-size: 1em; }
.dot > summary { font-weight: normal; font-size: 0.95em; }
.field_group {
    display: flex;
    flex-direction: row; /* horizontal layout */
    flex-wrap: wrap; /* wrap to next row if needed */
    gap: 6px;
    margin-bottom: 15px;
}
.image_filter_group {
    display: flex;
    flex-direction: row; /* images in the image filter group are horizontal */
    flex-wrap: wrap;
    gap: 5px;
    align-items: flex-start;
}

img {
    width: 500px;
    height: 300px;
    object-fit: contain;
    margin: 0;
}

div.imgbox {
    display: inline-block;
    text-align: center;
}
div.imgbox p {
    margin: 0 0 5px 0;
}

details {
    margin-left: 15px;
}
"""

def insert_into_tree(tree, meta, html_leaf, keys=HIERARCHY_KEYS):
    node = tree
    for key in keys:
        # check metadata for this level and add to html hierarchy if it exists
        val = meta.get(key)
        if val is None:
            continue
        node = node.setdefault(val, {})
    node.setdefault("__items__", []).append(html_leaf)

def render_tree(node, level=0):
    html = []
    # keys = list(node.keys())
    if "__items__" in node:
        html.extend(node['__items__'])
    for key in sorted(k for k in node.keys() if k != "__items__"):
        cls = CSS_CLASSES.get(HIERARCHY_KEYS[level], 'group')
        html.append(f'<details class="{cls}"><summary>{key}</summary>\n')
        # html.append(f'<details class={cls}><summary>{key}</summary>\n')
        html.extend(render_tree(node[key], level+1))
        html.append("</details>\n")
    return "".join(html)

#########################################
######### DATAFRAME SUMMARIES ###########
#########################################

def compile_field_results(field_paths, file_pattern:str='field_results.csv', max_workers:int=8):
    """ Compile field_results.csv into single df"""
    files = []
    for field_dir in field_paths:
        files.extend([f for f in field_dir.glob(file_pattern) if f.is_file()])
    if not files:
        return pd.DataFrame()
    data = parallel_loader(files, loader_fn=load_file, max_workers=max_workers)
    df = pd.concat(data, ignore_index=True)
    return df

def compile_emitter_results(paths, file_pattern:str='emitter_results.csv', max_workers:int=8):
    """ Compile emitter_results.csv from all given paths into single df """
    files = []
    for dot_dir in paths:
        files.extend([f for f in dot_dir.glob(file_pattern) if f.is_file()])
    if not files:
        return pd.DataFrame()
    data = parallel_loader(files, loader_fn=load_file, max_workers=max_workers)
    df = pd.concat(data, ignore_index=True)
    return df

def calculate_final_alignment(dot_paths, max_workers:int=8, fname='roi_laser.tif'):
    """ parallelize post-processing alignment calculation """
    from skimage import io
    from ..localization_utils import fit_gaussian2d_in_roi
    def worker_fn(path):
        roi_size=21
        roi_reached = io.imread(path/fname)
        x, y = roi_reached.shape[1]//2, roi_reached.shape[0]//2
        fit_roi = roi_reached[y-roi_size//2:y+roi_size//2+1, x-roi_size//2:x+roi_size//2+1]
        roi_origin = (y-roi_size//2, x-roi_size//2)
        tmp = fit_gaussian2d_in_roi(image_roi = fit_roi)
        x1, y1 = tmp.params['x0'].value, tmp.params['y0'].value
        x_new, y_new = x1+roi_origin[1], y1+roi_origin[0]
        dx, dy = x_new-x, y_new-y
        dist_fit = np.hypot(dx,dy)
        return dist_fit
    dists = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker_fn, d): d for d in dot_paths}
        for fut in as_completed(futures):
            try:
                dists.append(fut.result())
            except Exception as e:
                print(f"Error calculating disp {futures[fut]}: {e}")
    return dists

def calculate_classification_metrics(
    dot_paths,
    base_dir,
    stats_df,
    max_workers = 8
):
    from tqdm import tqdm
    from ..analysis import load_power_series_data
    from scipy.ndimage import label, gaussian_filter, median_filter, binary_dilation
    from ..spectroscopy_utils import remove_cosmic_rays_2d

    alpha=1.5#3.5
    sigma=0.5
    eps=1e-12
    n_theta = 50

    def compute_grad_iou_features(path, base_dir):
        # load raw power series data
        data_df = load_power_series_data(path=path)
        data_df = remove_cosmic_rays_2d(data_df)
        path_meta = extract_path_metadata(path, base_dir)

        # ignore QW emission
        data_df = data_df[data_df.lbd>760]

        # try a wvl window restriction around target X0 peak (if possible):
        windowed = False
        # try:
        #     # is there a more robust way to grab this?
        #     dot_df = stats_df[str(stats_df.path) == str(path)]
        #     x_wvl = dot_df.x_wvl.values[0]
        #     if ~np.isnan(x_wvl):
        #         # print('here')
        #         data_df = data_df[(data_df.lbd > x_wvl-5) & (data_df.lbd < x_wvl+5)]
        #         windowed = True
        # except:
        #     pass

        ######### TESTING #########
        # try a wvl window restriction around target X0 peak (if possible):
        windowed = False
        # Safely handle column naming
        path_col = 'raw_data_path' if 'raw_data_path' in stats_df.columns else 'path'
        # CORRECT PANDAS STRING COMPARISON
        dot_df = stats_df[stats_df[path_col].astype(str) == str(path)]
        if not dot_df.empty:
            x_wvl = dot_df['x_wvl'].values[0]
            if pd.notna(x_wvl):  # Safer than ~np.isnan()
                data_df = data_df[(data_df.lbd > x_wvl - 5) & (data_df.lbd < x_wvl + 5)]
                windowed = True
        ###########################

        power_axis = np.sort(data_df.power.unique())
        wavelength_axis = data_df[data_df.power == power_axis[0]].lbd.values
        counts = data_df.counts.values.reshape(len(power_axis), len(wavelength_axis))
        counts = counts.astype(np.float64)
        counts = counts-np.min(counts)
        # --- Robust normalization (percentile-based) ---
        p1, p99 = np.percentile(counts, [1, 99])
        counts_norm = np.clip((counts - p1) / (p99 - p1 + eps), 0, 1)
        # ============================================================
        # 🔹 Gradient anisotropy score
        # ============================================================
        d_lambda = np.mean(np.diff(wavelength_axis))
        d_power = np.mean(np.diff(power_axis))
        Zs = gaussian_filter(counts_norm, sigma=sigma)
        dx = np.abs(np.diff(Zs, axis=1))/d_lambda
        dy = np.abs(np.diff(Zs, axis=0))/d_power
        # Gx = np.sum(dx) / (dx.size + eps)
        # Gy = np.sum(dy) / (dy.size + eps)
        Gx = np.sqrt(np.mean(dx**2))
        Gy = np.sqrt(np.mean(dy**2))
        raw = (Gx - Gy) / (Gx + Gy + eps)
        score = np.tanh(alpha * raw)

        # ============================================================
        # 🔹 Spectral concentration curves
        # ============================================================
        collapsed = np.sum(counts_norm, axis=0)
        norm_collapsed = collapsed / (np.max(collapsed) + eps)
        n_wl = len(norm_collapsed)
        total_mass = np.sum(norm_collapsed) + eps

        thetas = np.linspace(0.0, 1.0, n_theta)
        Wl_theta = np.zeros_like(thetas)
        Gy_theta = np.zeros_like(thetas)
        for k, theta in enumerate(thetas):
            survive = norm_collapsed >= theta
            support_fraction = np.sum(survive) / (n_wl + eps)
            surviving_mass = np.sum(norm_collapsed[survive])
            mass_fraction = surviving_mass / total_mass
            Wl_theta[k] = support_fraction
            Gy_theta[k] = mass_fraction

        # ============================================================
        # 🔹 AUC metrics
        # ============================================================
        auc_wl = float(np.trapezoid(Wl_theta, thetas))
        auc_mass = float(np.trapezoid(Gy_theta, thetas))

        # ============================================================
        # 🔹 IoU-style overlap between curves
        # ============================================================
        # Normalize curves for fair comparison
        Wl_norm = Wl_theta / (np.max(Wl_theta) + eps)
        Gy_norm = Gy_theta / (np.max(Gy_theta) + eps)
        inter_curve = np.minimum(Gy_norm, Wl_norm)
        union_curve = np.maximum(Gy_norm, Wl_norm)
        auc_inter = float(np.trapezoid(inter_curve, thetas))
        auc_union = float(np.trapezoid(union_curve, thetas))
        iou = auc_inter / (auc_union + eps)

        # output
        # path_meta = extract_path_metadata(path, base_dir)
        tmp_dict = {k:v for k, v in path_meta.items()}
        tmp_dict['score_raw'] = raw
        tmp_dict['score'] = score
        tmp_dict['Gx'] = Gx
        tmp_dict['Gy'] = Gy
        tmp_dict['auc_wl'] = auc_wl
        tmp_dict['auc_mass'] = auc_mass
        tmp_dict['auc_inter'] = auc_inter
        tmp_dict['auc_union'] = auc_union
        tmp_dict['iou'] = iou
        tmp_dict['windowed'] = windowed
        return tmp_dict

    # def worker_fn(path, base_dir):
        data_df = load_power_series_data(path=path)
        data_df = data_df[data_df.lbd>760]
        power_axis = data_df.power.unique()
        wavelength_axis = data_df[data_df.power==power_axis[0]].lbd.values
        counts = data_df.counts.values.reshape(len(power_axis), len(wavelength_axis))
        counts_norm = (counts-np.min(counts))
        counts_norm = counts_norm/counts_norm.max(axis=1, keepdims=True)
        I_norm = counts_norm
        # compute weighted mean wavelength for each power slice
        mean_lambda = np.sum(I_norm * wavelength_axis, axis=1)
        # compute weighted variance (spectral width)
        var_lambda = np.sum(I_norm * (wavelength_axis - mean_lambda[:, None])**2, axis=1)
        width_lambda = np.sqrt(var_lambda)  # std deviation = spectral width
        width_avg = width_lambda.mean()
        width_change = width_lambda[-1] - width_lambda[0]  # difference high power – low power
        metadata = extract_path_metadata(path, base_dir=base_dir)
        width_max, variance, lobe_frac = compute_spectrum_features_width_variance_multipeak(I_norm)
        tmp_dict = {k:v for k, v in metadata.items()}
        tmp_dict['width_max'] = width_max
        tmp_dict['variance'] = variance
        tmp_dict['lobe_frac'] = lobe_frac
        return tmp_dict

    results_list = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(compute_grad_iou_features, d, base_dir): d for d in dot_paths}
        for fut in tqdm(as_completed(futures), total=len(futures), desc='Processing dots'):
            try:
                results_list.append(fut.result())
            except Exception as e:
                print(f"Error in worker {futures[fut]}: {e}")
    result_df = pd.DataFrame(results_list)
    return result_df

def calculate_navigation_confidence(
    dot_paths,
    base_dir,
    save_dir = None,
    roi_requested_name = 'roi_requested.tif',
    roi_reached_name = 'roi_reached.tif',
    roi_laser_name = 'roi_laser.tif',
    similarity_thresh = 0.9,
    max_workers: int = 4,
):
    " Parallelize the `verification` cross correlation to identify FP/TP from navigation ROIs"
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from skimage import io
    from skimage.feature import match_template, peak_local_max
    from skimage.filters import gaussian
    from ..localization_utils import fit_gaussian2d_in_roi
    
    def dog(image, sigma1, sigma2):
        diff = gaussian(image, sigma1)-gaussian(image, sigma2)
        return diff

    def worker_fn(path, base_dir):
        path_meta = extract_path_metadata(path, base_dir=base_dir)
        roi_req = io.imread(path/roi_requested_name)
        roi_reach = io.imread(path/roi_reached_name)
        roi_las = io.imread(path/roi_laser_name)
        # try some intensity compression to help
        gamma = 0.3
        roi_req = np.power(roi_req, gamma)
        roi_reach = np.power(roi_reach, gamma)
        # DoG filter
        sigma1 = 2.3*1.2
        sigma2 = 1.6*sigma1
        roi_req_dog = dog(roi_req, sigma1, sigma2)
        roi_reach_dog = dog(roi_reach, sigma1, sigma2)
        corr = match_template(roi_req_dog, roi_reach_dog, pad_input=True)
        max_corr = np.max(corr)
        similarity = (max_corr+1)/2
        # confidence = (max_corr+1)/2
        # assign false positive based on confidence score (max correlation value)
        if similarity < similarity_thresh:
            is_fp = True
        else:
            is_fp = False

        roi_size=21
        x, y = roi_reach.shape[1]//2, roi_reach.shape[0]//2
        fit_roi = roi_reach[y-roi_size//2:y+roi_size//2+1, x-roi_size//2:x+roi_size//2+1]
        roi_origin = (y-roi_size//2, x-roi_size//2)
        tmp = fit_gaussian2d_in_roi(image_roi = fit_roi)
        x1, y1 = tmp.params['x0'].value, tmp.params['y0'].value
        x_new, y_new = x1+roi_origin[1], y1+roi_origin[0]
        dx, dy = x_new-x, y_new-y
        offset = np.hypot(dx,dy)
        # return dist_fit

        res_dict = dict(
            emitter_id = path_meta['dot'],
            field = path_meta['field'],
            image_filter = path_meta['image_filter'],
            grid = path_meta['grid'],
            dataset = path_meta['dataset'],
            offset_x = dx,
            offset_y = dy,
            offset = offset,
            similarity = similarity,
            false_positive = is_fp
        )
        # optionally save the confidence figs
        if save_dir is not None:
            fig_name = f"{path_meta['field']}_{path_meta['image_filter']}_{path_meta['dot']}"
            fp_dir = save_dir/'FP'
            fp_dir.mkdir(exist_ok=True, parents=True)
            tp_dir = save_dir/'TP'
            tp_dir.mkdir(exist_ok=True, parents=True)
            fig, axs = plt.subplots(1,4, figsize=(15,4), sharey=True)
            plt.suptitle(fig_name)
            for ax, roi, label in zip(axs, [roi_req, roi_reach, roi_las, corr], ['requested', 'reached', 'laser', 'DoG Corr.']):
                if label=='DoG Corr.':
                    vmin, vmax = -1,1
                else:
                    vmin, vmax = np.min(roi), np.max(roi)
                ax.imshow(roi, vmin=vmin, vmax=vmax)
                ax.set_title(label)
            if is_fp:
                plt.savefig(fp_dir/fig_name, bbox_inches='tight')
            else:
                plt.savefig(tp_dir/fig_name, bbox_inches='tight')
            plt.close()
        return res_dict

    results_list = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(worker_fn, d, base_dir): d for d in dot_paths}
        for fut in tqdm(as_completed(futures), total=len(futures), desc='Processing dots'):
            try:
                results_list.append(fut.result())
            except Exception as e:
                print(f"Error in worker {futures[fut]}: {e}")
    result_df = pd.DataFrame(results_list)
    return result_df


# # # TODO update this for generic "compile_navigation_results" from the new pyQD output
def compile_timing_results(
    # DEPRECATED
    field_paths: List[Path],
    file_pattern: str = "*time_dict*.pkl",
    max_workers: int = 8
):
    """Compile field-level timing results"""
    files = []
    for field_dir in field_paths:
        files.extend([f for f in field_dir.glob(file_pattern) if f.is_file()])
    if not files:
        return pd.DataFrame()
    data = parallel_loader(files, loader_fn=load_file, max_workers=max_workers)
    return data

def compile_localization_results(
    field_paths: List[Path],
    out_dir: Union[str, Path],
    base_dir: Union[str, Path],
    file_pattern: str = "*localization*.pkl",
    max_workers: int = 8
) -> Dict[str, pd.DataFrame]:
    """Compile dot-level localization results into a quadrant dataframe."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path(base_dir) if base_dir else None
    files = []
    for field_dir in field_paths:
        files.extend([f for f in field_dir.glob(file_pattern) if f.is_file()])
    if not files:
        return {}
    data = parallel_loader(files, loader_fn=load_file, max_workers=max_workers)
    # Unpack into dataframe
    coord_data = []
    residual_data = []
    for localizer, filter_path in zip(data, field_paths):
        path_meta = extract_path_metadata(filter_path, base_dir)

        # safety assignments for legacy compatibility
        if 'x_um' not in localizer.qd_fit_results.columns:
            localizer.qd_fit_results['x_um'] = np.nan
            localizer.qd_fit_results['y_um'] = np.nan
        if 'is_pseudo' not in localizer.qd_fit_results.columns:
            localizer.qd_fit_results['is_pseudo'] = False
        if 'pixel_intensity' not in localizer.qd_fit_results.columns:
            localizer.qd_fit_results['pixel_intensity'] = np.nan
        dot_dicts = []
        # should we record uncertainties in this summary too?
        for i, dot in localizer.qd_fit_results.iterrows():
            dot_dicts.append({
                "dot_id": dot.dot_id,
                "field": localizer.name,
                "grid": path_meta['grid'],
                "image_filter": path_meta['image_filter'],
                "dataset": path_meta['dataset'],
                "pixel_intensity": dot.pixel_intensity,
                "x_um": dot.x_um,
                "y_um": dot.y_um,
                "x_px": dot.x0,
                "y_px": dot.y0,
                "sigma_x": dot.sigma_x,
                "sigma_y": dot.sigma_y,
                "theta": dot.theta,
                "is_pseudo": dot.is_pseudo
            })
        coord_data.append(pd.DataFrame(dot_dicts))

        # only compile residuals if we have fiducial data
        residual_df_list = []
        if localizer.image_fid_coords is not None:
            uncorr_residuals = localizer.get_fid_residuals(stage='uncorrected', units='nm')
            corr_residuals = localizer.get_fid_residuals(stage='corrected', units='nm')
            for i, (res_uncorr, res_corr) in enumerate(zip(uncorr_residuals, corr_residuals)):
                x_corr, y_corr = res_corr
                x_uncorr, y_uncorr = res_uncorr
                residual_df_list.append(pd.DataFrame([{
                    "field": localizer.name,
                    "grid": path_meta['grid'],
                    "dataset": path_meta['dataset'],
                    "x_corr": x_corr,
                    "y_corr": y_corr,
                    "x_uncorr": x_uncorr,
                    "y_uncorr": y_uncorr,
                }]))
            residual_data.append(pd.concat(residual_df_list))

    qd_coord_df = pd.concat(coord_data, ignore_index=True)
    qd_coord_df.to_pickle(out_dir / "localization_summary.pkl")

    if len(residual_data) != 0:
        residuals_df = pd.concat(residual_data, ignore_index=True)
        residuals_df.to_pickle(out_dir / "fiducial_residuals.pkl")
    else:
        residuals_df = None
    return {'qd_coords': qd_coord_df, 'fid_residuals': residuals_df}

def compile_spectra_results(
    dot_paths: List[Path],
    out_dir: Union[str, Path],
    file_patterns: Dict[str, str],
    max_workers: int = 8
) -> Dict[str, pd.DataFrame]:
    """Compile spectra-type summaries (power_series, saturation, etc.)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # ---------- Parallel file discovery ----------
    def discover_files(dot_dir: Path) -> dict[str, list[Path]]:
        res = defaultdict(list)
        for key, pattern in file_patterns.items():
            res[key].extend([f for f in dot_dir.glob(pattern) if f.is_file()])
        return res
    files_by_type = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(discover_files, d): d for d in dot_paths}
        for fut in as_completed(futures):
            try:
                files_dict = fut.result()
                for key, files in files_dict.items():
                    files_by_type[key].extend(files)
            except Exception as e:
                print(f"Error discovering files in {futures[fut]}: {e}")
    if len(files_by_type) == 0:
        return {}
    
    # ---------- Parallel file loading ----------
    master_dfs = {}
    for key, file_list in files_by_type.items():
        if not file_list:
            continue
        data = parallel_loader(file_list, loader_fn=load_file, max_workers=max_workers)
        master_dfs[key] = pd.concat(data, ignore_index=True)
        # fname = {
        #     "power_series": "power_series_summary",
        #     "saturation": "saturation_summary",
        #     "polarization_series": "polarization_series_summary",
        #     'fss': 'fss_summary',
        #     'voltage_series': 'voltage_series_summary',
        # }.get(key, f"{key}_summary")
        fname = f"{key}_summary"
        master_dfs[key].to_pickle(out_dir / f"{fname}.pkl")
    return master_dfs

def compile_results(
    fields: list,
    base_dir: Union[str, Path],
    out_dir: Union[str, Path],
    compile_config: Dict,
    file_patterns: Dict,
    max_workers: int = 2,
):
    """
    Compilation wrapper for summary and/or gallery creation
    """
    base_dir = Path(base_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)
    summary_dict = {}
    html_dict = {'spectra': [], 'localization': []}
    # spectra-type results
    spectra_cfg = compile_config.get("spectra", {})
    if spectra_cfg.get('enabled', False):
        dot_paths = list(iter_dot_paths(fields=fields, path_filters={}, base_dir=base_dir))
        # print(len(dot_paths))
        if dot_paths:
            if spectra_cfg.get('gallery', False):
                spectra_html = create_spectra_gallery(
                    dot_paths = dot_paths,
                    out_dir = out_dir,
                    base_dir = base_dir,
                    fname = 'spectra_gallery.html',
                    max_workers = max_workers
                )
                html_dict['spectra'].append(spectra_html)

            # only compile dfs if needed
            if spectra_cfg.get('summary', False):
                spectra_dict = compile_spectra_results(
                    dot_paths = dot_paths,
                    out_dir = out_dir,
                    file_patterns = file_patterns,
                    max_workers = max_workers
                )
                summary_dict.update(spectra_dict)

    loc_cfg = compile_config.get('localization', {})
    if loc_cfg.get('enabled', False):
        filter_paths = list(iter_field_paths(fields=fields, path_filters={}, base_dir=base_dir, include_filter=True))
        field_paths = list(iter_field_paths(fields=fields, path_filters={}, base_dir=base_dir, include_filter=False))
        if field_paths:
            if loc_cfg.get("gallery", False):
                loc_html = create_localization_gallery(
                    field_paths = field_paths,
                    out_dir = out_dir,
                    base_dir = base_dir,
                    fname = "localization_gallery.html",
                    max_workers = max_workers
                )
                html_dict['localization'].append(loc_html)
            if loc_cfg.get('summary', False):
                localization_dict = compile_localization_results(
                    field_paths = filter_paths,
                    out_dir = out_dir,
                    base_dir = base_dir,
                    file_pattern = file_patterns['localization'],
                    max_workers = max_workers
                )
                summary_dict.update(localization_dict)
    return summary_dict, html_dict

###############################
######### GALLERIES ###########
###############################
def create_spectra_gallery(
    dot_paths: List[Path],
    base_dir: Path,
    out_dir: Path,
    image_exts=(".png", ".jpg", ".jpeg"),
    max_workers: int = 8,
    fname: str = "spectra_gallery.html"
) -> Path:
    """
    Build an HTML gallery for a single quadrant with per-dot entries.
    Parameters
    ----------
    dot_paths: List
        Paths from which to compile spectra images from
    out_dir : Path
        Directory to save the HTML gallery.
    image_exts : tuple
        Allowed image extensions.
    max_workers : int
        Number of threads for parallel dot HTML rendering.
    fname : str
        Output HTML filename.

    Returns
    -------
    Path
        Path to saved HTML gallery.
    """
    base_dir = Path(base_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if dot_paths is None or len(dot_paths)==0:
        return
    # ---------- Helper: process a single dot ----------
    def process_dot(dot_dir: Path) -> str:
        """
        This collects dot-level spectral analysis figures to include in the gallery
        """
        parts = []
        # hardcoded order, looking for these names specifically from analysis output
        image_order = [
            'power_series_laser.png',
            'saturation_laser.png',
            'saturation_curve_laser.png',
            'power_series_LED.png',
            'saturation_LED.png',
            'saturation_curve_LED.png',
            'polarization_series_laser.png',
            'fss_laser.png',
            'fss_curve_laser.png',
            'voltage_series_laser.png',
            'stark_tuning_laser.png'
        ]
        for img in sorted(dot_dir.iterdir(), key=lambda x: image_order.index(x.name) if x.name in image_order else 999):
            if img.name not in image_order:
                continue
            if img.suffix.lower() not in image_exts:
                continue
            rel_path = os.path.relpath(img, out_dir)
            parts.append(
                f'<div class="imgbox"><p>{img.name}</p>'
                f'<img src="{rel_path}" loading="lazy"></div>\n'
            )
        return "".join(parts)

    # ---------- Process all dots in parallel ----------
    dot_results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_dot, d): d for d in dot_paths}
        for fut in as_completed(futures):
            dot_results.append((futures[fut], fut.result()))

    # ---------- Build HTML hierarchy from path metadata ----------
    hierarchy = {}
    for path, html in dot_results:
        meta = extract_path_metadata(path, base_dir=base_dir)
        insert_into_tree(hierarchy, meta, html, HIERARCHY_KEYS)
    dataset_html = render_tree(hierarchy, level=0)

    html_file = out_dir / fname
    with html_file.open("w") as f:
        f.write("<html><head><title>Spectra Gallery</title>\n")
        f.write("<style>\n")
        f.write(GALLERY_CSS)
        f.write("\n</style></head><body>\n")
        f.write(dataset_html)
        f.write("\n</body></html>\n")
    print(f"Saved dataset spectra gallery: {html_file}")
    return html_file

def create_localization_gallery(
    field_paths: List[Path],
    base_dir: Path,
    out_dir: Path,
    image_exts=(".png", ".jpg", ".jpeg"),
    max_workers: int = 8,
    fname: str = "localization_gallery.html"
) -> Path:
    base_dir = Path(base_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not field_paths:
        return

    def process_field(field_dir: Path) -> str:
        """
        Collect all images for a field, including image filter subfolders if present.
        Each image is labeled with its image filter name instead of a separate header.
        Returns a single HTML string for this field with image filter images in-line.
        """
        field_html = ['<div class="field_group">']  # container for the entire field
        # Images directly under field_dir (no image filter folder)
        direct_images = [img for img in sorted(field_dir.iterdir()) if img.is_file() and img.suffix.lower() in image_exts]
        if direct_images:
            field_html.append('<div class="image_filter_group">')
            for img in direct_images:
                rel_path = os.path.relpath(img, out_dir)
                field_html.append(
                    f'<div class="imgbox"><p>{img.name}</p>'
                    f'<img src="{rel_path}" loading="lazy"></div>'
                )
            field_html.append('</div>')  # close image_filter_group

        # Images under image filter subdirs
        filter_dirs = [d for d in sorted(field_dir.iterdir()) if d.is_dir()]
        for filter_dir in filter_dirs:
            images = [img for img in sorted(filter_dir.iterdir()) if img.suffix.lower() in image_exts]
            if not images:
                continue
            field_html.append('<div class="image_filter_group">')
            for img in images:
                rel_path = os.path.relpath(img, out_dir)
                field_html.append(
                    f'<div class="imgbox"><p>{filter_dir.name}</p>'
                    f'<img src="{rel_path}" loading="lazy"></div>'
                )
            field_html.append('</div>')  # close image_filter_group
        field_html.append('</div>')  # close field_group
        return "".join(field_html)
    
    # ---------- Process all fields in parallel ----------
    field_results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_field, f): f for f in field_paths}
        for fut in as_completed(futures):
            field_results.append((futures[fut], fut.result()))

    # ---------- Build hierarchy ----------
    hierarchy = {}
    for path, html_content in field_results:
        meta = extract_path_metadata(path, base_dir=base_dir)
        insert_into_tree(hierarchy, meta, html_content, HIERARCHY_KEYS)

    # ---------- Custom render tree ----------
    def render_localization_tree(node, level=0):
        html = []
        keys = list(node.keys())

        if "__items__" in keys:
            # Each item is already a string with image filter groups intact
            for item in node['__items__']:
                html.append(item)

        for key in sorted(k for k in keys if k != "__items__"):
            cls = CSS_CLASSES.get(HIERARCHY_KEYS[level], "group")
            html.append(f'<details class="{cls}"><summary>{key}</summary>\n')
            html.append(render_localization_tree(node[key], level+1))
            html.append("</details>\n")

        return "".join(html)

    dataset_html = render_localization_tree(hierarchy)

    # ---------- Save HTML ----------
    html_file = out_dir / fname
    with html_file.open("w") as f:
        f.write("<html><head><title>Localization Gallery</title>\n")
        f.write("<style>\n")
        f.write(GALLERY_CSS)
        f.write("\n</style></head><body>\n")
        f.write(dataset_html)
        f.write("\n</body></html>\n")

    print(f"Saved dataset localization gallery: {html_file}")
    return html_file

def compile_master_gallery(
    html_files,
    out_dir,
    fname="master_gallery.html",
    gallery_name="Master Gallery"
):
    os.makedirs(out_dir, exist_ok=True)
    html_parts = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        "<meta charset='UTF-8'>",
        f"<title>{gallery_name}</title>",
        f"<style>{GALLERY_CSS}</style>",
        "</head>",
        "<body>",
        f"<h1>{gallery_name}</h1>"
    ]
    for file_path in html_files:
        dataset_name = os.path.basename(os.path.dirname(file_path))

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        # ---- Strip outer HTML/body ----
        content = content.strip()
        content = re.sub(r"(?is)^.*?<body[^>]*>", "", content)
        content = re.sub(r"(?is)</body>.*$", "", content)
        # ---- Strip existing dataset <details> wrapper ----
        content = re.sub(
            r'(?is)^\s*<details[^>]*class="dataset"[^>]*>\s*<summary>.*?</summary>',
            '',
            content
        )
        content = re.sub(
            r'(?is)</details>\s*$',
            '',
            content
        )
        # ---- Rewrite image paths relative to master gallery ----
        def repl_img(m):
            orig_src = m.group(2)
            abs_img = os.path.normpath(os.path.join(os.path.dirname(file_path), orig_src))
            rel_img = os.path.relpath(abs_img, out_dir)
            return f'{m.group(1)}{rel_img}"'
        content = re.sub(r'(<img[^>]+src=")([^"]+)"', repl_img, content)
        # ---- Wrap once at master level ----
        html_parts.append(
            f'<details class="dataset">'
            f'<summary>{dataset_name}</summary>\n'
            f'{content.strip()}\n'
            f'</details>'
        )
    html_parts.extend(["</body>", "</html>"])
    out_file = os.path.join(out_dir, fname)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(html_parts))
    print(f"Master gallery saved to {out_file}")



def create_master_galleries(analysis_dir, html_dict: dict):
    for res_type, htmls in html_dict.items():
        if not htmls:
            continue
        compile_master_gallery(
            html_files=htmls,
            out_dir=analysis_dir,
            fname=f"master_{res_type}_gallery.html",
            gallery_name = f"Master {res_type} Gallery"
        )

def run_compilation(
    fields: list,
    analysis_dir: Path,
    compile_dirs: list[Path],
    compile_config: dict,
    file_patterns: dict,
    max_workers: int,
):
    all_htmls = defaultdict(list)
    all_summaries = []
    for compile_dir in compile_dirs:
        # here we should only process one dataset at a time
        dataset_fields = [f for f in fields if f.dataset == compile_dir.name]
        summary_dict, html_dict = compile_results(
            fields = dataset_fields,    # now it only compiles per dataset?
            base_dir = analysis_dir,
            out_dir = analysis_dir/compile_dir,
            compile_config = compile_config,
            file_patterns = file_patterns,
            max_workers = max_workers,
        )

        # no summaries to compile if gallery only
        if summary_dict:
            all_summaries.append(summary_dict)

        for res_type, htmls in html_dict.items():
            all_htmls[res_type].extend(htmls)
    return all_summaries, all_htmls


def summarize_group(g, max_rel_err = 0.5, fwhm_bounds=(0,5), bpf_fwhm=10):
    """ Summarize power series results into reduced df with 1 row per dot """
    # first, we should "clean" the group by dropping all NaNs or bad fits so we don't accidentally use "bad" results in the summary
    cols = ['peak1_center', 'peak1_center_stderr', 'peak1_fwhm', 'peak1_fwhm_stderr', 'peak1_area', 'peak1_area_stderr']
    id_dict = {}#{key: val for key, val in zip(id_keys, id_vals)}
    g = g[g.pump=='laser']
    g = g.dropna(subset=cols)
    if g.empty:
        # early return if no valid rows remain then use NaNs for that dot
        return pd.Series(id_dict | {'x_wvl':np.nan, 'x_wvl_err':np.nan, 'fwhm':np.nan, 'fwhm_err':np.nan, 'area':np.nan, 'area_err':np.nan, 'detected_peak':np.nan, 'selection_mode':'invalid_fits'})

    # print(np.max(g['peak1_fwhm_stderr']/g['peak1_fwhm']))

    # keep only data with reasonable peak fits
    g = g[g['peak1_fwhm_stderr'] / g['peak1_fwhm'] < max_rel_err]
    g = g[(g['peak1_fwhm']>np.min(fwhm_bounds)) & (g['peak1_fwhm']<np.max(fwhm_bounds))]
    if g.empty:
        # early return if no valid rows remain then use NaNs for that dot
        return pd.Series(id_dict | {'x_wvl': np.nan, 'x_wvl_err': np.nan, 'fwhm': np.nan, 'fwhm_err': np.nan, 'area':np.nan, 'area_err':np.nan, 'detected_peak': np.nan, 'selection_mode': 'invalid_fits'})
    
    # determine exciton wavelengths per detected peak (take average wvl of each detected peak)
    centers = (
        g.loc[g.groupby('detected_peak')['peak1_center_stderr'].idxmin()]
        [['peak1_area', 'peak1_area_stderr', 'detected_peak', 'peak1_center', 'peak1_center_stderr', 'dataset', 'grid', 'field', 'dot_id']]
        .reset_index(drop=True)
    )
    
    if centers.empty:
        return pd.Series(id_dict | {'x_wvl': np.nan, 'x_wvl_err': np.nan, 'fwhm': np.nan, 'fwhm_err': np.nan, 'area':np.nan, 'area_err':np.nan, 'detected_peak': np.nan, 'selection_mode': 'invalid_fits'})

    # 1. Determine the hardware filter boundaries
    if 'auto_manydots_Q3' in g.dataset.iloc[0]:
        bpf = int(g.dataset.iloc[0].strip('auto_manydots_Q3_XXXnmBPF'))
    else:
        bpf = 770 # Default fallback
        
    bpf_low = bpf - bpf_fwhm/2
    bpf_high = bpf + bpf_fwhm/2
    
    # Flag which peaks physically belong in this filter
    centers['in_band'] = centers['peak1_center'].between(bpf_low, bpf_high)

    # ====================================================================
    # NEW ROBUST HYBRID ASSIGNMENT: BPF Windowing + Multiplet Physics
    # ====================================================================
    
    if centers['in_band'].any():
        # Case A: We have valid peaks inside the filter window.
        # Find the brightest anchor ONLY among the in-band candidates.
        in_band_centers = centers[centers['in_band']]
        anchor_peak = in_band_centers.loc[in_band_centers['peak1_area'].idxmax()]
        mode_prefix = 'inband'
    else:
        # Case B: Absolute Fallback. The QD is totally out of band.
        # Find the peak physically closest to the BPF center to avoid grabbing distant stray traps.
        centers['dist_to_bpf'] = np.abs(centers['peak1_center'] - bpf)
        anchor_peak = centers.loc[centers['dist_to_bpf'].idxmin()]
        mode_prefix = 'outband_nearest'

    # Now apply the physics rule: Draw a tight multiplet around the chosen anchor
    tight_tol = 1.5 
    multiplet = centers[centers['peak1_center'].between(
        anchor_peak['peak1_center'] - tight_tol, 
        anchor_peak['peak1_center'] + tight_tol
    )]
    
    # Choose the highest energy (lowest wavelength) state within the isolated multiplet
    chosen = multiplet.sort_values('peak1_center', ascending=True).iloc[0]
    
    # Log the exact decision path for debugging
    if len(multiplet) > 1:
        mode = f'{mode_prefix}_multiplet_max_E'
    else:
        mode = f'{mode_prefix}_isolated'

    # ====================================================================
    
    # Calculate robust FWHM
    fwhm_candidates = g[(g['detected_peak'] == chosen['detected_peak']) & (g['peak1_fwhm_stderr']/g['peak1_fwhm']<1)]
    if not fwhm_candidates.empty:
        weights = 1 / fwhm_candidates['peak1_fwhm_stderr']**2
        fwhm_row = pd.Series({
            'peak1_fwhm': np.average(fwhm_candidates['peak1_fwhm'], weights=weights),
            'peak1_fwhm_stderr': np.sqrt(1 / weights.sum())  
        })
    else:
        fwhm_row = pd.Series({'peak1_fwhm': np.nan, 'peak1_fwhm_stderr': np.nan})

    return pd.Series(id_dict | {
        'x_wvl': chosen['peak1_center'],
        'x_wvl_err': chosen['peak1_center_stderr'],
        'fwhm': fwhm_row['peak1_fwhm'],
        'fwhm_err': fwhm_row['peak1_fwhm_stderr'],
        'area': chosen['peak1_area'],
        'area_err': chosen['peak1_area_stderr'],
        'detected_peak': int(chosen['detected_peak']),
        'selection_mode': mode
    })