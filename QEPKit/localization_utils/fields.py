import numpy as np
import pandas as pd
import pickle
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

# from skimage.filters import gaussian
from skimage import io, img_as_float, img_as_ubyte
from skimage.transform import SimilarityTransform
from skimage.filters import gaussian
from sklearn.cluster import KMeans, DBSCAN
from scipy.spatial.distance import cdist
from skimage.feature import blob_dog
from scipy.spatial import cKDTree

from ..fitting_utils import fit_result_to_dict, df_params_to_numpy
from .calibration import CalibrationModel
from .detection import get_template_matches
from .fitting import fit_all_gaussian2d, eval_gaussian2d_patchwise
from .utils import (
    create_dot_template,
    # create_corner_template,
    invert_y,
    normalize_coords,
    unnormalize_coords,
    sort_by_row,
    normalize_image_by_percentile,
    background_subtract
)
from functools import cached_property
from typing import Literal

# TODO
#  + "clear_cache() method to delete cached properties and enable re-compute"
#  + data validation on load
#  + store image paths instead of actual image (similar to calib_model)


class FieldLocalizer:
    """
    A class for self-contained field localization analysis
    This is compatible with expected use cases:
        1. Distortion-corrected positions via CalibrationModel
        2. Non-distortion corrected GDS positions via only an estimated SimilarityTransform
        3. Image-only position localization (e.g., from bulk field data)
    """
    def __init__(
        self,
        qd_image: np.ndarray = None,
        fid_image: np.ndarray = None,
        image_transform: dict = None,
        name: str = None,
        calibration_model: CalibrationModel = None,
        ideal_fid_pitch: int = 2.5,     
        ideal_fid_jump: int = 50,
        qd_roi_size: int = 30,
        fid_roi_size: int = 30,
        model_spec: str = 'gaussian2d',
        pre_selection_df: pd.DataFrame = None,
        pre_selection_filters: dict = None,
        mode: Literal['fiducial', 'pseudo', 'bulk'] = 'fiducial',
        # pseudo_mode: bool = False,
    ):
        self.qd_image = qd_image
        self.fid_image = fid_image
        self.name = name
        self.calib = calibration_model  # this can be None
        self.ideal_fid_pitch = ideal_fid_pitch
        self.ideal_fid_jump = ideal_fid_jump
        self.qd_roi_size = qd_roi_size
        self.fid_roi_size = fid_roi_size
        self.model_spec = model_spec
        self.mode = mode
        # self.pseudo_mode = pseudo_mode

        # this here for QD fields with 'filtered_dots.csv'
        self.pre_selection_df = pre_selection_df
        if self.pre_selection_df is None and self.qd_image is not None:
            # assign some default pre-selection
            if pre_selection_filters is None:
                pre_selection_filters = dict(min_sigma=4, max_sigma=6, sigma_ratio=1.6, threshold=0.0025, overlap=0.1, n_dots=10, brightness_range=(75,100), min_distance=50)
            self.pre_selection_df = self._create_pre_selection_df(image=self.qd_image, **pre_selection_filters)
        self.calib_model_path = None#self.calib.model_path
        
    # fiducial coordinates
    @cached_property
    def fid_fit_results(self):
        if self.mode != 'bulk':
            return self._detect_and_fit_fiducials(image=self.fid_image, model_spec=self.model_spec, roi_size=self.fid_roi_size)
        else:
            return None
    @cached_property
    def ideal_fid_coords(self):
        if self.mode != 'bulk':
            # coords = self._get_ideal_fid_coords(pitch=self.ideal_fid_pitch, jump=self.ideal_fid_jump)
            coords = self._trim_ideal_fid_coords(ideal_fid_coords=self.init_ideal_fid_coords, image_fid_coords=self.image_fid_coords)
            return coords
        else:
            return None
    
    @cached_property
    def image_fid_coords(self):
        if self.mode != 'bulk':
            coords = self._get_image_fid_coords(fit_results=self.fid_fit_results)
            return self._get_sorted_image_fid_coords(coords=coords)
        else:
            return None
    
    @cached_property
    def ideal_image_fid_coords(self):
        if self.mode != 'bulk':
            coords = self.gds_tform.inverse(self.ideal_fid_coords)
            coords = invert_y(coords, image_height=self.fid_image.shape[0])
            return coords
        else:
            return None
    
    @cached_property
    def init_ideal_fid_coords(self):
        """
        The FULL ideal fid coordinates in GDS frame
        """
        if self.mode != 'bulk':
            coords = self._get_ideal_fid_coords(pitch=self.ideal_fid_pitch, jump=self.ideal_fid_jump)
            return coords
        else:
            return None

    @cached_property
    def corr_image_fid_coords(self):
        if self.mode != 'bulk':
            return self._get_corr_image_coords(coords=self.image_fid_coords, calib=self.calib)
        else:
            return None
    @cached_property
    def gds_fid_coords(self):
        if self.mode != 'bulk':
            return self._convert_coords_to_gds(coords=self.corr_image_fid_coords)
        else:
            return None

    # emitter coordinates
    @cached_property
    def qd_fit_results(self):
        return self._detect_and_fit_qds(image=self.qd_image, roi_size=self.qd_roi_size, model_spec=self.model_spec)
    @cached_property
    def image_qd_coords(self):
        return self._get_image_qd_coords(fit_results=self.qd_fit_results)
    
    @cached_property
    def corr_image_qd_coords(self):
        if self.mode != 'bulk':
            return self._get_corr_image_coords(coords=self.image_qd_coords, calib=self.calib)
        else:
            return None
    @cached_property
    def gds_qd_coords(self):
        if self.mode != 'bulk':
            return self._convert_coords_to_gds(coords=self.corr_image_qd_coords)
        else:
            return None

    # other properties
    @cached_property
    def gds_tform(self):
        if self.mode != 'bulk':
            return self._estimate_gds_tform(src=self.corr_image_fid_coords, dst=self.ideal_fid_coords)
        else:
            return None
    @cached_property
    def field_bounds(self):
        # TODO: this doesn't have to be fiducial dependent...
        if self.mode != 'bulk':
            return self._get_field_bounds(fid_coords=self.image_fid_coords)
        else:
            return None

    def run(self):
        # run everything upfront, propertys assigned None when invalid (e.g., no fiducial-related result for 'bulk' mode)
        # assume this should always exist?
        _ = self.image_qd_coords

        # attempt transforms+corrections
        try:
            _ = self.image_fid_coords
            _ = self.ideal_fid_coords
            _ = self.gds_tform
            _ = self.gds_fid_coords
            _ = self.gds_qd_coords
        except Exception as e:
            # if failed, we assign invalid gds coordinates
            self.qd_gds_coords = None
        # update the qd coord dataframe with gds positions
        # so, when saved, we have a single truth for compilation
        if self.gds_qd_coords is not None:
            self.qd_fit_results['x_um'] = self.gds_qd_coords[:,0]
            self.qd_fit_results['y_um'] = self.gds_qd_coords[:,1]
        else:
            self.qd_fit_results['x_um'] = np.nan
            self.qd_fit_results['y_um'] = np.nan

    def to_dict(self):
        """
        A method to convert class properties to dictionary
        Save all the "expensive" derived data involving fitting and transform estimation
        Cheaper calculations can be re-run
        """
        return {
            "name": self.name,
            "mode": self.mode,
            # save paths to these images for efficiency
            "fid_image": self.fid_image,
            "qd_image": self.qd_image,
            "gds_tform": self.gds_tform,
            "qd_fit_results": self.qd_fit_results,
            "fid_fit_results": self.fid_fit_results,
            "pre_selection_df": self.pre_selection_df,
            "calib_model_path": str(self.calib.model_path) if self.calib else None,
                        # don't save residuals here, we can easily compute with fiducial positions and gds_tform
            # "corr_residuals": self.get_fid_residuals(stage='corrected', units='nm'),
            # "uncorr_residuals": self.get_fid_residuals(stage='uncorrected', units='nm'),
        }
    
    def save(self, path, keys=None):
        """
        Saves dictionary of relevant calibration model data
        """
        with open(path, "wb") as f:
            full_dict = self.to_dict()
            if keys is None:
                pickle.dump(full_dict, f)
            else:
                partial_dict = {k: full_dict[k] for k in keys if k in full_dict}
                pickle.dump(partial_dict, f)

    @classmethod
    def from_dict(cls, data):
        """
        Creates a class instance from data dictionary
        """
        obj = cls()
        for key, value in data.items():
            if key in ['fid_image', 'qd_image'] and value is not None:
                value = np.array(value, dtype=np.uint16)
            object.__setattr__(obj, f"{key}", data[key])
        return obj
    
    @classmethod
    def load(cls, path):
        """
        Loads pickle file dictionary of class data
        """
        with open(path, "rb") as f:
            data = pickle.load(f)
            obj = cls.from_dict(data)
        # verify calib model exists in order to load
        if data['calib_model_path'] is not None and Path(data['calib_model_path']).exists():
        # if ~np.isnan(data['calib_model_path']):
            calib = CalibrationModel.load(data["calib_model_path"])
            obj.calib = calib
        else:
            obj.calib = None
        return obj

    def get_fid_residuals(self, stage='uncorrected', units='nm'):
        """
        Returns corrected or uncorrected fiducial residuals in specified units
        First calculates residuals in image coordinates, then scales to nm/um from GDS transform
        """
        # nothing to compute if bulk mode
        if self.mode=='bulk':
            return None
        if stage == 'uncorrected':
            src = self.image_fid_coords
            dst = self.ideal_image_fid_coords
        elif stage == 'corrected':
            src = self.corr_image_fid_coords
            dst = self.ideal_image_fid_coords
        res = src - dst
        if units == 'px':
            sf = 1
        elif units == 'um':
            sf = self.gds_tform.scale
        elif units == 'nm':
            sf = 1e3*self.gds_tform.scale
        return sf*res

    def plot_residual_field(
        self,
        ax=None,
        image=None,
        stage='uncorrected',
        cmap='gray',
        color='r'
    ):
        """
        Plots a quiver plot of corrected or uncorrected residuals with optional overlay of calibration image
        """
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        x, y = self.image_fid_coords[:,0], self.image_fid_coords[:,1]
        res = self.get_fid_residuals(stage=stage, units='px')

        # IMPORTANT! because residuals were calculated in image coordinate frame
        # y-component must be inverted here due to matplotlib's quiver assuming +y=upward
        if stage == 'uncorrected':
            scale = 10
        elif stage =='corrected':
            scale = 2
        u, v = res[:,0], -res[:,1]
        if image is None:
            ax.quiver(x,y,u,v, color=color)
        else:
            ax.quiver(x, y, u, v, color=color, scale=scale, width=3e-3)
            ax.imshow(image, cmap=cmap)
        return fig, ax

    def plot_residual_hist(
        self,
        nbins=20,
        ax=None,
        stage='uncorrected',
        alpha=0.5,
        units='nm'
    ):
        """
        Plots a histogram of corrected or uncorrected x/y residuals
        """
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        res = self.get_fid_residuals(stage=stage, units=units)
        res_x, res_y = res[:,0], res[:,1]
        bins = np.linspace(np.min([res_x, res_y]), np.max([res_x, res_y]), nbins)
        ax.hist(res_x, bins=bins, alpha=alpha, facecolor='blue', label='x', edgecolor='k')
        ax.hist(res_y, bins=bins, alpha=alpha, facecolor='red', label='y', edgecolor='k')
        ax.legend()
        return fig, ax

    def plot_fit_contours(
        self,
        kind='both',
        ax=None,
        fid_cmap='inferno',
        qd_cmap='viridis',
        levels=5,
        alpha=1.0
    ):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        if kind in ['qd', 'both']:
            ax = self._plot_fit_contours(ax=ax, fit_results=self.qd_fit_results, cmap=qd_cmap, levels=levels, alpha=alpha)
        if kind in ['fid', 'both']:
            ax = self._plot_fit_contours(ax=ax, fit_results=self.fid_fit_results, cmap=fid_cmap, levels=levels, alpha=alpha)
        return fig, ax

    def plot_field_bounds(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        xmin, xmax = np.min(self.field_bounds[0]), np.max(self.field_bounds[0])
        ymin, ymax = np.min(self.field_bounds[1]), np.max(self.field_bounds[1])
        ax.hlines(y=[ymin, ymax], xmin=xmin, xmax=xmax, ls='--', color='k')
        ax.vlines(x=[xmin, xmax], ymin=ymin, ymax=ymax, ls='--', color='k')
        return fig, ax

    def plot_super_field(self, ax=None, pl_image=None, vis_image=None, fid_cmap='gray', qd_cmap='hot', qd_norm=(75,99.5), fid_norm=(90,99.9)):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()

        if pl_image is None: pl_image = self.qd_image
        if vis_image is None: vis_image = self.fid_image
        overlay = self._merge_images(qd_image=pl_image, fid_image=vis_image, qd_cmap=qd_cmap, fid_cmap=fid_cmap, qd_norm=qd_norm, fid_norm=fid_norm)
        ax.imshow(overlay)
        return fig, ax
    
    def annotate_dots(self, ax=None, qd_color='cyan', pseudo_color='white', show_number=True, alpha=1, lw=1):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        for did, x,y, is_pseudo in self.qd_fit_results[['dot_id', 'x0', 'y0', 'is_pseudo']].values:
            color = pseudo_color if is_pseudo else qd_color
            circle = Circle((x,y), radius=15, edgecolor=color, facecolor='none', linewidth=lw, alpha=alpha)
            ax.add_patch(circle)
            if show_number:
                ax.text(s=f"{int(did)}", x=x+20, y=y-20, color=color, fontweight='bold', alpha=alpha)
        return fig, ax

    ###############################
    ####### private methods #######
    ###############################
    def _select_overlay_image(self, kind, fid_cmap='gray', qd_cmap='magma'):
        if self.mode=='pseudo':        
            return self.fid_image
        if kind == 'qd':
            return self.qd_image
        elif kind == 'fid':
            return self.fid_image
        elif kind == 'both':
            overlay = self._merge_images(qd_image=self.qd_image, fid_image=self.fid_image, qd_cmap=qd_cmap, fid_cmap=fid_cmap)
            return overlay
        else:
            return None

    def _merge_images(self, qd_image, fid_image, qd_cmap='magma', fid_cmap='gray', qd_norm=(75,99.5), fid_norm=(90,99.9)):
        from matplotlib.cm import get_cmap
        from matplotlib.colors import LinearSegmentedColormap
        if qd_image is not None:
            qd_img = img_as_float(qd_image)
            qd_img = background_subtract(qd_img, 60)
            qd_img = normalize_image_by_percentile(qd_img, lower=np.min(qd_norm), upper=np.max(qd_norm))
            qd_cmap = get_cmap(qd_cmap)
            qd_cmap = LinearSegmentedColormap.from_list("qd_cmap", qd_cmap(np.linspace(0.0, 0.75, 256)))
            qd_rgb = qd_cmap(qd_img)[..., :3]
        fid_img = img_as_float(fid_image)
        fid_img_blur = gaussian(fid_image, sigma=10)
        fid_img = fid_img-fid_img_blur
        fid_img = background_subtract(fid_img, 60)
        fid_img = normalize_image_by_percentile(fid_img, lower=np.min(fid_norm), upper=np.max(fid_norm))
        fid_cmap = get_cmap(fid_cmap)
        # trim cmap range so both max colors aren't similar shade of white
        fid_rgb = fid_cmap(fid_img)[..., :3]
        if qd_image is not None:
            overlay = np.clip(fid_rgb*1 + qd_rgb*1, 0, 1)
        else:
            overlay = np.clip(fid_rgb*1, 0, 1)
        return overlay

    def _plot_fit_contours(self, ax, fit_results, cmap, levels, alpha=1.0):
        # y, x = np.indices(self.fid_image.shape)
        fit_data = eval_gaussian2d_patchwise(self.fid_image.shape[1],
                                             self.fid_image.shape[0],
                                             *df_params_to_numpy(fit_results))
        fit_data[fit_data<1e-5] = np.nan
        ax.contour(fit_data, cmap=cmap, levels=levels, alpha=alpha)
        return ax
    
    def _get_field_bounds(self, fid_coords):
        kmeans = KMeans(n_clusters=4, n_init='auto').fit(fid_coords)
        centroids = kmeans.cluster_centers_
        sorted_y = centroids[np.argsort(centroids[:, 1])]
        top_two = sorted_y[:2]
        bottom_two = sorted_y[2:]
        top_left, top_right = top_two[np.argsort(top_two[:, 0])]
        bottom_left, bottom_right = bottom_two[np.argsort(bottom_two[:, 0])]
        xmin = np.mean([top_left[0], bottom_left[0]])
        xmax = np.mean([top_right[0], bottom_right[0]])
        ymin = np.mean([bottom_left[1], bottom_right[1]])
        ymax = np.mean([top_left[1], top_right[1]])
        # small pad from corner centers to get field interior
        field_bounds = [(xmin+20, xmax-20), (ymax+20, ymin-20)]
        return field_bounds
        
    def _get_image_fid_coords(self, fit_results):
        x, y = fit_results.x0.values, fit_results.y0.values
        coords = np.column_stack([x, y])
        return coords

    def _get_sorted_image_fid_coords(self, coords):
        # must order points correctly, especially when large sample rotation is present
        if self.calib is not None:
            # if we have calibration data, use that?
            indices = self.calib._get_rotation_ordered_indices(coords=coords)
        else:
            # for now, copied method from calib version, just used fiducials to estimate rotation
            indices = self._get_rotation_ordered_indices(coords=coords)
        # indices = self._get_rotation_ordered_indices(coords=coords)
        return coords[indices]

    def _get_rotation_ordered_indices(self, coords):
        """
        Returns indices of rotation-sorted image coordinates
        e.g.., sorted = image_fid_coords[indices] is row-major sorted fid coordinates
        """
        sim_tform = self._get_coarse_sim_tform(image_coords=coords, ideal_coords=self.init_ideal_fid_coords)
        # sim_tform = self._get_coarse_sim_tform(image_coords=coords,
        #                                        ideal_coords=self.init_ideal_grid_coords)
        rot_tform = SimilarityTransform(rotation=sim_tform.rotation)
        center = np.mean(coords, axis=0)
        rot_coords = rot_tform(coords-center)+center
        sorted_rot_coords = sort_by_row(rot_coords, thresh=10, ascending=True)
        tree = cKDTree(rot_coords)
        _, indices = tree.query(sorted_rot_coords, k=1)
        return indices

    def _get_coarse_sim_tform(self, image_coords, ideal_coords):
        """
        Helper for point sorting of rotated grid images.
        Estimates SimilarityTransform using 4 corner points
        """
        # corners of imaged grid
        image_corners = self._get_corner_points(coords=image_coords)
        image_corners = sort_by_row(image_corners, ascending=True, thresh=100)
        image_corners_inv = invert_y(image_corners, image_height=self.fid_image.shape[0])
        image_corners_inv = sort_by_row(image_corners_inv, ascending=False, thresh=100)

        # estimate a rough transform using the corner points of full ideal grid
        ideal_corners = self._get_corner_points(coords=ideal_coords)
        ideal_corners = sort_by_row(ideal_corners, ascending=False, thresh=1)
        sim_tform = SimilarityTransform()
        sim_tform.estimate(src=ideal_corners, dst=image_corners_inv)
        return sim_tform

    def _get_corner_points(self, coords):
        center = np.mean(coords, axis=0)
        # so, old method of 4 furthest points fails if missing corner dots skews centroid
        # instead get further point in each quadrant
        quadrants = [[] for _ in range(4)]
        dists = [[] for _ in range(4)]
        for pt in coords:
            dx, dy = pt-center
            dist = np.linalg.norm(pt-center)
            if dx >= 0 and dy < 0:      # upper-right
                q = 0
            elif dx < 0 and dy < 0:     # upper-left
                q = 1
            elif dx < 0 and dy >= 0:    # lower-left
                q = 2
            else:                       # lower-right
                q = 3
            quadrants[q].append(pt)
            dists[q].append(dist)
        corners = []
        for q_pts, q_dists in zip(quadrants, dists):
            if q_pts:
                corners.append(q_pts[np.argmax(q_dists)])
            else:
                corners.append(None)  # or skip/raise depending on tolerance
        return np.array(corners)


    def _get_ideal_fid_coords(self, pitch, jump):
        local_offsets = np.array([
            [i*pitch, j*pitch]
            for j in [+1,0,-1]
            for i in [-1,0,1]
        ])
        centers = np.array([
            [-jump/2, jump/2],
            [jump/2, jump/2],
            [jump/2, -jump/2],
            [-jump/2, -jump/2]
        ])
        coords = np.vstack([local_offsets+center for center in centers])
        coords = sort_by_row(coords=coords, thresh=0.5, ascending=False)
        return coords
    
    def _trim_image_fid_coords(self, coords, eps=100, min_samples=4, exclude_border=100):
        """
        detects 4 strongest clusters and removes any isolated dots from coordinate list
        e.g. pseudo dots not part of the 3x3 corners
        """
        h, w = self.fid_image.shape[:2]
        x = coords[:, 0]
        y = coords[:, 1]
        border_mask = (
            (x >= exclude_border) &
            (x <= w - exclude_border) &
            (y >= exclude_border) &
            (y <= h - exclude_border)
        )
        coords = coords[border_mask]
        db = DBSCAN(eps=eps, min_samples=min_samples).fit(coords)
        labels = db.labels_
        unique_labels = set(labels)
        # Retain only the 4 largest clusters (should correspond to 4 corner groups)
        cluster_sizes = [(label, np.sum(labels == label)) for label in unique_labels if label != -1]
        sorted_clusters = sorted(cluster_sizes, key=lambda x: -x[1])[:4]
        valid_labels = [label for label, _ in sorted_clusters]
        # Mask of points in the 4 largest clusters
        mask = np.isin(labels, valid_labels)
        filtered_coords = coords[mask]
        return filtered_coords

    def _trim_ideal_fid_coords(self, image_fid_coords, ideal_fid_coords):
        """
        Compares ideal fiducials to the imaged set to remove and missing points from the ideal set
        e.g., If missing fiducial in image, ideal grid will have that one removed

        This is not flawless by any means, but it works most of the time if missing a few fiducials
        """
        # this should really estimate a similarity transform from detected fiducials if we don't have calibration estimate
        if self.calib is None:
            # estimate ssimilarity transfrom in a smart way (e.g., 4 outer most fiducial dots, or 4 inner most?)
            return ideal_fid_coords
        # coords = self.ideal_fid_coords
        # image_coords = self.image_fid_coords
        # if missing coord from image, remove corresponding one from ideal set
        if len(image_fid_coords)<36:
            ideal_image_coords = invert_y(self.calib.similarity_tform(ideal_fid_coords), image_height=self.fid_image.shape[0])
            ideal_mean = np.mean(ideal_image_coords, axis=0)
            image_mean = np.mean(image_fid_coords, axis=0)
            # image_mean = np.array(self.fid_image.shape)/2   # if fits are bad, centroid fails
            ideal_image_coords = ideal_image_coords + (image_mean-ideal_mean)
            dist_matrix = cdist(image_fid_coords, ideal_image_coords)
            best_matches = np.argmin(dist_matrix, axis=1)
            all_ideal_indices = set(range(len(ideal_image_coords)))
            detected_indices = set(best_matches)
            missing_indices = sorted(all_ideal_indices - detected_indices)
            filtered_coords = np.delete(ideal_fid_coords, missing_indices, axis=0)

            # if the filtering did not correctly identify, try again with other mean version
            if len(filtered_coords)==len(image_fid_coords):
                return filtered_coords
            else:
                # image_mean = np.mean(image_fid_coords, axis=0)
                ideal_image_coords = invert_y(self.calib.similarity_tform(ideal_fid_coords), image_height=self.fid_image.shape[0])
                image_mean = np.array(self.fid_image.shape)/2   # if fits are bad, centroid fails
                ideal_image_coords = ideal_image_coords + (image_mean-ideal_mean)
                dist_matrix = cdist(image_fid_coords, ideal_image_coords)
                best_matches = np.argmin(dist_matrix, axis=1)
                all_ideal_indices = set(range(len(ideal_image_coords)))
                detected_indices = set(best_matches)
                missing_indices = sorted(all_ideal_indices - detected_indices)
                filtered_coords = np.delete(ideal_fid_coords, missing_indices, axis=0)
                return filtered_coords
        else:
            return ideal_fid_coords

    def _estimate_gds_tform(self, src, dst):
        # Maps corrected fiducials --> GDS fiducials
        src = invert_y(src, image_height=self.fid_image.shape[0])
        sim_tform = SimilarityTransform()
        sim_tform.estimate(src, dst)
        return sim_tform

    def _get_corr_image_coords(self, coords, calib):
        # Applies correction if it exists, otherwise just returns original image coords
        if calib is None:
            return coords
        else:
            coords = invert_y(coords, image_height=self.fid_image.shape[0])
            coords = normalize_coords(coords, mean=calib.mean, scale=calib.scale)
            coords = calib.correction_tform(coords)
            coords = unnormalize_coords(coords, mean=calib.mean, scale=calib.scale)
            coords = invert_y(coords, image_height=self.fid_image.shape[0])
            return coords

    def _convert_coords_to_gds(self, coords):
        coords = invert_y(coords, image_height=self.fid_image.shape[0])
        coords = self.gds_tform(coords)
        return coords

    def _detect_and_fit_fiducials(self, image, model_spec, roi_size):
        # generate template from default args if None
        # corner_template = create_corner_template(shape=(100,100), um_per_px=0.1, pitch_um=2.5, sigma_x=5, sigma_y=5)
        # dot_template = create_dot_template(shape=(31,31), A=1, sigma_x=5, sigma_y=3., offset=0.5)
        
        dot_template = create_dot_template(shape=(31,31), A=1, sigma_x=5, sigma_y=3, offset=0)

        # this for good images
        # dot_template = create_dot_template(shape=(31,31), A=1, sigma_x=4.5, sigma_y=4.5, offset=0)
        # dot_template = create_dot_template(shape=(30,30), A=1, sigma_x=2.5, sigma_y=2.5, offset=0)

        # any image blur here? does it improve robustness?
        # YES!! image smooth improved reliability with higher threshold on template match
        # image_blur = gaussian(image, 2)
        # we over-detect here and trim to expected 36
        coords = get_template_matches(image, dot_template, n=100, thresh=0.8) #0.8  # looking for 36 fiducial dots
        coords = sort_by_row(coords=coords, thresh=10, ascending=True)
        coords = self._trim_image_fid_coords(coords, eps=50, min_samples=4, exclude_border=10)    # was 50
        # good version:
        # coords = self._trim_image_fid_coords(coords, eps=50, min_samples=8, exclude_border=100)    # was 50

        fit_results = fit_all_gaussian2d(image, coords=coords, roi_size=roi_size)
        fit_dicts = []
        for result in fit_results:
            # print(result.covar)
            if result.covar is None:
                # print('bad covar')
                continue   # ignore the dot if bad fit
            fit_dict = fit_result_to_dict(result, model_spec=model_spec)
            fit_dict['model_spec'] = model_spec
            fit_dicts.append(fit_dict)
        results_df = pd.DataFrame(fit_dicts)

        # drop invalid data points
        check_cols = ['sigma_x', 'sigma_y']
        results_df = results_df[~(results_df[check_cols]>7).any(axis=1)].reset_index(drop=True)
        return results_df
    
    def _detect_and_fit_qds(self, image, roi_size, model_spec):
        """ Coordinator to run detection and fitting of real and/or pseudo QDs"""
        # detect and fit pre-selected real QDs
        # pre-selection df is either provided or created on init
        if self.qd_image is not None:
            real_qds = self._fit_selected_qds(image=self.qd_image, df=self.pre_selection_df, roi_size=roi_size, model_spec=model_spec)
            real_qds['is_pseudo'] = False
        else:
            real_qds = pd.DataFrame()

        # if pseudo dots, detect and fit those too
        if self.mode == 'pseudo':
            pseudo_qds = self._detect_and_fit_pseudo_qds(image=self.fid_image, roi_size=roi_size, model_spec=model_spec)
            pseudo_qds['is_pseudo'] = True
            return pd.concat([real_qds, pseudo_qds], ignore_index=True)
        else:
            return real_qds
        # return corresponding qd fit dataframe
        # return real_qds if not self.pseudo_mode else pd.concat([real_qds, pseudo_qds], ignore_index=True)
        
    def _create_pre_selection_df(self, image, min_sigma=4, max_sigma=6, sigma_ratio=1.6, threshold=0.25, overlap=0.1, n_dots=10, brightness_range=(90, 99.9), min_distance=10):
        """
        If no pre-selection dataframe is provided, create one by detecting & filtering dots in the QD image
        """
        from skimage.feature import blob_log
        # snapshot of raw image so pixel intensity is extract correctly
        image_raw = image.copy()
        # for good blob detection, first smooth image to remove noise
        image = gaussian(image, sigma=2)
        # then, normalize by percentile for improved contrast        
        image = normalize_image_by_percentile(image, lower=1, upper=99.9)
        # dots = blob_log(image, min_sigma=min_sigma, max_sigma=max_sigma,num_sigma=3, threshold=threshold, overlap=overlap)
        dots = blob_dog(image, min_sigma=min_sigma, max_sigma=max_sigma, sigma_ratio=sigma_ratio, threshold=threshold, overlap=overlap)
        dots_df = pd.DataFrame(dots, columns=['y','x','r'])
        dots_df['pixel_intensity'] = [image_raw[int(y), int(x)] for y,x in zip(dots_df['y'], dots_df['x'])]
        full_intensities = dots_df['pixel_intensity'].values
        low_cut, high_cut = np.percentile(full_intensities, [np.min(brightness_range), np.max(brightness_range)])
        dots_df = self._filter_by_bounds(dots_df=dots_df, field_bounds=self.field_bounds) if self.field_bounds is not None else dots_df
        dots_df = self._filter_by_proximity(dots_df=dots_df, min_dist=min_distance)
        dots_df = dots_df.query('pixel_intensity >= @low_cut and pixel_intensity <= @high_cut').copy()
        if n_dots is not None:
            dots_df = self._select_brightest_N_dots(dots_df=dots_df, n=n_dots).reset_index(drop=True)
        dots_df = dots_df.sort_values('pixel_intensity', ascending=False).reset_index(drop=True)
        dots_df['dotid'] = dots_df.index    # assign dot id column 
        self.pre_selection_df = dots_df
        return dots_df

    # TESTING RL deconvolution to help resolve nearby PSFs for improved detection
    # def _create_pre_selection_df(self, image, min_sigma=4, max_sigma=6, sigma_ratio=1.6, threshold=0.25, overlap=0.1, n_dots=10, brightness_range=(90, 99.9), min_distance=10, deconv_iters=15):
    #     """
    #     If no pre-selection dataframe is provided, create one by detecting & filtering dots in the QD image
    #     """
    #     from skimage.feature import blob_dog
    #     from skimage.restoration import richardson_lucy  # <-- IMPORT DECONVOLUTION
        
    #     # Snapshot of raw image so pixel intensity is extracted correctly later
    #     image_raw = image.copy()
        
    #     # --- NEW DECONVOLUTION BLOCK ---
    #     # 1. Create an idealized Point Spread Function (PSF) kernel
    #     # We use a kernel size of 15x15 and a width matching your expected min_sigma
    #     kernel_size = 15
    #     x = np.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1)
    #     xx, yy = np.meshgrid(x, x)
    #     psf = np.exp(-(xx**2 + yy**2) / (2 * (min_sigma**2)))
    #     psf = psf / np.sum(psf)  # Normalize so energy is conserved
        
    #     # 2. Convert image to [0.0, 1.0] float for the math to work properly
    #     img_float = img_as_float(image)
        
    #     # 3. Apply Richardson-Lucy Deconvolution
    #     # This sharpens overlapping PSFs into distinct, narrower peaks
    #     image = richardson_lucy(img_float, psf, num_iter=deconv_iters)
    #     # -------------------------------

    #     # We can drop the sigma here down to 1 (or remove entirely) 
    #     # because the RL deconvolution already processed the image, 
    #     # but a slight blur helps smooth out any noise artifacts the RL introduced.
    #     image = gaussian(image, sigma=1) 
        
    #     # Normalize by percentile for improved contrast        
    #     image = normalize_image_by_percentile(image, lower=1, upper=99.9)
        
    #     # Run standard detection
    #     dots = blob_dog(image, min_sigma=min_sigma, max_sigma=max_sigma, sigma_ratio=sigma_ratio, threshold=threshold, overlap=overlap)
    #     dots_df = pd.DataFrame(dots, columns=['y','x','r'])
        
    #     # Pull the true, un-deconvolved raw intensities
    #     dots_df['pixel_intensity'] = [image_raw[int(y), int(x)] for y,x in zip(dots_df['y'], dots_df['x'])]
        
    #     if dots_df.empty:
    #         self.pre_selection_df = dots_df
    #         return dots_df
            
    #     full_intensities = dots_df['pixel_intensity'].values
    #     low_cut, high_cut = np.percentile(full_intensities, [np.min(brightness_range), np.max(brightness_range)])
        
    #     dots_df = self._filter_by_bounds(dots_df=dots_df, field_bounds=self.field_bounds) if self.field_bounds is not None else dots_df
    #     dots_df = self._filter_by_proximity(dots_df=dots_df, min_dist=min_distance)
    #     dots_df = dots_df.query('pixel_intensity >= @low_cut and pixel_intensity <= @high_cut').copy()
        
    #     if n_dots is not None:
    #         dots_df = self._select_brightest_N_dots(dots_df=dots_df, n=n_dots).reset_index(drop=True)
            
    #     dots_df = dots_df.sort_values('pixel_intensity', ascending=False).reset_index(drop=True)
    #     dots_df['dotid'] = dots_df.index    
        
    #     self.pre_selection_df = dots_df
    #     return dots_df

    def _filter_by_bounds(self, dots_df, field_bounds):
        """
        Removes dots outside the specified field bounds [(xmin, xmax), (ymin, ymax)].
        """
        (xmin, xmax), (ymin, ymax) = field_bounds
        return dots_df[(dots_df['x']>=xmin) & (dots_df['x']<=xmax) & (dots_df['y']>=ymin) & (dots_df['y']<=ymax)].copy()

    # def _filter_by_proximity(self, dots_df, min_dist=10):
    #     coords = dots_df[['y', 'x']].values
    #     tree = cKDTree(coords)
    #     # Query neighbors within min_dist
    #     neighbors = tree.query_ball_tree(tree, r=min_dist)
    #     # A dot is isolated if the only neighbor is itself
    #     isolated_mask = [len(n) == 1 for n in neighbors]
    #     return dots_df[isolated_mask].copy()

    # TESTING a new version of proximity filter
    def _filter_by_proximity(self, dots_df, min_dist=2):
        """
        Removes identical duplicate detections (non-maximum suppression).
        Keeps the brightest dot if multiple are found within min_dist.
        """
        if dots_df.empty:
            return dots_df
            
        # Ensure it is sorted by intensity descending so the first one we see is the brightest
        dots_df = dots_df.sort_values('pixel_intensity', ascending=False).reset_index(drop=True)
        coords = dots_df[['y', 'x']].values
        tree = cKDTree(coords)
        
        pairs = tree.query_pairs(r=min_dist)
        
        indices_to_drop = set()
        for i, j in pairs:
            # Drop the higher index (which is the dimmer dot because we sorted)
            indices_to_drop.add(max(i, j))
            
        return dots_df.drop(index=list(indices_to_drop)).copy()

    def _select_brightest_N_dots(self, dots_df, n=10):
        return dots_df.nlargest(n, 'pixel_intensity').copy()

    def _fit_selected_qds(self, image, df, roi_size, model_spec):
        """
        Important! `fit_all_gaussian2d` expects (y,x) list of coordinates
        """
        df.columns = df.columns.str.lower() # standardize to lower case naming
        dot_coords = np.array([(y,x) for x,y in zip(df.x.values, df.y.values)])

        # IMPORTANT!! if passing existing selection df, make sure coordinates were flipped already!
        fit_results = fit_all_gaussian2d(image, dot_coords, roi_size=roi_size)
        fit_dicts = []

        # try to accept any type of "dot id" column name for legacy data
        dot_id_cols = ['dot_id', 'dotid', 'emitter_id']
        dot_id_col = [name for name in self.pre_selection_df.columns if name in dot_id_cols][0]

        for i, result in enumerate(fit_results):
            fit_dict = fit_result_to_dict(result, model_spec=model_spec)
            fit_dict['model_spec'] = model_spec
            fit_dict['dot_id'] = int(self.pre_selection_df[self.pre_selection_df[dot_id_col]==i][dot_id_col].item())
            
            # add pixel intensity col if not present
            # how should pixel intensity be computed here?
            if 'pixel_intensity' not in self.pre_selection_df.columns.tolist():
                # intensities = [self.qd_image[y,x] for y,x in self.qd_coords]
                # fit_dict['pixel_intensity'] = [image[int(y), int(x)] for y,x in dot_coords]
                fit_dict['pixel_intensity'] = int(image[int(dot_coords[i][0]), int(dot_coords[i][1])])
            else:
                # adding this here, is it backward compatible with old pyQD data? 
                fit_dict['pixel_intensity'] = int(self.pre_selection_df[self.pre_selection_df[dot_id_col]==i]['pixel_intensity'].item())
                
            fit_dicts.append(fit_dict)
        results_df = pd.DataFrame(fit_dicts)
        return results_df

    def _detect_and_fit_pseudo_qds(self, image, roi_size, model_spec):
        dot_template = create_dot_template(shape=(30,30))
        if self.field_bounds is None:
            x_bounds = (0, image.shape[1])
            y_bounds = (0, image.shape[0])
        else:
            x_bounds = self.field_bounds[0]
            y_bounds = self.field_bounds[1]
        # detect and fit only the dots within given field bounds
        xmin, xmax = int(np.min(x_bounds)), int(np.max(x_bounds))
        ymin, ymax = int(np.min(y_bounds)), int(np.max(y_bounds))
        image_clip = image[ymin:ymax, xmin:xmax]
        dot_coords = get_template_matches(image_clip, dot_template, n=10, thresh=0.8)   # hardcoded 10 for now
        dot_coords[:,0] += ymin
        dot_coords[:,1] += xmin
        dot_coords = sort_by_row(coords=dot_coords, thresh=1, ascending=True)
        fit_results = fit_all_gaussian2d(image, dot_coords, roi_size=roi_size)
        fit_dicts = []
        for result in fit_results:
            fit_dict = fit_result_to_dict(result, model_spec=model_spec)
            fit_dict['model_spec'] = model_spec
            fit_dicts.append(fit_dict)
        results_df = pd.DataFrame(fit_dicts)
        results_df['dot_id'] = results_df.index
        return results_df

    def _get_image_qd_coords(self, fit_results):
        x, y = fit_results.x0.values, fit_results.y0.values
        coords = np.column_stack([x, y])
        # can't apply this sorting here because it mixes pseudo and real QDs!!
        # instead, sort pseudo QDs separately elsewhere
        # if self.pseudo_mode:
        #     coords = sort_by_row(coords=coords, thresh=10, ascending=True)
        return coords