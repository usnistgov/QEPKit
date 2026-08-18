import re
import numpy as np
import pandas as pd
import pickle
from matplotlib import pyplot as plt
from functools import cached_property
from scipy.spatial import cKDTree
from skimage.filters import gaussian
from scipy.spatial.distance import cdist

from skimage.transform import (
    PiecewiseAffineTransform,
    PolynomialTransform,
    SimilarityTransform,
    ThinPlateSplineTransform
)

from .utils import (
    create_dot_template,
    invert_y,
    normalize_coords,
    unnormalize_coords,
    sort_by_row
)
from .detection import get_template_matches
from .fitting import fit_all_gaussian2d, eval_gaussian2d_patchwise
# from .plotting import plot_gaussian2d_contours
from ..fitting_utils import fit_result_to_dict, df_params_to_numpy

# just supress some scikit-image warning about future deprecation
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*estimate.*")


class CalibrationModel:
    """
    A class for self-contained calibration array analysis.
    """
    def __init__(
        self,
        distortion_model: str = 'tps',
        calib_image: np.ndarray = None,
        ideal_pitch: float = 2.5,
        nrows: int = 24,
        ncols: int = 24,
        model_path: str = None
    ):
        # if calib_image is None:
        #     raise ValueError('No calibration image provided!')
        self.distortion_model = distortion_model
        self.calib_image = calib_image
        self.ideal_pitch = ideal_pitch
        self.nrows = nrows
        self.ncols = ncols
        self.model_path = model_path

    @cached_property
    def init_image_grid_coords(self):
        """
        Extracts the (x0,y0) from fit results dataframe
        """
        coords = self._get_image_grid_coords(fit_results=self.fit_results)
        return coords
    
    @cached_property
    def init_ideal_grid_coords(self):
        """
        The FULL ideal grid coordinates in GDS frame
        """
        coords = self._get_ideal_grid_coords(pitch=self.ideal_pitch, cols=self.ncols, rows=self.nrows)
        return coords
    @cached_property
    def fit_results(self):
        """
        DataFrame of 2D Gaussian fits for all "good" dots in calibration array
        Important! this ignores points with large relerr in sigma x/y (avoiding "bad" dots)
        """
        return self._detect_and_fit_grid(image=self.calib_image, roi_size=40, pos_tol=0.2, sigma_tol=1)


    @cached_property
    def ideal_grid_coords(self):
        """
        The final, trimmed and ordered ideal set of grid coordinates in GDS frame
        Important! Removes points from `init_ideal_grid_coords` by comparing to the imaged coordinates
        """
        coords = self._trim_ideal_grid_coords(image_coords=self.image_grid_coords,
                                              ideal_coords=self.init_ideal_grid_coords)
        return coords
    @cached_property
    def image_grid_coords(self):
        """
        The final, ordered fitted grid coordinates in image frame
        """
        coords = self.init_image_grid_coords
        indices = self._get_rotation_ordered_indices(coords=coords)
        # trim here?
        return coords[indices]

    @cached_property
    def ideal_image_grid_coords(self):
        """
        The similarity-transformed ideal grid coordinates in regular image frame
        """
        coords = self.similarity_tform(self.ideal_grid_coords)
        coords = invert_y(coords, image_height=self.calib_image.shape[0])
        return coords

    @cached_property
    def corr_image_grid_coords(self):
        """
        The correction-transformed imaged grid coordinates in regular image frame
        """
        coords = invert_y(self.image_grid_coords, image_height=self.calib_image.shape[0])
        coords = normalize_coords(coords, mean=self.mean, scale=self.scale)
        coords = self.correction_tform(coords)
        coords = unnormalize_coords(coords, mean=self.mean, scale=self.scale)
        coords = invert_y(coords, image_height=self.calib_image.shape[0])
        return coords
    
    @cached_property
    def mean(self):
        # return self._get_coord_mean(coords=self.image_grid_coords)
        return np.array(self.calib_image.shape[::-1])/2
    
    @cached_property
    def scale(self):
        # return self._get_coord_scale(coords=self.image_grid_coords)
        std = (np.std(np.arange(self.calib_image.shape[1])), np.std(np.arange(self.calib_image.shape[0])))
        return np.array(std)

    
    @cached_property
    def similarity_tform(self):
        return self._estimate_similarity_transform(src=self.ideal_grid_coords, dst=self.image_grid_coords)
    
    @cached_property
    def correction_tform(self):
        return self._estimate_correction_transform(model=self.distortion_model)
    
    def run(self):
        """
        Runs calibration on given calibration image
        Use this for an upfront evaluation of calibration data instead of lazy evals
        """
        _ = self.init_image_grid_coords         # raw imaged grid coordinates of "good" dots
        _ = self.init_ideal_grid_coords         # full ideal grid coordinates
        _ = self.ideal_grid_coords              # trim ideal coordinates
        _ = self.similarity_tform
        _ = self.corr_image_grid_coords         # transform estimation between trimmed coords

    def to_dict(self):
        """
        A method to convert class properties to dictionary
        Save all the "expensive" derived data involving fitting and transform estimation
        Cheaper calculations can be re-run
        """
        return {
            "calib_image": self.calib_image,
            "distortion_model": self.distortion_model,
            "correction_tform": self.correction_tform,
            "similarity_tform": self.similarity_tform,
            "fit_results": self.fit_results,
            "image_grid_coords": self.image_grid_coords,
            "ideal_grid_coords": self.ideal_grid_coords
        }
    
    def save(self, path=None):
        """
        Saves dictionary of relevant calibration model data
        """
        if path is None:
            if self.model_path is None:
                raise ValueError("No path specified to save calibration model")
            path = self.model_path
        with open(path, "wb") as f:
            pickle.dump(self.to_dict(), f)

    @classmethod
    def from_dict(cls, data):
        """
        Creates a class instance from data dictionary
        """
        # obj = cls.__new__(cls)
        obj = cls()
        for key in data:
            if 'calib_image' in key:
                obj.calib_image = data[key]
            else:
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
        obj.model_path = path
        return obj

    def get_residuals(self, stage='uncorrected', units='nm'):
        """
        Returns either corrected or uncorrected residuals in nanometers
        Important! these residuals are in image coordinate frame
        """
        if stage == 'uncorrected':
            src = self.image_grid_coords
            dst = self.ideal_image_grid_coords
        elif stage == 'corrected':
            src = self.corr_image_grid_coords
            dst = self.ideal_image_grid_coords
        # src = invert_y(src, image_height = self.calib_image.shape[0])
        # dst = invert_y(dst, image_height = self.calib_image.shape[0])
        res = src - dst
        if units == 'px':
            sf = 1
        elif units == 'um':
            sf = 1/self.similarity_tform.scale
        elif units == 'nm':
            sf = 1e3/self.similarity_tform.scale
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
        x, y = self.image_grid_coords[:,0], self.image_grid_coords[:,1]
        res = self.get_residuals(stage=stage, units='px')

        # IMPORTANT! because residuals were calculated in image coordinate frame
        # y-component must be inverted here due to matplotlib's quiver assuming +y=upward
        u, v = res[:,0], -res[:,1]
        Q = ax.quiver(x,y,u,v, color=color, width=4e-3)
        # ax.quiverkey(Q, X=0.9, Y=0.9, U=2, label='20 nm', labelpos='E')
        if image is not None:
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
        res = self.get_residuals(stage=stage, units=units)
        res_x, res_y = res[:,0], res[:,1]
        bins = np.linspace(np.min([res_x, res_y]), np.max([res_x, res_y]), nbins)
        ax.hist(res_x, bins=bins, alpha=alpha, facecolor='blue', label='x', edgecolor='k')
        ax.hist(res_y, bins=bins, alpha=alpha, facecolor='red', label='y', edgecolor='k')
        ax.legend()
        return fig, ax

    def plot_fit_contours(self, ax=None, cmap='inferno', levels=5, alpha=1.0):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        fit_results = self.fit_results
        fit_data = eval_gaussian2d_patchwise(self.calib_image.shape[1],
                                             self.calib_image.shape[0],
                                             *df_params_to_numpy(fit_results))

        # this will remove artifacts from abrupt transition to 0
        fit_data[fit_data<1e-5] = np.nan
        ax.contour(fit_data, cmap=cmap, levels=levels, alpha=alpha)
        return fig, ax
    
    def plot_calib_image(self, ax=None, cmap='gray', alpha=1.0):
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        ax.imshow(self.calib_image, cmap=cmap, alpha=alpha)
        return fig, ax

    ###############################
    ####### private methods #######
    ###############################
    def _get_ideal_grid_coords(self, pitch, cols, rows):
        x = np.linspace(-pitch*cols/2+pitch/2, pitch*cols/2-pitch/2, cols)
        y = np.linspace(pitch*rows/2-pitch/2, -pitch*rows/2+pitch/2, rows) # inverted y to match image origin
        xv, yv = np.meshgrid(x, y)
        coords = np.column_stack((xv.flatten(), yv.flatten()))
        coords = sort_by_row(coords=coords, thresh=0.1, ascending=False)
        return coords
    
    def _get_image_grid_coords(self, fit_results):
        x, y = fit_results.x0.values, fit_results.y0.values
        coords = np.column_stack([x,y])
        return coords
    
    def _get_sorted_image_grid_coords(self, coords):
        indices = self._get_rotation_ordered_indices(coords=coords)
        return coords[indices]

    def _detect_and_fit_grid(self, image, roi_size=40, pos_tol=1, sigma_tol=1):
        ndots = self.ncols*self.nrows
        # dot_template = create_dot_template(shape=(30,30), A=1, sigma_x=5, sigma_y=5, offset=0)
        dot_template = create_dot_template(shape=(30,30), A=1, sigma_x=3, sigma_y=3, offset=0)

        image_blurred = gaussian(image, sigma=1)
        coords = get_template_matches(image_blurred, dot_template, n=ndots, thresh=0.8) # was 0.9
        fit_results = fit_all_gaussian2d(image, coords, roi_size)
        fit_dicts = []
        for result in fit_results:
            fit_dict = fit_result_to_dict(result, model_spec='gaussian2d')
            fit_dict['model_spec'] = 'gaussian2d'
            fit_dicts.append(fit_dict)
        results_df = pd.DataFrame(fit_dicts)
        # pos_cols = ['x0_stderr', 'y0_stderr']
        sigma_values = results_df[['sigma_x', 'sigma_y']].values
        sigma_errs = results_df[['sigma_x_stderr', 'sigma_y_stderr']].values
        # results_df = results_df[~(results_df[pos_cols]>pos_tol).any(axis=1)]
        # results_df = results_df[~(sigma_errs/sigma_values>sigma_tol).any(axis=1)]
        return results_df
   
    def _trim_ideal_grid_coords(self, image_coords, ideal_coords):
        # if missing points in image coords, must remove corresponding ones from ideal grid
        if len(image_coords)<len(ideal_coords):
            sim_tform = self._get_coarse_sim_tform(image_coords=image_coords, ideal_coords=ideal_coords)
            ideal_image_coords = invert_y(sim_tform(ideal_coords), image_height=self.calib_image.shape[0])
            # ideal_image_coords = sim_tform.inverse(ideal_coords)
            ideal_mean = np.mean(ideal_image_coords, axis=0)
            image_mean = np.mean(image_coords, axis=0)
            ideal_image_coords = ideal_image_coords + (image_mean-ideal_mean)
            dist_matrix = cdist(image_coords, ideal_image_coords)
            best_matches = np.argmin(dist_matrix, axis=1)
            all_ideal_indices = set(range(len(ideal_image_coords)))
            detected_indices = set(best_matches)
            missing_indices = sorted(all_ideal_indices - detected_indices)
            filtered_coords = np.delete(ideal_coords, missing_indices, axis=0)
            return filtered_coords
        else:
            return ideal_coords

    def _get_coord_mean(self, coords):
        return np.mean(coords, axis=0)
    
    def _get_coord_scale(self, coords):
        return np.std(coords, axis=0)

    def _estimate_similarity_transform(self, src, dst):
        """
        Estimates similarity transform by mapping ideal grid --> imaged grid
        Important! assumes ordering is correct in provided src/dst arrays
        """
        dst = invert_y(dst, image_height=self.calib_image.shape[0])
        sim_tform = SimilarityTransform()
        # sim_tform.estimate(src=src, dst=dst)
        sim_tform.estimate(src=src, dst=dst)   # resolving future warning
        return sim_tform
    
    def _estimate_correction_transform(self, model):
        """
        Estimates distortion correction by mapping imaged grid --> sim_tform(ideal_grid)
        """
        src = self.image_grid_coords        # in image frame
        dst = self.ideal_image_grid_coords  # in image frame
        # convert to inverted image frame
        src = invert_y(src, image_height=self.calib_image.shape[0])
        dst = invert_y(dst, image_height=self.calib_image.shape[0])
        # normalize coordinate for stable transform estimation
        src = normalize_coords(coords=src, mean=self.mean, scale=self.scale)
        dst = normalize_coords(coords=dst, mean=self.mean, scale=self.scale)
        if model=='tps':
            tform = ThinPlateSplineTransform()
            tform.estimate(src=src, dst=dst)
        elif model=='pat':
            tform = PiecewiseAffineTransform()
            tform.estimate(src=src, dst=dst)
        elif 'poly' in model:
            pattern = re.compile(r'\d+')
            order = int(re.search(pattern, model).group())
            if order is None:
                order = 0
            tform = PolynomialTransform()
            tform.estimate(src=src, dst=dst, order=order)
        return tform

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
        # corners = sort_by_row(corners, ascending=False, thresh=row_tol)
        # print(corners)
        return np.array(corners)

    def _get_coarse_sim_tform(self, image_coords, ideal_coords):
        """
        Helper for point sorting of rotated grid images.
        Estimates SimilarityTransform using 4 corner points
        """
        # center = np.mean(coords, axis=0)
        # corners of imaged grid
        image_corners = self._get_corner_points(coords=image_coords)
        image_corners = sort_by_row(image_corners, ascending=True, thresh=100)
        image_corners_inv = invert_y(image_corners, image_height=self.calib_image.shape[0])
        image_corners_inv = sort_by_row(image_corners_inv, ascending=False, thresh=100)

        # estimate a rough transform using the corner points of full ideal grid
        ideal_corners = self._get_corner_points(coords=ideal_coords)
        ideal_corners = sort_by_row(ideal_corners, ascending=False, thresh=1)
        # dx, dy = self.calib_image.shape[1]//4, self.calib_image.shape[0]//4
        # x0, y0 = center[0], center[1]
        # ideal_corners = np.array([(x0-dx, y0+dy), (x0+dx, y0+dy), (x0-dx, y0-dy), (x0+dx, y0-dy)])
        sim_tform = SimilarityTransform()
        # sim_tform.estimate(src=ideal_corners, dst=image_corners)
        sim_tform.estimate(src=ideal_corners, dst=image_corners_inv)
        return sim_tform


    def _get_rotation_ordered_indices(self, coords):
        """
        Returns indices of rotation-sorted image coordinates
        e.g.., sorted = image_grid_coords[indices] is row-major sorted grid coordinates
        """
        sim_tform = self._get_coarse_sim_tform(image_coords=coords,
                                               ideal_coords=self.init_ideal_grid_coords)
        rot_tform = SimilarityTransform(rotation=sim_tform.rotation)
        center = np.mean(coords, axis=0)
        rot_coords = rot_tform(coords-center)+center
        sorted_rot_coords = sort_by_row(rot_coords, thresh=10, ascending=True)
        tree = cKDTree(rot_coords)
        _, indices = tree.query(sorted_rot_coords, k=1)
        return indices
        


