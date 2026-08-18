import numpy as np
import pandas as pd
import pickle
from pathlib import Path
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.patches import Circle

# from skimage.filters import gaussian
from skimage import io, img_as_float, img_as_ubyte
from skimage.transform import SimilarityTransform
from skimage.filters import gaussian
from sklearn.cluster import KMeans, DBSCAN
from scipy.spatial.distance import cdist
from skimage.feature import blob_dog, peak_local_max
from scipy.spatial import cKDTree
from skimage.morphology import white_tophat, disk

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
from dataclasses import dataclass, asdict
from functools import cached_property
from typing import Literal

# just supress some scikit-image warning about future deprecation
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, message=".*estimate.*")

# TODO
#  + data validation on load
#  + store image paths instead of actual image? (similar to calib_model)

@dataclass
class LocalizerConfig:
    """Configuration parameters for the FieldLocalizer pipeline.
    
    This dataclass isolates all algorithmic hyperparameters, physical layout 
    constants, and detection thresholds from the core data processing logic.
    
    Attributes:
        ideal_fid_pitch (float): The pitch (spacing) between ideal fiducial markers in microns.
        ideal_fid_jump (float): The distance between adjacent fiducial blocks in microns.
        model_spec (str): The specification of the 2D Gaussian model to use. Defaults to 'gaussian2d'.
        qd_roi_size (int): Size of the region of interest bounding box for quantum dot fitting.
        fid_roi_size (int): Size of the region of interest bounding box for fiducial marker fitting.
        min_fit_sigma (float): Minimum acceptable Gaussian sigma to reject hot pixels or dust.
        max_fit_sigma (float): Maximum acceptable Gaussian sigma to reject smeared or out-of-focus blobs.
        detection_thresh (float): Relative threshold for peak detection in the Top-Hat filtered image.
        min_peak_distance (int): Minimum allowed distance in pixels between detected local maxima.
        disk_radius (int): Radius of the morphological footprint used in the White Top-Hat background flattening.
        smoothing_sigma (float): Gaussian blur sigma applied after background flattening to smooth noise spikes.
        fid_dbscan_eps (float): Maximum distance between points to be considered in the same DBSCAN neighborhood.
        fid_dbscan_min_samples (int): Minimum number of fiducials required to form a valid corner cluster.
        fid_exclude_border (int): Number of pixels to ignore along the image border during fiducial clustering.
        fid_sort_thresh (float): Threshold distance used when row-major sorting the detected coordinates.
    """
    
    # fiducial parameters
    ideal_fid_pitch: float = 2.5    # in um
    ideal_fid_jump: float = 50      # in um

    # fiducial detection
    detection_thresh: float = 0.5
    min_peak_distance: float = 50
    fid_dbscan_eps: float = 50.0
    fid_dbscan_min_samples: int = 5
    fid_exclude_border: int = 100
    fid_sort_thresh: int = 10
    disk_radius: int = 10
    smoothing_sigma: int = 2

    # fitting params
    model_spec: str = 'gaussian2d'
    qd_roi_size: int = 20
    fid_roi_size: int = 20
    min_fit_sigma: float = 2.0
    max_fit_sigma: float = 7.0


class FieldLocalizer:
    """A class for self-contained field localization analysis.
    
    This is compatible with expected use cases:
        1. Distortion-corrected positions via CalibrationModel (requires fiducial reference markers).
        2. Non-distortion corrected GDS positions via only an estimated SimilarityTransform (no CalibrationModel).
        3. Image-only position localization (e.g., from bulk field data, will only produce pixel-space coordinates).

    Attributes:
        qd_image (np.ndarray): Image containing the quantum dots.
        fid_image (np.ndarray): Image containing the fiducial markers.
        name (str): Identifier name for the field.
        calib (CalibrationModel): The calibration model used for distortion correction.
        mode (str): The processing mode ('fiducial', 'pseudo', or 'bulk').
        pre_selection_df (pd.DataFrame): DataFrame of pre-selected QD coordinates.
        calib_model_path (str): File path to the calibration model (currently None).
        config (LocalizerConfig): Detection and fitting parameter configuration.
    """

    def __init__(
        self,
        qd_image: np.ndarray = None,
        fid_image: np.ndarray = None,
        calibration_model: CalibrationModel = None,
        pre_selection_df: pd.DataFrame = None,
        pre_selection_filters: dict = None,
        name: str = None,
        mode: Literal['fiducial', 'pseudo', 'bulk'] = 'fiducial',
        config: LocalizerConfig = None,
    ):
        """Initializes the FieldLocalizer.

        Args:
            qd_image (np.ndarray, optional): Image array of quantum dots. Defaults to None.
            fid_image (np.ndarray, optional): Image array of fiducial markers. Defaults to None.
            name (str, optional): Name identifier for the localized field. Defaults to None.
            calibration_model (CalibrationModel, optional): Instantiated calibration model for coordinate correction. Defaults to None.
            pre_selection_df (pd.DataFrame, optional): DataFrame containing pre-selected dot coordinates. Defaults to None.
            pre_selection_filters (dict, optional): Keyword arguments to pass to QD blob detection if no pre-selection is provided. Defaults to None.
            mode (Literal['fiducial', 'pseudo', 'bulk'], optional): Operational mode. Defaults to 'fiducial'.
            config (LoalizerConfig): Detection and fitting parameter configuration.
        """
        self.config = config or LocalizerConfig() # fallback to defaults if not given
        self.qd_image = qd_image
        self.fid_image = fid_image
        self.name = name
        self.calib = calibration_model  # this can be None
        self.mode = mode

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
    def fid_fit_results(self) -> pd.DataFrame:
        """pandas.DataFrame: Results from detecting and fitting fiducials in the image."""
        if self.mode != 'bulk':
            return self._detect_and_fit_fiducials(image=self.fid_image, model_spec=self.config.model_spec, roi_size=self.config.fid_roi_size)
        else:
            return None

    @cached_property
    def ideal_fid_coords(self) -> np.ndarray:
        """numpy.ndarray: Ideal GDS coordinates of the detected fiducials (missing ones removed)."""
        if self.mode != 'bulk':
            # coords = self._get_ideal_fid_coords(pitch=self.config.ideal_fid_pitch, jump=self.config.ideal_fid_jump)
            coords = self._trim_ideal_fid_coords(ideal_fid_coords=self.init_ideal_fid_coords, image_fid_coords=self.image_fid_coords)
            return coords
        else:
            return None
    
    @cached_property
    def image_fid_coords(self) -> np.ndarray:
        """numpy.ndarray: Rotation-ordered (x, y) coordinates of the detected fiducials in the image frame."""
        if self.mode != 'bulk':
            coords = self._get_image_fid_coords(fit_results=self.fid_fit_results)
            return self._get_sorted_image_fid_coords(coords=coords)
        else:
            return None
    
    @cached_property
    def ideal_image_fid_coords(self) -> np.ndarray:
        """numpy.ndarray: Ideal fiducial coordinates mapped back onto the original image coordinate frame."""
        if self.mode != 'bulk':
            coords = self.gds_tform.inverse(self.ideal_fid_coords)
            coords = invert_y(coords, image_height=self.fid_image.shape[0])
            return coords
        else:
            return None
    
    @cached_property
    def init_ideal_fid_coords(self) -> np.ndarray:
        """numpy.ndarray: The full, unfiltered set of ideal fiducial coordinates in the GDS frame."""
        if self.mode != 'bulk':
            coords = self._get_ideal_fid_coords(pitch=self.config.ideal_fid_pitch, jump=self.config.ideal_fid_jump)
            return coords
        else:
            return None

    @cached_property
    def corr_image_fid_coords(self) -> np.ndarray:
        """numpy.ndarray: Image coordinates of the fiducials after spatial distortion correction."""
        if self.mode != 'bulk':
            return self._get_corr_image_coords(coords=self.image_fid_coords, calib=self.calib)
        else:
            return None

    @cached_property
    def gds_fid_coords(self) -> np.ndarray:
        """numpy.ndarray: Fiducial coordinates mapped to the true GDS layout scale/rotation."""
        if self.mode != 'bulk':
            return self._convert_coords_to_gds(coords=self.corr_image_fid_coords)
        else:
            return None

    # emitter coordinates
    @cached_property
    def qd_fit_results(self) -> pd.DataFrame:
        """pandas.DataFrame: Results from detecting and fitting quantum dots."""
        return self._detect_and_fit_qds(image=self.qd_image, roi_size=self.config.qd_roi_size, model_spec=self.config.model_spec)

    @cached_property
    def image_qd_coords(self) -> np.ndarray:
        """numpy.ndarray: (x, y) coordinates of the quantum dots in the image frame."""
        return self._get_image_qd_coords(fit_results=self.qd_fit_results)
    
    @cached_property
    def corr_image_qd_coords(self) -> np.ndarray:
        """numpy.ndarray: Quantum dot image coordinates after spatial distortion correction."""
        if self.mode != 'bulk':
            return self._get_corr_image_coords(coords=self.image_qd_coords, calib=self.calib)
        else:
            return None

    @cached_property
    def gds_qd_coords(self) -> np.ndarray:
        """numpy.ndarray: Quantum dot coordinates mapped to the true GDS layout space."""
        if self.mode != 'bulk':
            return self._convert_coords_to_gds(coords=self.corr_image_qd_coords)
        else:
            return None

    # other properties
    @cached_property
    def gds_tform(self) -> SimilarityTransform:
        """SimilarityTransform: Transform mapping corrected image coordinates to ideal GDS coordinates."""
        if self.mode != 'bulk':
            return self._estimate_gds_tform(src=self.corr_image_fid_coords, dst=self.ideal_fid_coords)
        else:
            return None

    @cached_property
    def field_bounds(self) -> list:
        """list: Extracted bounding box of the active field as [(xmin, xmax), (ymin, ymax)]."""
        # TODO: this doesn't have to be fiducial dependent...
        if self.mode != 'bulk':
            return self._get_field_bounds(fid_coords=self.image_fid_coords)
        else:
            return None

    def run(self) -> None:
        """Executes the full localization pipeline.
        
        Evaluates all properties up front, estimates transformations, and appends the final 
        physical GDS coordinates (`x_um`, `y_um`) directly into the `qd_fit_results` dataframe.
        """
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

    def to_dict(self) -> dict:
        """Converts class properties to a dictionary format for serialization.
        
        Saves all the "expensive" derived data involving fitting and transform estimation 
        so cheaper calculations can easily be re-run upon loading.

        Returns:
            dict: Dictionary representation of the object's core data.
        """
        return {
            "name": self.name,
            "mode": self.mode,
            # save paths to these images for efficiency instead of arrays?
            "fid_image": self.fid_image,
            "qd_image": self.qd_image,
            "gds_tform": self.gds_tform,
            "qd_fit_results": self.qd_fit_results,
            "fid_fit_results": self.fid_fit_results,
            "pre_selection_df": self.pre_selection_df,
            "calib_model_path": str(self.calib.model_path) if self.calib else None,
            "config": asdict(self.config) if self.config else None
            # don't save residuals here, we can easily compute with fiducial positions and gds_tform
            # "corr_residuals": self.get_fid_residuals(stage='corrected', units='nm'),
            # "uncorr_residuals": self.get_fid_residuals(stage='uncorrected', units='nm'),
        }
    
    def save(self, path: str, keys: list = None) -> None:
        """Saves a dictionary of relevant calibration model data to a pickle file.

        Args:
            path (str): File path where the pickle file will be saved.
            keys (list, optional): Specific list of dictionary keys to save. If None, saves all. Defaults to None.
        """
        with open(path, "wb") as f:
            full_dict = self.to_dict()
            if keys is None:
                pickle.dump(full_dict, f)
            else:
                partial_dict = {k: full_dict[k] for k in keys if k in full_dict}
                pickle.dump(partial_dict, f)

    def clear_cache(self):
        """Clears all cached properties to allow re-computation if parameters are changed."""
        for attr in [a for a in dir(self.__class__) if isinstance(getattr(self.__class__, a), cached_property)]:
            if attr in self.__dict__:
                del self.__dict__[attr]

    # @classmethod
    # def from_dict(cls, data: dict) -> "FieldLocalizer":
    #     """Creates a class instance from a data dictionary.

    #     Args:
    #         data (dict): Dictionary mapping class attributes to values.

    #     Returns:
    #         FieldLocalizer: An instantiated FieldLocalizer object.
    #     """
    #     obj = cls()
    #     for key, value in data.items():
    #         if key in ['fid_image', 'qd_image'] and value is not None:
    #             value = np.array(value, dtype=np.uint16)
    #         object.__setattr__(obj, f"{key}", data[key])
    #     return obj
    @classmethod
    def from_dict(cls, data):
        """
        Creates a class instance from data dictionary
        """
        obj = cls()
        for key, value in data.items():
            if key == 'config' and value is not None:
                value = LocalizerConfig(**value)
            elif key in ['fid_image', 'qd_image'] and value is not None:
                value = np.array(value, dtype=np.uint16)
            object.__setattr__(obj, f"{key}", value) 
        return obj
    
    @classmethod
    def load(cls, path: str) -> "FieldLocalizer":
        """Loads a pickle file dictionary and initializes a FieldLocalizer instance.

        Args:
            path (str): File path to the saved pickle data.

        Returns:
            FieldLocalizer: A fully populated FieldLocalizer instance.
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

    def get_fid_residuals(self, stage: str = 'uncorrected', units: str = 'nm') -> np.ndarray:
        """Calculates corrected or uncorrected fiducial residuals in specified units.
        
        First calculates residuals in image coordinates, then scales to nm or um 
        using the estimated GDS transform scaling.

        Args:
            stage (str, optional): The processing stage ('uncorrected' or 'corrected'). Defaults to 'uncorrected'.
            units (str, optional): Target unit scale ('px', 'um', or 'nm'). Defaults to 'nm'.

        Returns:
            np.ndarray: Array of residual vectors (dx, dy).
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
        ax: plt.Axes = None,
        image: np.ndarray = None,
        stage: str = 'uncorrected',
        cmap: str = 'gray',
        color: str = 'r'
    ) -> tuple:
        """Plots a quiver plot of residuals with an optional underlying background image.

        Args:
            ax (plt.Axes, optional): Matplotlib axes to plot on. If None, creates a new figure. Defaults to None.
            image (np.ndarray, optional): Background image to display beneath the quiver plot. Defaults to None.
            stage (str, optional): Which residuals to plot ('uncorrected' or 'corrected'). Defaults to 'uncorrected'.
            cmap (str, optional): Colormap for the background image. Defaults to 'gray'.
            color (str, optional): Color of the quiver arrows. Defaults to 'r'.

        Returns:
            tuple: A (figure, axes) tuple containing the plot.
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
        nbins: int = 20,
        ax: plt.Axes = None,
        stage: str = 'uncorrected',
        alpha: float = 0.5,
        units: str = 'nm'
    ) -> tuple:
        """Plots a histogram of x and y residuals for the specified correction stage.

        Args:
            nbins (int, optional): Number of bins for the histogram. Defaults to 20.
            ax (plt.Axes, optional): Matplotlib axes to plot on. Defaults to None.
            stage (str, optional): Which residuals to plot ('uncorrected' or 'corrected'). Defaults to 'uncorrected'.
            alpha (float, optional): Transparency level for histogram bars. Defaults to 0.5.
            units (str, optional): The units for the X-axis ('nm', 'um', 'px'). Defaults to 'nm'.

        Returns:
            tuple: A (figure, axes) tuple containing the histogram.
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
        kind: str = 'both',
        ax: plt.Axes = None,
        fid_cmap: str = 'inferno',
        qd_cmap: str = 'viridis',
        levels: int = 5,
        alpha: float = 1.0
    ) -> tuple:
        """Plots Gaussian fit contours for fiducials and/or QDs on the axes.

        Args:
            kind (str, optional): Which fits to plot ('qd', 'fid', or 'both'). Defaults to 'both'.
            ax (plt.Axes, optional): Axes to plot on. Creates new if None. Defaults to None.
            fid_cmap (str, optional): Colormap for fiducial contours. Defaults to 'inferno'.
            qd_cmap (str, optional): Colormap for quantum dot contours. Defaults to 'viridis'.
            levels (int, optional): Number of contour levels to render. Defaults to 5.
            alpha (float, optional): Transparency of the contours. Defaults to 1.0.

        Returns:
            tuple: A (figure, axes) tuple containing the plot.
        """
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        if kind in ['qd', 'both']:
            ax = self._plot_fit_contours(ax=ax, fit_results=self.qd_fit_results, cmap=qd_cmap, levels=levels, alpha=alpha)
        if kind in ['fid', 'both']:
            ax = self._plot_fit_contours(ax=ax, fit_results=self.fid_fit_results, cmap=fid_cmap, levels=levels, alpha=alpha)
        return fig, ax

    def plot_field_bounds(self, ax: plt.Axes = None) -> tuple:
        """Plots dashed boundary lines indicating the inner region of the fiducial field.

        Args:
            ax (plt.Axes, optional): Matplotlib axes to plot on. Defaults to None.

        Returns:
            tuple: A (figure, axes) tuple containing the plot.
        """
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()
        xmin, xmax = np.min(self.field_bounds[0]), np.max(self.field_bounds[0])
        ymin, ymax = np.min(self.field_bounds[1]), np.max(self.field_bounds[1])
        ax.hlines(y=[ymin, ymax], xmin=xmin, xmax=xmax, ls='--', color='k')
        ax.vlines(x=[xmin, xmax], ymin=ymin, ymax=ymax, ls='--', color='k')
        return fig, ax

    def plot_super_field(
        self,
        ax: plt.Axes = None,
        pl_image: np.ndarray = None,
        vis_image: np.ndarray = None,
        fid_cmap: str = 'gray',
        qd_cmap: str = 'hot',
        qd_norm: tuple = (75, 99.5),
        fid_norm: tuple = (90, 99.9)
    ) -> tuple:
        """Plots a merged overlay of the PL (quantum dot) image and the Vis (fiducial) image.

        Args:
            ax (plt.Axes, optional): Matplotlib axes. Defaults to None.
            pl_image (np.ndarray, optional): Image for QDs. Uses self.qd_image if None. Defaults to None.
            vis_image (np.ndarray, optional): Image for fiducials. Uses self.fid_image if None. Defaults to None.
            fid_cmap (str, optional): Colormap for the fiducial channel. Defaults to 'gray'.
            qd_cmap (str, optional): Colormap for the QD channel. Defaults to 'hot'.
            qd_norm (tuple, optional): Intensity percentile normalization bounds for QDs. Defaults to (75, 99.5).
            fid_norm (tuple, optional): Intensity percentile normalization bounds for fiducials. Defaults to (90, 99.9).

        Returns:
            tuple: A (figure, axes) tuple containing the plot.
        """
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(5,5))
        else:
            fig = ax.get_figure()

        if pl_image is None: pl_image = self.qd_image
        if vis_image is None: vis_image = self.fid_image
        overlay = self._merge_images(qd_image=pl_image, fid_image=vis_image, qd_cmap=qd_cmap, fid_cmap=fid_cmap, qd_norm=qd_norm, fid_norm=fid_norm)
        ax.imshow(overlay)
        return fig, ax
    
    def annotate_dots(
        self,
        ax: plt.Axes = None,
        qd_color: str = 'cyan',
        pseudo_color: str = 'white',
        show_number: bool = True,
        alpha: float = 1,
        lw: float = 1
    ) -> tuple:
        """Draws circles and ID text annotations over the fitted quantum dot locations.

        Args:
            ax (plt.Axes, optional): Axes to plot on. Defaults to None.
            qd_color (str, optional): Edge color for real QD annotations. Defaults to 'cyan'.
            pseudo_color (str, optional): Edge color for pseudo-dot annotations. Defaults to 'white'.
            show_number (bool, optional): Whether to write the dot ID next to the circle. Defaults to True.
            alpha (float, optional): Transparency level for the annotations. Defaults to 1.
            lw (float, optional): Line width of the drawn circles. Defaults to 1.

        Returns:
            tuple: A (figure, axes) tuple containing the plot.
        """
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
    def _select_overlay_image(self, kind: str, fid_cmap: str = 'gray', qd_cmap: str = 'magma') -> np.ndarray:
        """Helper to return the correct image or merged overlay for plotting based on mode."""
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
        """Handles intensity scaling, background subtraction, and colormap mapping to produce an RGB overlay."""
        # from matplotlib.cm import get_cmap
        from matplotlib.colors import LinearSegmentedColormap
        if qd_image is not None:
            qd_img = img_as_float(qd_image)
            qd_img = background_subtract(qd_img, 60)
            qd_img = normalize_image_by_percentile(qd_img, lower=np.min(qd_norm), upper=np.max(qd_norm))
            # qd_cmap = get_cmap(qd_cmap)
            qd_cmap = mpl.colormaps[qd_cmap]
            qd_cmap = LinearSegmentedColormap.from_list("qd_cmap", qd_cmap(np.linspace(0.0, 0.75, 256)))
            qd_rgb = qd_cmap(qd_img)[..., :3]
        fid_img = img_as_float(fid_image)
        fid_img_blur = gaussian(fid_image, sigma=10)
        fid_img = fid_img-fid_img_blur
        fid_img = background_subtract(fid_img, 60)
        fid_img = normalize_image_by_percentile(fid_img, lower=np.min(fid_norm), upper=np.max(fid_norm))
        # fid_cmap = get_cmap(fid_cmap)
        fid_cmap = mpl.colormaps[fid_cmap]
        # trim cmap range so both max colors aren't similar shade of white
        fid_rgb = fid_cmap(fid_img)[..., :3]
        if qd_image is not None:
            overlay = np.clip(fid_rgb*1 + qd_rgb*1, 0, 1)
        else:
            overlay = np.clip(fid_rgb*1, 0, 1)
        return overlay

    def _plot_fit_contours(self, ax, fit_results, cmap, levels, alpha=1.0):
        """Helper to render synthetic contour maps from Gaussian parameters."""
        # y, x = np.indices(self.fid_image.shape)
        fit_data = eval_gaussian2d_patchwise(self.fid_image.shape[1],
                                             self.fid_image.shape[0],
                                             *df_params_to_numpy(fit_results))
        fit_data[fit_data<1e-5] = np.nan
        ax.contour(fit_data, cmap=cmap, levels=levels, alpha=alpha)
        return ax
    
    def _get_field_bounds(self, fid_coords):
        """Infers the bounding box [xmin, xmax], [ymin, ymax] from clustered fiducial positions."""
        # early exit if bad fiducial detection, fallback to image corners minus some padding
        if fid_coords is None or len(fid_coords) < 4:
            h, w = self.fid_image.shape[:2]
            return [(20, w-20), (20, h-20)]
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
        """Extracts X/Y coordinate arrays from the fit results DataFrame."""
        x, y = fit_results.x0.values, fit_results.y0.values
        coords = np.column_stack([x, y])
        return coords

    def _get_sorted_image_fid_coords(self, coords):
        """Returns coordinate arrays sorted consistently using rotation-aware heuristics."""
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
        """Returns indices of rotation-sorted image coordinates.
        e.g.., sorted = image_fid_coords[indices] is row-major sorted fid coordinates.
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
        """Helper for point sorting of rotated grid images.
        Estimates SimilarityTransform using 4 corner points.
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
        """Finds the furthest coordinate point localized within each of the 4 quadrants."""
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
                # corners.append(None)  # or skip/raise depending on tolerance
                corners.append([np.nan, np.nan])
        return np.array(corners)


    def _get_ideal_fid_coords(self, pitch, jump):
        """Generates the absolute (x, y) matrix array corresponding to the 4 corner fiducial grids."""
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
        """Detects 4 strongest clusters and removes any isolated dots from coordinate list.
        e.g. pseudo dots not part of the 3x3 corners.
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
        """Compares ideal fiducials to the imaged set to remove missing points from the ideal set.
        e.g., If missing fiducial in image, ideal grid will have that one removed.

        This is not flawless by any means, but it works most of the time if missing a few fiducials.
        """
        # this should really estimate a similarity transform from detected fiducials if we don't have calibration estimate
        if self.calib is None:
            # estimate ssimilarity transfrom in a smart way (e.g., 4 outer most fiducial dots, or 4 inner most?)
            return ideal_fid_coords

        mean_options = [
            np.mean(image_fid_coords, axis=0),
            np.array(self.fid_image.shape[:2][::-1]) / 2  # (width, height) center
        ]

        for image_mean in mean_options:
            ideal_image_coords = invert_y(self.calib.similarity_tform(ideal_fid_coords), image_height=self.fid_image.shape[0])
            ideal_mean = np.mean(ideal_image_coords, axis=0)
            ideal_image_coords = ideal_image_coords + (image_mean - ideal_mean)
            
            dist_matrix = cdist(image_fid_coords, ideal_image_coords)
            best_matches = np.argmin(dist_matrix, axis=1)
            
            detected_indices = set(best_matches)
            missing_indices = sorted(set(range(len(ideal_image_coords))) - detected_indices)
            filtered_coords = np.delete(ideal_fid_coords, missing_indices, axis=0)
            
            if len(filtered_coords) == len(image_fid_coords):
                return filtered_coords
                
        return filtered_coords # return best attempt if neither perfectly matched
        # coords = self.ideal_fid_coords
        # image_coords = self.image_fid_coords
        # if missing coord from image, remove corresponding one from ideal set
        # if len(image_fid_coords)<36:
        #     ideal_image_coords = invert_y(self.calib.similarity_tform(ideal_fid_coords), image_height=self.fid_image.shape[0])
        #     ideal_mean = np.mean(ideal_image_coords, axis=0)
        #     image_mean = np.mean(image_fid_coords, axis=0)
        #     # image_mean = np.array(self.fid_image.shape)/2   # if fits are bad, centroid fails
        #     ideal_image_coords = ideal_image_coords + (image_mean-ideal_mean)
        #     dist_matrix = cdist(image_fid_coords, ideal_image_coords)
        #     best_matches = np.argmin(dist_matrix, axis=1)
        #     all_ideal_indices = set(range(len(ideal_image_coords)))
        #     detected_indices = set(best_matches)
        #     missing_indices = sorted(all_ideal_indices - detected_indices)
        #     filtered_coords = np.delete(ideal_fid_coords, missing_indices, axis=0)

        #     # if the filtering did not correctly identify, try again with other mean version
        #     if len(filtered_coords)==len(image_fid_coords):
        #         return filtered_coords
        #     else:
        #         # image_mean = np.mean(image_fid_coords, axis=0)
        #         ideal_image_coords = invert_y(self.calib.similarity_tform(ideal_fid_coords), image_height=self.fid_image.shape[0])
        #         image_mean = np.array(self.fid_image.shape)/2   # if fits are bad, centroid fails
        #         ideal_image_coords = ideal_image_coords + (image_mean-ideal_mean)
        #         dist_matrix = cdist(image_fid_coords, ideal_image_coords)
        #         best_matches = np.argmin(dist_matrix, axis=1)
        #         all_ideal_indices = set(range(len(ideal_image_coords)))
        #         detected_indices = set(best_matches)
        #         missing_indices = sorted(all_ideal_indices - detected_indices)
        #         filtered_coords = np.delete(ideal_fid_coords, missing_indices, axis=0)
        #         return filtered_coords
        # else:
        #     return ideal_fid_coords

    def _estimate_gds_tform(self, src, dst):
        """Estimates and returns the SimilarityTransform mapping corrected fiducials to GDS fiducials."""
        # Maps corrected fiducials --> GDS fiducials
        src = invert_y(src, image_height=self.fid_image.shape[0])
        sim_tform = SimilarityTransform()
        sim_tform.estimate(src=src, dst=dst)
        return sim_tform

    def _get_corr_image_coords(self, coords, calib):
        """Applies nonlinear spatial corrections via CalibrationModel if provided."""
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
        """Transforms pre-processed image coordinates directly to GDS positions using estimated transform."""
        coords = invert_y(coords, image_height=self.fid_image.shape[0])
        coords = self.gds_tform(coords)
        return coords

    # def _detect_and_fit_fiducials(self, image, model_spec, roi_size):
    #     """Runs the blob detection and 2D Gaussian fitting routines specifically for fiducial dots."""
    #     # generate template from default args if None
    #     # corner_template = create_corner_template(shape=(100,100), um_per_px=0.1, pitch_um=2.5, sigma_x=5, sigma_y=5)
    #     # dot_template = create_dot_template(shape=(31,31), A=1, sigma_x=5, sigma_y=3., offset=0.5)
        
    #     dot_template = create_dot_template(shape=(31,31), A=1, sigma_x=5, sigma_y=3, offset=0)

    #     # this for good images
    #     # dot_template = create_dot_template(shape=(31,31), A=1, sigma_x=4.5, sigma_y=4.5, offset=0)
    #     # dot_template = create_dot_template(shape=(30,30), A=1, sigma_x=2.5, sigma_y=2.5, offset=0)

    #     # any image blur here? does it improve robustness?
    #     # YES!! image smooth improved reliability with higher threshold on template match
    #     # image_blur = gaussian(image, 2)
    #     # we over-detect here and trim to expected 36
    #     coords = get_template_matches(image, dot_template, n=100, thresh=self.config.template_match_thresh) #0.8  # looking for 36 fiducial dots
    #     coords = sort_by_row(coords=coords, thresh=10, ascending=True)
    #     coords = self._trim_image_fid_coords(coords, eps=self.config.fid_dbscan_eps, min_samples=self.config.fid_dbscan_min_samples, exclude_border=self.config.fid_exclude_border)    # was 50
    #     # good version:
    #     # coords = self._trim_image_fid_coords(coords, eps=50, min_samples=8, exclude_border=100)    # was 50

    #     fit_results = fit_all_gaussian2d(image, coords=coords, roi_size=roi_size)
    #     fit_dicts = []
    #     for result in fit_results:
    #         # print(result.covar)
    #         if result.covar is None:
    #             # print('bad covar')
    #             continue   # ignore the dot if bad fit
    #         fit_dict = fit_result_to_dict(result, model_spec=model_spec)
    #         fit_dict['model_spec'] = model_spec
    #         fit_dicts.append(fit_dict)
    #     results_df = pd.DataFrame(fit_dicts)

    #     # drop invalid data points
    #     check_cols = ['sigma_x', 'sigma_y']
    #     results_df = results_df[~(results_df[check_cols]>7).any(axis=1)].reset_index(drop=True)
    #     return results_df
    
    # new version to replace fragile template matching
    def _detect_and_fit_fiducials(self, image, model_spec, roi_size):
        """Runs the blob detection and 2D Gaussian fitting routines specifically for fiducial dots."""
        footprint = disk(self.config.disk_radius)
        flat_image = white_tophat(image, footprint)
        smooth_image = gaussian(flat_image, sigma=self.config.smoothing_sigma)

        coords = peak_local_max(smooth_image, min_distance=self.config.min_peak_distance, num_peaks=100, threshold_rel=self.config.detection_thresh)
        # coords = np.fliplr(coords)
        coords = sort_by_row(coords=coords, thresh=self.config.fid_sort_thresh, ascending=True)
        coords = self._trim_image_fid_coords(
            coords,
            eps = self.config.fid_dbscan_eps,
            min_samples = self.config.fid_dbscan_min_samples,
            exclude_border = self.config.fid_exclude_border
        )
        fit_results = fit_all_gaussian2d(image, coords=coords, roi_size=roi_size)
        fit_dicts = []
        for result in fit_results:
            if result.covar is None:
                continue
            fit_dict = fit_result_to_dict(result, model_spec=model_spec)
            fit_dict['model_spec'] = model_spec
            fit_dicts.append(fit_dict)
            
        results_df = pd.DataFrame(fit_dicts)

        # is there a better way we could implement this? We basically want to ignore anything this is clearly NOT a corner fiducial
        # e.g., unphysical sigma values <2 or >7? these are system dep. though, so ideally these should be configurable.
        if not results_df.empty:
            check_cols = ['sigma_x', 'sigma_y']
            too_large = (results_df[check_cols] > self.config.max_fit_sigma).any(axis=1)
            too_small = (results_df[check_cols] < self.config.min_fit_sigma).any(axis=1)
            
            # Keep rows that are NOT (too large OR too small)
            results_df = results_df[~(too_large | too_small)].reset_index(drop=True)
            
        return results_df


    def _detect_and_fit_qds(self, image, roi_size, model_spec):
        """Coordinator to run detection and fitting of real and/or pseudo QDs."""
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
        """Creates a default pre-selection DataFrame by detecting & filtering dots in the QD image."""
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
        """Removes dots outside the specified field bounds [(xmin, xmax), (ymin, ymax)]."""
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
        """Removes identical duplicate detections (non-maximum suppression).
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
        """Filters the DataFrame down to the top `n` brightest detected dots."""
        return dots_df.nlargest(n, 'pixel_intensity').copy()

    def _fit_selected_qds(self, image, df, roi_size, model_spec):
        """Important! `fit_all_gaussian2d` expects (y,x) list of coordinates."""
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
        """Uses template matching to locate and fit specific markers acting as pseudo quantum dots."""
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
        """Extracts quantum dot X/Y coordinate arrays from the fit results DataFrame."""
        x, y = fit_results.x0.values, fit_results.y0.values
        coords = np.column_stack([x, y])
        # can't apply this sorting here because it mixes pseudo and real QDs!!
        # instead, sort pseudo QDs separately elsewhere
        # if self.pseudo_mode:
        #     coords = sort_by_row(coords=coords, thresh=10, ascending=True)
        return coords