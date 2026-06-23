
"""
File containing everything specific to power localization calibration
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from natsort import natsorted
from skimage import io

from numpy.typing import NDArray
from typing import List, Optional, Union, Literal


from ..localization_utils import FieldLocalizer, CalibrationModel, ImageFlipper
from ..io_utils import extract_path_metadata


def load_calibration_array_images(
    image_dir: Union[str, Path]
) -> Optional[List[NDArray]]:
    """
    Loads calibration array image for a specific grid
    Args:
        image_dir (str | Path): Base directory containing calibration array images.
    Returns:
        Optional[List[np.ndarray]]:
            List of loaded images, one per image, or None if loading failed.
    """
    # convert str to Path if passed a string
    image_dir = Path(image_dir) if isinstance(image_dir, str) else image_dir
    if not isinstance(image_dir, Path) or not image_dir.exists():
        raise FileNotFoundError(f"Directory {image_dir} dot not exist or is not a directory.")
    files = natsorted([f for f in os.listdir(image_dir) if f.endswith('.tif')])
    if not files:
        raise FileNotFoundError(f"No image files found in {image_dir}")
    images = []
    for f in files:
        fpath = image_dir/f
        try:
            img = io.imread(fpath)
            images.append(img)
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {fpath}: {e}")
    if not images:
        raise RuntimeError(f"No valid images loaded: {image_dir}")
    return images

def localize_field(
    path: Path,
    base_dir: Union[str, Path],
    calib_path: Path,
    qd_roi_size: int,
    fid_roi_size: int,
    mode: Literal['fiducial', 'pseudo', 'bulk'],
    image_transform: dict
) -> FieldLocalizer:
    """
    Creates, runs, and returns a `FieldLocalizer` for the given field
    Args:
        path: path to field images and (optional) pre-selection df
        base_dir: base data directory
        calib_path: Path to saved CalibrationModel for (optional) distortion corrections
        qd_roi_size: fitting window for emitters
        fid_roi_size: fitting window for fiducials
        mode: localization mode ['pseudo', 'fiducial', 'bulk']
            'bulk' = no fiducials for pixel-->gds coordinate transform
            'fiducial' = standard fiducial based field localization
            'pseudo' = same operation as fiducial, but localizes pseudo emitters in the field as well as emitters
        image_transform: dict(rotation_deg=0, flip_x=False, flip_y=False) to pre-process any raw images to the 'upright' orientation
    Returns:
        FieldLocalizer that has been run
    """
    # checks for legacy subdir, but also new flattened structure
    if 'master_field_images' in os.listdir(path):
        image_dir = path/'master_field_images'
    else:
        image_dir = path
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {path}")

    # if multiple images, just takes first one that matches the expected name
    fid_images = [io.imread(image_dir/f) for f in os.listdir(image_dir) if 'vis' in f.lower() and f.lower().endswith('.tif')]
    # accept new PL or legacy QD naming convention
    qd_images = [
        io.imread(image_dir/f) for f in os.listdir(image_dir)
        if f.lower().endswith('.tif') and ('qd' in f.lower() or 'pl' in f.lower())]

    # take only, or first one
    if len(fid_images)==0 or len(qd_images)==0:
        raise RuntimeError(f"No valid images found: {image_dir}")
    fid_img = fid_images[0]
    qd_img = qd_images[0]

    # look for existing qd pre-selection data
    if 'filtered_dots.pkl' in os.listdir(path):
        select_dots_df = pd.read_pickle(path/'filtered_dots.pkl')
    elif 'filtered_dots.csv' in os.listdir(path):
        select_dots_df = pd.read_csv(path/'filtered_dots.csv')
    else:
        select_dots_df = None

    # raw --> 'correct' orientation transform
    image_transform = image_transform or {}
    flipper = ImageFlipper(**image_transform)

    # if existing selected dots, standardize column name and apply any raw-->upright transform to the coordinates 
    if select_dots_df is not None:
        select_dots_df = select_dots_df.rename(columns={'emitter_id':'dotid', 'dot_id':'dotid', 'X':'x', 'Y':'y'})

        dot_coords = select_dots_df[['x', 'y']].values
        dot_coords = flipper.apply_coords(dot_coords, image_shape=qd_img.shape)
        select_dots_df[['x','y']] = dot_coords
    
    # correct image orientation
    qd_img = flipper.apply(qd_img)
    fid_img = flipper.apply(fid_img)

    # IMPORTANT, ensure calibration was performed on 'correct' orientation image
    if calib_path is not None:
        calib_path = Path(calib_path)
        calib_model = CalibrationModel.load(calib_path)
    else:
        calib_model = None
    path_meta = extract_path_metadata(path, base_dir)
    field_localizer = FieldLocalizer(
        calibration_model = calib_model,
        qd_image = qd_img,
        fid_image = fid_img,
        name = path_meta['field'], 
        pre_selection_df = select_dots_df,
        qd_roi_size = qd_roi_size,
        fid_roi_size = fid_roi_size,
        mode = mode
    )
    try:
        field_localizer.run()
        return field_localizer
    except Exception as e:
        raise RuntimeError(f"Could not run localization: {e}")

def analyze_localization(
    path: Path,
    base_dir: Path,
    make_plots: bool = True,
    overlay_kwargs: dict = None,
    annotate_kwargs: dict = None,
    localizer_kwargs: dict = None,
):
    """
    A wrapper to run localization for given field path and optionally create a figure
    Args:
        path - Path to directory with widefield vis/pl images and (optional) pre-selection df
        base_dir - base data directory
        make_plots - allow or supress field overlay figure creation
        overlay_kwargs - `plot_super_field` arguments
        annotate_kwargs - `annotate_dots` arguments
        localizer_kwargs - `localize_field` arguments
    Returns:
        FieldLocalizer, (Figure, Axis)
    """
    fl = localize_field(path=path, base_dir=base_dir, **localizer_kwargs)
    overlay_kwargs = overlay_kwargs or {}
    annotate_kwargs = annotate_kwargs or {}
    if make_plots and fl is not None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1,1, figsize=(5,5))
        fig, ax = fl.plot_super_field(ax=ax, **overlay_kwargs)
        fig, ax = fl.annotate_dots(ax=ax, **annotate_kwargs)
    else:
        fig, ax = None, None
    return (fl, fig, ax)



