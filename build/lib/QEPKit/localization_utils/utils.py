import numpy as np
from skimage.filters import gaussian, sobel
from ..fitting_utils import gaussian2d_with_offset
from typing import Literal
from dataclasses import dataclass

@dataclass(frozen=True)
class ImageFlipper:
    """Handles converting raw images and coordinates to an "upright" orientation before field localization.
    
    Transformations are strictly applied in the following order:
    1. Counter-clockwise rotation (0, 90, 180, or 270 degrees)
    2. Horizontal flip (left-right)
    3. Vertical flip (up-down)
    
    Attributes:
        rotation_deg (Literal[0, 90, 180, 270]): Counter-clockwise rotation to apply in degrees. Defaults to 0.
        flip_x (bool): If True, applies a horizontal (left-right) flip. Defaults to False.
        flip_y (bool): If True, applies a vertical (up-down) flip. Defaults to False.
    """
    rotation_deg: Literal[0,90,180,270] = 0
    flip_x: bool = False
    flip_y: bool = False

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Applies the configured rotation and flips to an image array.
        
        Args:
            image (np.ndarray): The input raw image array.
            
        Returns:
            np.ndarray: The transformed image array.
        """
        out = image
        if self.rotation_deg:
            k = (self.rotation_deg // 90) % 4
            out = np.rot90(out, k=k)
        if self.flip_x:
            out = np.fliplr(out)
        if self.flip_y:
            out = np.flipud(out)
        return out

    def apply_coords(self, coords: np.ndarray, image_shape: tuple) -> np.ndarray:
        """Applies the equivalent spatial transformation to a set of (x, y) coordinates.
        
        This maps bounding boxes, localizations, or pre-selected dot coordinates 
        from the raw image space directly into the upright image space.
        
        Args:
            coords (np.ndarray): An (N, 2) array of (x, y) coordinates.
            image_shape (tuple): The shape of the *original* image as (Height, Width, ...).
            
        Returns:
            np.ndarray: An (N, 2) array of the transformed (x, y) coordinates.
        """
        h, w = image_shape[:2]
        x = coords[:, 0].copy()
        y = coords[:, 1].copy()
        
        # --- rotation ---
        k = (self.rotation_deg // 90) % 4
        if k == 1:        # 90° CCW
            x, y = y, w - 1 - x
            h, w = w, h
        elif k == 2:      # 180°
            x, y = w - 1 - x, h - 1 - y
        elif k == 3:      # 270° CCW
            x, y = h - 1 - y, x
            h, w = w, h
            
        # --- flips ---
        if self.flip_x:   # left-right
            x = w - 1 - x
        if self.flip_y:   # up-down
            y = h - 1 - y
            
        return np.column_stack([x, y])
    
    # def save(self, path):
    #     return

    # def load(self, path):
    #     return


def calc_focus_score(image):
    """
    Calculates a score based on sum(grad(img))**2 (Craig's method?)
    """
    img_blurred = gaussian(image=image, sigma=2)
    edges = sobel(image=img_blurred)
    score = np.sum(edges)**2
    return score

def create_dot_template(shape=(30,30), A=1, sigma_x=5, sigma_y=5, offset=0):
    nx, ny = shape
    x, y = np.meshgrid(np.arange(0,nx), np.arange(0,ny))
    template = gaussian2d_with_offset(x=x,
                                      y=y,
                                      A=A,
                                      x0=nx//2,
                                      y0=ny//2,
                                      sigma_x=sigma_x,
                                      sigma_y=sigma_y,
                                      C=offset)
    return template

def create_corner_template(shape=(100,100),
                           um_per_px=0.11,
                           pitch_um=2.5,
                           A=1,
                           sigma_x=4,
                           sigma_y=4,
                           offset=0):
    ny, nx = shape
    x, y = np.meshgrid(np.arange(0,nx), np.arange(0,ny))
    template = np.zeros((ny,nx))
    x0s = np.linspace(nx/2-pitch_um/um_per_px, nx/2+pitch_um/um_per_px, 3)
    y0s = np.linspace(ny/2-pitch_um/um_per_px, ny/2+pitch_um/um_per_px, 3)
    x0s, y0s = np.meshgrid(x0s, y0s)
    dot_coords = np.column_stack([x0s.flatten(), y0s.flatten()])
    for y0,x0 in dot_coords:
        template += gaussian2d_with_offset(x=x, y=y, A=A, x0=x0, y0=y0, sigma_x=sigma_x, sigma_y=sigma_y, C=offset)
    return template

def get_best_focus_image(image_list):
    scores = []
    for img in image_list:
        score = calc_focus_score(img)
        scores.append(score)

    img_idx = np.argmax(scores)
    best_img = image_list[img_idx]
    return best_img

def flip_coords(coords):
    """
    Flips (x,y) to (y,x) or vice-versa in coordinate array
    """
    coords_flipped = np.array([(x,y) for y,x in coords])
    return coords_flipped

def sort_coords(coords, order='yx'):
    """
    Sorts a list of coordinates in reading order (top left to right and down)
    Args:
        coords ((N,2) np.array): list of (y,x) coordinates
    Returns:
        (N,2) np.array: sorted list of (y,x) coordinates
    """

    # allow either order to be passed, flip to expected order if necessary
    if order=='xy':
        coords = flip_coords(coords)

    coords = np.array(coords)
    sorted_by_y = coords[np.argsort(coords[:, 0])]
    rows = []
    cur_row = [sorted_by_y[0]]
    for pt in sorted_by_y[1:]:
        if abs(pt[0] - cur_row[-1][0]) < 10: # small threshold to allow slightly non-regular grid?
            cur_row.append(pt)
        else:
            # Sort row left to right (by x)
            cur_row_sorted = sorted(cur_row, key=lambda p: p[1])
            rows.extend(cur_row_sorted)
            cur_row = [pt]
    # Sort and add last row
    cur_row_sorted = sorted(cur_row, key=lambda p: p[1])
    rows.extend(cur_row_sorted)
    if order=='xy':
        rows = flip_coords(rows)
    return np.array(rows)


def sort_by_row(coords, thresh=10, ascending=False):
    """Sorts a list of (x,y) coordinates row wise (either ascending or descending order)"""
    pts = np.asarray(coords)
    y_order = np.argsort(pts[:, 1]) if ascending else np.argsort(-pts[:, 1])
    pts = pts[y_order]
    if thresh is None:
        y_diffs = np.diff(pts[:, 1])
        median_spacing = np.median(y_diffs[y_diffs > 1e-3])  # ignore 0s
        thresh = 0.5 * median_spacing if median_spacing > 0 else 10.0
    rows = []
    for pt in pts:
        assigned = False
        for row in rows:
            if abs(row[0][1] - pt[1]) < thresh:
                row.append(pt)
                assigned = True
                break
        if not assigned:
            rows.append([pt])
    # Sort each row left-to-right
    sorted_pts = []
    for row in rows:
        row.sort(key=lambda p: p[0])  # always left to right
        sorted_pts.extend(row)
    return np.array(sorted_pts)


def invert_y(coords_px, image_height):
    coords = coords_px.copy()
    coords[:,1] = image_height - coords[:,1]
    return coords

def normalize_coords(coords, mean, scale):
    coords = (coords - mean)/scale
    return coords

def unnormalize_coords(coords, mean, scale):
    coords = coords*scale + mean
    return coords


def rms(residuals, components=True):
    if components:
        res_x = residuals[:,0]
        res_y = residuals[:,1]
        rms_x = np.sqrt(np.mean(res_x**2))
        rms_y = np.sqrt(np.mean(res_y**2))
        return (rms_x, rms_y)
    else:
        return np.sqrt(np.mean(np.sum(residuals**2, axis=1)))
    

def normalize_image_by_percentile(image, lower=1, upper=99):
    p_low, p_high = np.percentile(image, (lower, upper))
    img = np.clip((image-p_low) / (p_high-p_low), 0, 1)
    return img

def background_subtract(image, sigma=10):
    blurred = gaussian(image, sigma=sigma)
    subtracted = image-blurred
    return np.clip(subtracted, 0, None)