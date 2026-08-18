import numpy as np
from ..fitting_utils import make_model, gaussian2d_with_offset
from numba import njit, prange, jit
from lmfit import Parameters


def fit_gaussian2d_in_roi(image_roi, model_spec='gaussian2d'):
    """
    Using lmfit, fits a single 2D gaussian within image ROI
    Args:
        image_roi (2D np.array)
    Returns:
        lmfit.ModelResult: resulting fit parameters and uncertainties
    """
    ny, nx = image_roi.shape
    y, x = np.indices(image_roi.shape)
    x_flat, y_flat, z_flat = x.ravel(), y.ravel(), image_roi.ravel()
    # model = Model(func=gaussian2d_with_offset, independent_vars=['x','y'])
    model = make_model(model_spec=model_spec)
    # for sigma_y constraint expression to actually work must add parameters independently for proper registration
    params = Parameters()
    params.add('A', value=image_roi.max()-image_roi.min(), min=1e-6, max=1e5)
    params.add('x0', value=nx/2)
    params.add('y0', value=ny/2)
    params.add('sigma_x', value=2.5, min=1, max=nx/2)   # was nx/4
    params.add('r', value=0.5, min=0.0, max=1)
    params.add('sigma_y', expr='r * sigma_x')  # depends on 'r' and 'sigma_x' defined above
    params.add('theta', value=1e-1, min=0, max=np.pi)
    params.add('C', value=np.mean(image_roi), min=1e-6, max=np.max(image_roi))
    params.update_constraints()  # explicitly update expressions

    # if is_symmetric
    result = model.fit(z_flat, params, x=x_flat, y=y_flat)

    # check for symmetric fit, if it is, re-fit with fixed theta=0
    if abs(result.params['r']-1) < 0.05:
        params['theta'].set(vary=False, value=0)
        result = model.fit(z_flat, params, x=x_flat, y=y_flat)
    return result


def fit_all_gaussian2d(image, coords, roi_size=30):
    """
    Using lmfit, fits 2D Gaussian for all coordinates given
    Args:
        image (2D np.array): image containing blobs to fit
        coords ((N,2) np.array): (y,x) coordinates of each dot
        roi_size (int): size of fitting window around each dot
    Returns:
        list(lmfit.ModelResult): list of gaussian2d fit results
    """
    fit_results = []
    for i, (row, col) in enumerate(coords):
        # extract ROI around each dot
        roi_origin = (row-roi_size//2, col-roi_size//2)
        # here...
        # print(row, col, roi_size)
        img_roi = image[int(row-roi_size//2):int(row+roi_size//2), int(col-roi_size//2):int(col+roi_size//2)]
        result = fit_gaussian2d_in_roi(img_roi)
        fit_results.append(result)
        # convert coordinates to full image coordinates
        result.params['x0'].value += roi_origin[1]
        result.params['y0'].value += roi_origin[0]
    return fit_results

@njit
def eval_precompute_gaussian2d(x, y, x0, y0, amp, sin_t, cos_t, sigma_x, sigma_y, offset):
    x_rot = cos_t*(x-x0) + sin_t*(y-y0)
    y_rot = -sin_t *(x-x0) + cos_t*(y-y0)
    return amp*np.exp(-((x_rot**2) / (2 * sigma_x**2) + (y_rot**2) / (2 * sigma_y**2))) + offset


@njit(parallel=True)
def eval_gaussian2d_fits(x, y, amps, x0s, y0s, sigmaxs, sigmays, thetas, offsets):
    """
    Evaluates the grid of 2D Gaussian fits over the full image using Numba
    Args:
        all np.arrays corresponding to the ordered arguments passed to `gaussian2d_with_offset`
    Returns:
        full image of grid of evaluated 2D Gaussian fits
    """
    ny, nx = x.shape
    n_gauss = x0s.shape[0]
    fit_img = np.zeros((ny, nx), dtype=np.float64)
    # to avoid redudant trig calcuations, pre-compute once:
    sin_thetas = np.sin(thetas)
    cos_thetas = np.cos(thetas)
    
    # important, prange for outer loop to further speed up (~8s-->~3s)!!
    for i in prange(ny):
        for j in range(nx):
            val = 0.0
            for k in range(n_gauss):
                val += eval_precompute_gaussian2d(x[i,j], y[i,j], x0s[k], y0s[k], amps[k], sin_thetas[k], cos_thetas[k], offsets[k])
                # val += gaussian2d_with_offset(x[i,j], y[i,j], amps[k], x0s[k], y0s[k], sigmaxs[k], sigmays[k], thetas[k], offsets[k])
            fit_img[i, j] = val
    return fit_img



@njit
def single_gaussian_patch(xx, yy, A, x0, y0, sigma_x, sigma_y, sin_t, cos_t, C):
    x_shift = xx - x0
    y_shift = yy - y0
    x_rot = cos_t * x_shift + sin_t * y_shift
    y_rot = -sin_t * x_shift + cos_t * y_shift
    exponent = -((x_rot**2) / (2 * sigma_x**2) + (y_rot**2) / (2 * sigma_y**2))
    return A * np.exp(exponent) + C

from skimage.filters import gaussian
@njit(parallel=True)
def eval_gaussian2d_patchwise(ny, nx, amps, x0s, y0s, sigmaxs, sigmays, thetas, offsets):
    fit_img = np.zeros((ny, nx), dtype=np.float64)
    n_gauss = amps.shape[0]
    for k in prange(n_gauss):
        A = amps[k]
        x0 = x0s[k]
        y0 = y0s[k]
        sigma_x = sigmaxs[k]
        sigma_y = sigmays[k]
        theta = thetas[k]
        C = offsets[k]
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        # bounding box for ~99.7% of Gaussian (3σ)
        R = 4
        xmin = max(int(x0 - R * sigma_x), 0)
        xmax = min(int(x0 + R * sigma_x) + 1, nx)
        ymin = max(int(y0 - R * sigma_y), 0)
        ymax = min(int(y0 + R * sigma_y) + 1, ny)
        for i in range(ymin, ymax):
            for j in range(xmin, xmax):
                val = single_gaussian_patch(j, i, A, x0, y0, sigma_x, sigma_y, sin_t, cos_t, C)
                fit_img[i, j] += (val - offsets[k])
    return fit_img