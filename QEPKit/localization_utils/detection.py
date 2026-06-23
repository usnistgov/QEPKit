from skimage.feature import match_template, peak_local_max
from .utils import sort_coords


def get_template_matches(image, template, n=20, exclude_border=False, thresh=0.8):
    """
    Determines coordinates of local maxima from template matching result
    Args:
        image (2D np.array): calibration array image
        dot_template (2D np.array): gaussian2d template image
        n (int): number of highest correlation matches to select
    Returns:
        (N,2) np.array: sorted (reading order) list of (y,x) coordinates
    """
    # TODO, this should
    from skimage.filters import gaussian
    def dog(image, sigma1, sigma2):
        return gaussian(image, sigma1)-gaussian(image, sigma2)
    
    sigma1 = 2.5*1.3
    sigma2 = sigma1*1.6
    image = dog(image, sigma1, sigma2)
    template = dog(template, sigma1, sigma2)
    # template match dot instead of blob_dog to help avoid label detection
    result = match_template(image=image, template=template, pad_input=True)
    # coords = peak_local_max(result, threshold_abs=0.6, exclude_border=exclude_border)
    coords = peak_local_max(result, threshold_abs=thresh, exclude_border=100, num_peaks=n)
    if len(coords)<n:
        return coords
        # return sort_coords(coords, order='yx')
    else:
        return coords[0:n]
        # return sort_coords(coords[0:n], order='yx')     # take the n_dots # of points with highest correlation
    


    