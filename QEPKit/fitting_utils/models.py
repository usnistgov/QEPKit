import numpy as np
import math
from numba import jit, njit, prange

from lmfit import Model
from lmfit.models import SineModel
from lmfit.models import ConstantModel, LinearModel
from lmfit.models import GaussianModel, LorentzianModel, VoigtModel


# decorate with numba to speed up fit evaluation
# @jit(nopython=True)
def saturation_model(x, I0=1, Psat=1, P0=1):
# def saturation_model(x, I0=1, Psat=1):
    """
    Modified model from Eq1. in to include a non-zero x-intercept
    https://pubs.aip.org/aip/apl/article/115/2/021102/37663/Efficient-demultiplexed-single-photon-source-with
    (non-resonant QD excitation sat. curve)
    """
    eta = 1.0   # eta is a narrow-band filter efficiency (treating as if no filter currently)
    # P0 = 10**log_P0
    Peff = np.clip(x-P0, 1e-12, None)
    I = I0*(1-np.exp(-Peff/Psat))
    return I

# @jit(nopython=True)
def quenched_saturation_model(x, I0=1, Psat=1, P0=1, r=1):
    Peff = np.clip(x-P0, 1e-12, None)
    I = (1-np.exp(-Peff/Psat)) * np.exp(-Peff/(r*Psat))
    # Imax = np.max(I)
    # analytic normalization?
    Ppeak = Psat * np.log(1 + r)
    Imax = (1 - np.exp(-Ppeak / Psat)) * np.exp(-Ppeak / (r * Psat))
    return I0 * I/Imax

def power_law(x, I0=1, alpha=1, P0=0.01):
    """ Power-law model for saturation data """
    Peff = np.clip(x - P0, 1e-12, None)
    # x = np.log10(x)
    return I0*Peff**alpha

def proportional(x, alpha, I0):
    Peff = np.clip(x, 1e-12, None)
    # x = np.log10(x)
    return alpha*Peff*I0

def linearized_power_law(x, logI0, alpha, P0):
    """
    Returns log10(I) as a function of the linear power x.
    """
    Peff = np.clip(x - P0, 1e-12, None)
    return logI0 + alpha * np.log10(Peff)

def quadratic_model(x, a=1, b=1, c=1):
    """ A generic quadratic """
    return a*x**2 + b*x + c

# opting to keep this out because we are fitting Energy vs voltage, not energy vs E-field
# def stark_model(x, beta=1.0, p=0.0, E0=0.0):
#     """ QCSE Model: dE = -pF + beta*F^2 """
#     return beta * x**2 - p * x + E0

# def quenched_saturation_model(x, I0=1, P0=1, Pq=1, Psq=1):
    # P0 = 10**log_P0
    # Pq = r*Psat
    # Peff = x-P0
    # return np.abs(I0 * (np.exp(-Peff/Pq) - np.exp(-Peff/(Pq))))
    # return saturation_model(x, I0, Psat, P0) * np.exp(-Peff/(r*Psat))

# decorate with numba to speed up fit evaluation
# a regular 2D, symmetric gaussian
# @jit(nopython=True)
# def gaussian2d_with_offset(x, y, A=1, x0=0, y0=0, sigma_x=2, sigma_y=2, C=0.5):
#     x_shift = x-x0
#     y_shift = y-y0
#     exponent = -((x_shift**2)/(2*sigma_x**2) + (y_shift**2)/(2*sigma_y**2))
#     return A*np.exp(exponent)+C

# a re-parametrized function that removes sigma+theta degeneracy
# @jit(nopython=True)
def gaussian2d_with_offset(x, y, A=1.0, x0=0.0, y0=0.0, sigma_x=2.0, sigma_y=1.0, theta=0.0, C=0.0):
    x_shift = x - x0
    y_shift = y - y0
    x_rot = np.cos(theta) * x_shift + np.sin(theta) * y_shift
    y_rot = -np.sin(theta) * x_shift + np.cos(theta) * y_shift
    exponent = -((x_rot**2) / (2 * sigma_x**2) +
                 (y_rot**2) / (2 * sigma_y**2))
    return A * np.exp(exponent) + C



MODELS = {
    'gaussian': GaussianModel,
    'lorentzian': LorentzianModel,
    'voigt': VoigtModel,

    'constant': ConstantModel,
    'linear': LinearModel,

    'sine': SineModel,

    'gaussian2d': Model(gaussian2d_with_offset, independent_vars=['x', 'y']),

    'saturation': Model(saturation_model, independent_vars=['x']),
    'quenched_saturation': Model(quenched_saturation_model, independent_vars=['x']),
    'power_law': Model(power_law, independent_vars=['x']),
    'linearized_power_law': Model(linearized_power_law, independent_vars=['x']),
    'proportional': Model(proportional, independent_vars=['x']),
    'quadratic': Model(quadratic_model, independent_vars=['x']),

    # 'stark_model': Model(stark_model, independent_vars=['x'])
}


def make_model(model_spec: str):
    """
    Universal model constructor
    Args:
        model_spec (str): desired model from MODELS
    Returns:
        lmfit.Model
    """
    if not isinstance(model_spec, str):
        raise TypeError(f"Could not construct model: model_spec must be a string, got `{type(model_spec)}`")
    
    model_spec = model_spec.lower().replace(' ','')
    components = model_spec.split('+')
    model = None
    peak_count = 0
    assigned_background = False
    for i, comp in enumerate(components):
        if comp not in MODELS:
            raise ValueError(f"Could not construct model: `{comp}` is not a valid model")
        
        model_cls = MODELS[comp]

        # if background component, prefix accordingly
        if comp in ['linear', 'constant'] and not assigned_background:
            prefix = 'back_'
            assigned_background = True
        # if peak component, prefix accordingly
        elif comp in ["gaussian", "voigt", "lorentzian"]:
            peak_count += 1
            prefix = f"peak{peak_count}_"
        # otherwise "special" case like gaussian2d, saturation, or sine
        else:
            prefix = ""

        if isinstance(model_cls, type):
            model_comp = model_cls(prefix=prefix)
        elif isinstance(model_cls, Model):
            model_comp = model_cls
        else:
            raise TypeError(f"Unsupported model type: {type(model_cls)} for {comp}")

        model = model_comp if model is None else model+model_comp
    model.model_spec = model_spec
    return model


