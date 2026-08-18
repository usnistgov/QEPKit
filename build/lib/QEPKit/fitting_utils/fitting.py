import numpy as np
from lmfit.model import ModelResult
from numpy.typing import ArrayLike, NDArray
from typing import Dict, Tuple, Optional, Union
from .models import make_model
# import logging
# logger = logging.getLogger('QEPKit')
def build_param_dict(model, x=None, y=None, z=None, user_pdict=None):
    """
    Param dict with default values
    """
    param_dict = {}
    model_spec = model.model_spec
    # model = make_model(model_spec)
    for pname in model.param_names:
        if user_pdict and pname in user_pdict:
            param_dict[pname] = user_pdict[pname]
        else:
            # Default peak params
            if 'peak' in pname:
                if 'amplitude' in pname:
                    # kind of empirical initial guess
                    param_dict[pname] = (np.max(y)*0.025, 1e-8, 1e6)    # max counts * ~spec_res
                elif 'center' in pname:
                    # assumes peak to fit is roughly centered in x
                    param_dict[pname] = (np.mean(x), np.min(x), np.max(x))
                elif 'sigma' in pname:
                    # minimum should be ~0.5*spectrometer resolution
                    param_dict[pname] = (0.015, 3e-3, 5)
                elif 'gamma' in pname:
                    # only used for VoigtModel
                    param_dict[pname] = (0.015, 3e-3, 5)

            # Default background params
            elif 'back' in pname:
                if 'const' in pname:
                    param_dict[pname] = (np.min(y), 0, np.max(y))
                elif 'slope' in pname:
                    param_dict[pname] = (0.1, -1e2, 1e2)
                elif 'intercept' in pname:
                    bmin = np.min(y)-1e3*np.max(y)
                    bmax = np.max(y)+1e3*np.max(y)
                    param_dict[pname] = (0.1, bmin, bmax)
            
            # Default "special" and custom model params
            elif 'sine' in model_spec:
                f0 = np.pi/90
                param_dict['amplitude'] = ((np.max(y)-np.min(y))/2, 1e-6, 1)
                param_dict['frequency'] = (f0, 0.98*f0, 1.02*f0)
                # param_dict['shift'] = (1e-2, -np.pi/2, np.pi/2)
                param_dict['shift'] = (0, -np.pi, np.pi)
            
            # elif 'saturation' in model_spec:
            #     param_dict['I0'] = (np.max(y), 0, 10*np.max(y))
            #     param_dict['Psat'] = (x[np.argmax(y*0.5)], 0.05, np.max(x))
            #     param_dict['P0'] = (x[1], -1e-1, np.max(x)/2) # previously max(x)/2
            #     if 'quenched' in model_spec:
            #         param_dict['r'] = (10, 1e-3, 1e3)    # previously 1e2
            
            elif 'saturation' in model_spec:
                # FIX 1: Correctly find x where y is closest to 50% of max
                half_max_idx = np.argmin(np.abs(y - np.max(y) * 0.5))
                p_sat_guess = max(x[half_max_idx], 0.1)  # Prevent exactly 0
                
                param_dict['I0'] = (np.max(y), 0, 10 * np.max(y))
                param_dict['Psat'] = (p_sat_guess, 0.05, np.max(x))
                param_dict['P0'] = (x[1], -1e-1, np.max(x) / 2)
                
                if 'quenched' in model_spec:
                    # FIX 2: Dynamically estimate r
                    y_max = np.max(y)
                    y_end = y[-1]
                    
                    # Does the curve actually dip at high powers?
                    if y_end < 0.9 * y_max:
                        # It looks quenched. 
                        # Since P_peak = P_sat * ln(1+r), we know r = exp(P_peak / P_sat) - 1
                        p_peak_guess = x[np.argmax(y)]
                        r_guess = np.exp(p_peak_guess / p_sat_guess) - 1
                        r_guess = np.clip(r_guess, 1, 500) # Keep within bounds
                    else:
                        # Not quenched. Give it a very high r so it acts like normal saturation
                        r_guess = 500 
                        
                    param_dict['r'] = (r_guess, 1e-3, 1e4) # Increased upper bound slightly

            elif model_spec == 'power_law':
                param_dict['I0'] = (np.max(y), 0, 3*np.max(y)) #(np.max(y), 0, 10*np.max(y))
                param_dict['alpha'] = (1, 0.7, 3.1) #(1.5, 0.5, 2.1)
                param_dict['P0'] = (x[1], 1e-4, 1) #(x[1], -1e-1, 1e-1)

            elif model_spec == 'linearized_power_law':
                param_dict['logI0'] = (np.median(y), np.min(y) - 10, np.max(y) + 10) #(np.max(y), 0, 10*np.max(y))
                param_dict['alpha'] = (1.5, 0.5, 10) #(1.5, 0.5, 2.1)
                param_dict['P0'] = (0, 0.0001, 10) #(x[1], -1e-1, 1e-1)

            elif model_spec == 'proportional':
                param_dict['I0'] = (np.min(y), 1e-6, np.max(y))
                param_dict['alpha'] = (1, 0.1, 3)
            # elif model_spec == 'linearized_power_law':
            #     param_dict['I0'] = (np.max(y), 0, 10*np.max(y))
            #     param_dict['alpha'] = (1.5, 0.4, 2.8)
            #     param_dict['P0'] = (x[1], -2e-1, 2e-1)

            elif 'gaussian2d' in model_spec:
                pass

            elif model_spec == 'quadratic':
                param_dict['a'] = (0.5, 1e-4, 10)
                param_dict['b'] = (-0.5, -10, 10)
                param_dict['c'] = (0.5, -10, 10)

    return param_dict

def make_params_from_dict(model, param_dict):
    # model = make_model(model_spec)
    params = model.make_params()
    if param_dict is None:
        return params
    for pname, p in params.items():
        if pname in param_dict:
            val = param_dict[pname]
            if isinstance(val, tuple):
                if len(val)==3:
                    p.set(value=val[0], min=val[1], max=val[2], vary=True)
                elif len(val)==1:
                    p.set(value=val[0], vary=True)
                else:
                    raise ValueError(f"Invalid tuple length {len(val)} for {pname}")
            elif isinstance(val, (float, int)):
                p.set(value=val, vary=True)
            else:
                raise ValueError(f"Invalid datatype {type(val)} for {pname}")
    return params

def fit_model(
    x: ArrayLike,
    y: ArrayLike,
    z: Optional[ArrayLike] = None, 
    model_spec: str = "constant",
    param_dict: Optional[Dict[str, Tuple[float, float, float]]] = None,
    weights: Optional[ArrayLike] = None,
) -> Optional[ModelResult]:
    """
    Universal fitter for lmfit Models. Constructs model and parameters from ``model_spec`` and ``param_dict``
    Args:
        x (1D ArrayLike): independent variable for 1D fitting or X_coords for 2D
        y (1D ArrayLike): dependent variable for 1D fitting or Y-coords for 2D
        z (1D ArrayLike, optional): data for 2D data fitting 
        model_spec (str): model specification (e.g, 'gaussian+constant` `linear` `sine` `saturation` etc...)
        param_dict (dict): dictionary of parameter initial guesses and bounds (value, min, max)
        weights (1D ArrayLike, optional): weights for non-linear leastsq fitting
    Returns:
        lmfit.ModelResult for good/successful fits, None if fit converged but covariance could not be estimated
    """
    x = None if x is None else np.asarray(x)
    y = None if y is None else np.asarray(y)
    z = None if z is None else np.asarray(z)
    weights = None if weights is None else np.asarray(weights)
    for name, arr in zip(["x", "y", "z", "weights"], [x, y, z, weights]):
        if arr is not None and not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"Input '{name}' must be numeric; got dtype {arr.dtype}")

    # first verify valid data:
    if x.size==0 or y.size==0:
        raise ValueError("Empty input arrays: cannot perform fits")

    # assign constant weight=1 if not specified (i.e., un-weighted fit)
    if weights is None:
        weights = np.ones_like(y)
    
    model = make_model(model_spec=model_spec)
    param_dict = param_dict or build_param_dict(model=model, x=x, y=y, z=z)
    params = make_params_from_dict(model, param_dict)
    try:
        # fit 1D or 2D models (assumes 2D if given z, 1D otherwise if x/y provided)
        if z is None:
            result = model.fit(data=y, x=x, params=params, weights=weights)
        else:
            result = model.fit(data=z, x=x, y=y, params=params, weights=weights)
        # if no covariance, treat as a failed fit
        if result.covar is None:
            return None
        return result
    # if fit really failed (aborted due to NaNs, diverging) raise an error to handle at a higher-level
    except Exception as e:
        raise RuntimeError(f"Could not fit `{model_spec}` model: {e}")

def eval_model(
    x: ArrayLike,
    y: Optional[ArrayLike] = None,
    return_components: bool = False,
    model_spec: str = "constant",
    param_dict: Optional[Dict[str, Tuple[float, float, float]]] = None,
) -> Union[Dict[str, NDArray], NDArray]:
    """
    Universal evaluator for lmfit Models. Constructs model and parameters from ``model_spec`` and ``param_dict``
    Args:
        x (1D ArrayLike): independent variable for 1D fitting or X_coords for 2D
        y (1D ArrayLike, optional): Y-coords for 2D models
        return_components (bool): returns dictionary of evaluated components or full model
        model_spec (str): model specification (e.g, 'gaussian+constant` `linear` `sine` `saturation` etc...)
        param_dict (dict): dictionary of parameter initial guesses and bounds (value, min, max)
    Returns:
        NDArray or Dict: evaluated model data or individual evaluated model components
    """
    x = None if x is None else np.asarray(x)
    y = None if y is None else np.asarray(y)
    for name, arr in zip(["x", "y"], [x, y]):
        if arr is not None and not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"Input '{name}' must be numeric; got dtype {arr.dtype}")

    # first verify valid data:
    if (x is not None and x.size==0) or (y is not None and y.size==0):
        raise ValueError("Empty input arrays: cannot perform fits")
    
    # then attempt to make and fit the model
    model = make_model(model_spec=model_spec)
    if param_dict is None:
        param_dict = build_param_dict(model=model, x=x, y=y)
    params = make_params_from_dict(model, param_dict)

    try:
        # fit 1D or 2D models (assumes 2D if given z, 1D otherwise if x/y provided)
        if y is None:
            if return_components:
                result = model.eval_components(x=x, params=params)
            else:
                result = model.eval(x=x, params=params)
        else:
            if return_components:
                result = model.eval_components(x=x, y=y, params=params)
            else:
                result = model.eval(x=x, y=y, params=params)

        return result
    
    # if evaluation really failed raise an error to handle at a higher-level
    except Exception as e:
        raise RuntimeError(f"Could not fit `{model_spec}` model: {e}")

