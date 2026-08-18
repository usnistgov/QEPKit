import numpy as np
import pandas as pd
from pathlib import Path
from lmfit.model import ModelResult
from typing import Literal

from .fitting import make_model, fit_model

def fit_series_peaks(
    df: pd.DataFrame,
    n_peaks: int = 1,
    model_spec: str = 'gaussian+constant',
    detect_kwargs: dict = None,
    roi_size = 50,
    group_col: str = None#'power',
):
    """
    A generic peak fitter for spectral series (e.g., power, polarization, voltage, etc...)
    """
    from ..spectroscopy_utils import detect_peaks, fit_peak_in_series, get_peak_area
    if df is None or df.empty:
        return pd.DataFrame()
    
    # split full dataframe into per-group dataframes (e.g., separate dfs for power, polarization, or voltage)
    values = df[group_col].unique()

    # some safety column renaming to standardize
    df = df.rename(columns=dict(
        wavelength = 'lbd',
        power_uW = 'power',
        hwp_angle = 'phi',
        hwp_angles = 'phi'
    ))

    df_list = [d for _, d in df.groupby(group_col)]
    peak_centers = detect_peaks(df_list, **detect_kwargs)

    if peak_centers.size == 0:
        peak_centers = np.array([[np.nan]]*n_peaks)
    elif peak_centers.ndim == 1:
        peak_centers = np.tile(peak_centers[:n_peaks, np.newaxis], (1, len(df_list)))
    else:
        peak_centers = peak_centers[:n_peaks, :]

    # fit individual detected peaks in the spectrum (fitting will handle NaN peak wvl gracefully)
    all_peak_fit_results = {}
    # for i, center in enumerate(peak_centers):
    for i, trajectory in enumerate(peak_centers):
        peak_id = f"peak{i+1}"
        try:
            peak_fit_results = fit_peak_in_series(
                spectra_df_list = df_list,
                model_spec = model_spec,
                peak_trajectory = trajectory,#center,
                roi_size = roi_size,
            )
            result_dicts = []
            for val, result in zip(values, peak_fit_results):
                # incompatible with composite peak models currently
                peak_num = 1
                result_dict = fit_result_to_dict(result, model_spec)
                area, area_stderr = get_peak_area(result, peak_num=peak_num)
                result_dict.update({
                    group_col: val,
                    'detected_peak': i+1,
                    f'peak{peak_num}_area': area,
                    f'peak{peak_num}_area_stderr': area_stderr,
                    'model_spec': model_spec,
                })
                result_dicts.append(result_dict)
            peak_fits_df = fit_dicts_to_df(result_dicts)
            all_peak_fit_results[peak_id] = peak_fits_df
        except Exception as e:
            continue

    if len(all_peak_fit_results) == 0:
        return pd.DataFrame()
    
    # we still want a dataframe (even with all NaNs) if fit failed
    full_df = pd.concat(all_peak_fit_results.values(), axis='rows', ignore_index=True)
    full_df['pump'] = df['pump'].iloc[0] if 'pump' in df.columns else 'unknown'
    return full_df


def fit_series_analysis(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    yerr_col: str = None,
    peak_col: str = 'detected_peak',
    model_spec: str = None,
    pre_filter: callable = None,   # optional function to trim data before fitting
    peaks: list[int] = None,
    weighting: Literal['none', 'signal', 'inverse-variance'] = 'none'
):
    """
    Generalized series fitter.
    - df: input data
    - x_col, y_col, yerr_col: columns for independent variable, dependent variable, and optional uncertainties
    - group_col: column to group by (e.g., 'detected_peak')
    - model_spec: fit model
    - pre_filter: optional function(df) -> df to trim/clean before fitting (e.g., 0.95*max truncation)
    - peak_idx: if group_col is provided, select a specific group
    """
    if df is None or df.empty:
        return pd.DataFrame()
    
    result_dicts = []
    model_results = {}
    # process provided peaks, or default to all
    valid_peaks = df[peak_col].unique().tolist()
    peaks = peaks or valid_peaks
    for peak_idx in peaks:
        if peak_idx not in valid_peaks:
            continue
        df_group = df[df[peak_col] == peak_idx] if peak_col else df.copy()
        if df_group.empty:
            continue

        if pre_filter is not None:
            df_group = pre_filter(df_group)
            if df_group.empty:
                continue
        try:
            x = df_group[x_col].values
            y = df_group[y_col].values
            y_stds = df_group[yerr_col].values if yerr_col else np.ones_like(y)
            mask = (~np.isnan(x)) & (~np.isnan(y))
            x, y, y_stds = x[mask], y[mask], y_stds[mask]       
            if weighting=='none':
                weights = None
            elif weighting == 'signal':
                ymax = np.nanmax(np.abs(y))
                weights = y / ymax if ymax > 0 else None
            elif weighting == 'inverse-std':
                floor = np.nanpercentile(y_stds, 10)
                weights = 1 / np.maximum(y_stds, floor)
            elif weighting == 'inverse-variance':
                if len(y_stds)!=0:
                    floor = np.nanpercentile(y_stds**2, 10)
                    weights = 1 / np.maximum(y_stds**2, floor)
                else:
                    weights = None
            else:
                raise NotImplementedError(f'Weighting {weighting} not implemented.')
            
            fit_result = fit_model(x=x, y=y, weights=weights, model_spec=model_spec)
        except Exception as e:
            # print(peak_idx, 'here', e, len(x), len(y))
            fit_result = None

        result_dict = fit_result_to_dict(fit_result, model_spec)
        result_dict.update({
            'detected_peak': peak_idx,
            'model_spec': model_spec
        })
        # keep lmfit.ModelResult for downstream covar access
        model_results[peak_idx] = fit_result
        result_dicts.append(result_dict)
    return pd.DataFrame(result_dicts), model_results


def add_metadata_to_df(
    df: pd.DataFrame,
    path: Path, 
    base_dir: Path,
) -> pd.DataFrame:
    from ..io_utils import extract_path_metadata
    metadata = extract_path_metadata(path, base_dir=base_dir)
    df['relative_path'] = str(path.relative_to(base_dir))
    if 'dot' in metadata:
        df['dot_id'] = metadata.get('dot', 'unknown')
    df['image_filter'] = metadata.get('image_filter', 'unknown')
    df['field'] = metadata.get('field', 'unknown')
    df['grid'] = metadata.get('grid', 'unknown')
    df['dataset'] = metadata.get('dataset', 'unknown')
    return df.copy()

def is_2d_model(model_spec):
    models2d = ['gaussian2d']
    if model_spec in models2d:
        return True
    else:
        return False

# def get_expected_param_names(model_spec):
#     # perform a "dummy" fit to access derived parameter names (e.g., peak_fwhm, peak_height)
#     model = make_model(model_spec)
#     x = np.linspace(1,10,10)
#     # if a 2D model
#     if is_2d_model(model_spec=model_spec):
#         y = np.linspace(1,10,10)
#         z = model.eval(x=x, y=y)
#         dummy_fit = model.fit(x=x, y=y, data=z)
#     else:
#         y = model.eval(x=x)
#         dummy_fit = model.fit(x=x, data=y)

#     return list(dummy_fit.params.keys())

def get_expected_param_names(model_spec):
    """Return raw + derived parameter names without failing."""
    from . import build_param_dict, make_params_from_dict
    model = make_model(model_spec)
    x = np.linspace(1, 10, 10)
    # build param dict to avoid NaNs
    param_dict = build_param_dict(model, x=x, y=np.ones_like(x))
    params = make_params_from_dict(model, param_dict)

    # for 1D
    try:
        if is_2d_model(model_spec):
            y = np.linspace(1, 10, 10)
            z = model.eval(x=x, y=y, params=params)
            dummy_fit = model.fit(data=z, x=x, y=y, params=params)
        else:
            y = model.eval(x=x, params=params)
            dummy_fit = model.fit(data=y, x=x, params=params)
        return list(dummy_fit.params.keys())
    except Exception as e:
        # fallback: just return the raw param names
        return list(model.param_names)



def fit_result_to_dict(fit_result, model_spec):
    """
    Converts fit parameters from lmfit.ModelResult to a dictionary
    """
    def safe_float(val):
        return float(val) if val is not None else np.nan
    
    param_names = get_expected_param_names(model_spec=model_spec)
    if not isinstance(fit_result, ModelResult):
        values_dict = {pname: np.nan for pname in param_names}
        errors_dict = {f"{pname}_stderr": np.nan for pname in param_names}
    else:
        params = fit_result.params
        values_dict = {pname: safe_float(params[pname].value) for pname in param_names}
        errors_dict = {f"{pname}_stderr": safe_float(params[pname].stderr) for pname in param_names}

    out_dict = values_dict | errors_dict
    # out_dict['model_spec'] = model_spec
    return out_dict


def fit_dicts_to_df(fit_dict_list):
    if fit_dict_list is None:
        return None
    df = pd.DataFrame(fit_dict_list)    
    return df


def is_covariance_bad(fit_result, relerr_thresh=2.0):
    for pname in fit_result.var_names:
        param = fit_result.params[pname]
        if param.stderr is None:
            return True
        val = np.abs(param.value)+1e-12
        relerr = np.abs(param.stderr/val)
        if relerr > relerr_thresh:
            return True
        else:
            return False

def df_params_to_numpy(df, columns = ['A', 'x0', 'y0', 'sigma_x', 'sigma_y', 'theta','C']):
    """
    Converts df columns to list of numpy arrays (to pass `eval_gaussian2d_fits()`)
    """
    lst = [df[col].values for col in columns]
    return lst


def lmfit_eval_from_popt(x, popt, fit_result):
  """
  Recycles the model contained in `fit_results` to be used as a callable
  """
  params = fit_result.params.copy()
  for i, name in enumerate(fit_result.var_names):
     params[name].set(value=popt[i])
  return fit_result.model.eval(params=params, x=x)


def make_lmfit_callable(fit_result):
  """
  Returns a callable f(x, popt) for evaluating an lmfit.ModelResult with ordered parameters
  """
  def f(x, popt):
    return lmfit_eval_from_popt(x, popt, fit_result)
  return f





# does this still work after the f(x, *pcov) change above?
# I modified this for compatibility with arbitrary lmfit models
def delta_method_lmfit(fit_result, x_new, x, y, alpha):
    """
    Function to calculate the confidence interval and prediction interval for any user-defined regression function using the delta-method as described in Sec 5.1 of the following online statistics lecture:
    https://jchiquet.github.io/MAP566/docs/regression/map566-lecture-nonlinear-regression.html
    by Greg Pelletier (gjpelletier@gmail.com)
    SYNTAX
    result = delta_method(pcov,popt,x_new,f,x,y,alpha)
    INPUT
    - pcov = variance-covariance matrix of the model parameters (e.g. from scipy or lmfit)
    - popt = optimum best-fit parameters of the regression function (e.g. from scipy or lmfit)
    - x_new = new x values to evaluate new predicted y_new values (e.g. x_new=linspace(min(x),max(x),100)
    - f = model function for scipy.opt_curve_fit with x as first argument and parameters as separate arguments. For example, if using the 4-parameter sigmoid function, then
      def f(x, A, gamma, tau, S):
          return (A-S) / ( 1 + exp(-gamma * (x - tau)) ) + S
    - x = observed x
    - y = observed y
    - alpha = significance level for the confidence/prediction interval (e.g. alpha=0.05 is the 95% confidence/prediction interval)
    OUTPUT
    - result = dictionary of output varlables with the following keys:
    - 'popt': optimum best-fit parameter values used as input
    - 'pcov': variance-covariance matrix used as input
    - 'alpha': input significance level for the confidence/prediction interval (e.g. alpha=0.05 is the 95% confidence/prediction interval)
    - 'x': observed x values used as input
    - 'y': observed y values used as input
    - 'yhat': predicted y at observed x values
    - 'x_new': new x-values used as input to evaluate unew predicted y_new values
    - 'y_new': new predicted y_new values at new x_new values
    - 'lwr_conf': lower confidence interval for each value in x_new
    - 'upr_conf': upper confidence interval for each value in x_new
    - 'lwr_pred': lower prediction interval for each value in x_new
    - 'upr_pred': upper prediction interval for each value in x_new
    - 'grad_new': derivative gradients at x_new (change in f(x_new) per change in each popt)
    - 'G_new': variance due to each parameter at x_new
    - 'GS_new': variance due to all parameters combined at x_new
    - 'SST': Sum of Squares Total
    - 'SSR': Sum of Squares Regression
    - 'SSE': Sum of Squares Error
    - 'MSR': Mean Square Regression
    - 'MSE': Mean Square Error of the residuals
    - 'syx': standard error of the estimate
    - 'nobs': number of observations
    - 'nparam': number of parameters
    - 'df': degrees of freedom = nobs-nparam
    - 'qt': 2-tailed t-statistic at alpha
    - 'Fstat': F-statistic = MSR/MSE
    - 'dfn': degrees of freedom for the numerator of the F-test = nparam-1
    - 'dfd': degrees of freedom for the denominator of the F-test = nobs-nparam
    - 'pvalue': signficance level of the regression from the probability of the F-test
    - 'rsquared': r-squared = SSR/SST
    - 'adj_rsquared': adjusted squared
    """
    # import numpy as np
    from scipy import stats
    import sys

    # handling in case invalid fit result is passed in
    if fit_result is None:
        return None

    # get callable function from lmfit.ModelResult
    f = make_lmfit_callable(fit_result)
    popt = np.array([fit_result.params[name].value for name in fit_result.var_names])
    pcov = fit_result.covar

    # if no coviance could be estimated, skip uncertainty analysis (bad fit)
    if pcov is None:
        return None

    # data validation before running
    for arr, name in zip([x,y,x_new, popt], ['x','y','x_new', 'popt']):
        ctrl = np.isreal(arr).all() and (not np.isnan(arr).any()) and (not np.isinf(arr).any()) and arr.ndim==1
        if not ctrl:
            print(f'Check {name}: it needs be a vector of real numbers with no infinite or nan values!','\n')
            sys.exit()
    ctrl =  np.size(x)==np.size(y)
    if not ctrl:
      print('Check x and y: x and y need to be the same size!','\n')
      sys.exit()
    ctrl = np.shape(pcov)[0]==np.shape(pcov)[1] and np.shape(pcov)[0]==np.size(popt)
    if not ctrl:
      print('Check pcov and popt: pcov must be a square covariance matrix for popt with dimensions length(popt) x length(popt)!!','\n')
      sys.exit()

    # calculate predicted y_new at each x_new
    y_new = f(x_new, popt)
    # calculate derivative gradients at x_new (change in f(x_new) per change in each popt)
    grad_new = np.empty(shape=(np.size(x_new),np.size(popt)))
    h = 1e-6       # h= small change for each popt to balance truncation error and rounding error of the gradient
    for i in range(np.size(popt)):
        # make a copy of popt
        popt2 = np.copy(popt)
        # gradient forward
        popt2[i] = (1+h) * popt[i]
        y_new2 = f(x_new, popt2)
        dy = y_new2 - y_new
        dpopt = popt2[i] - popt[i]
        grad_up = dy / dpopt
        # gradient backward
        popt2[i] = (1-h) * popt[i]
        y_new2 = f(x_new, popt2)
        dy = y_new2 - y_new
        dpopt = popt2[i] - popt[i]
        grad_dn = dy / dpopt
        # centered gradient is the average gradient forward and backward
        grad_new[:,i] = (grad_up + grad_dn) / 2
    # calculate variance in y_new due to each parameter and for all parameters combined
    G_new = np.matmul(grad_new,pcov) * grad_new         # variance in y_new due to each popt at each x_new
    GS_new = np.sum(G_new,axis=1)                       # total variance from all popt values at each x_new
    # lwr_conf and upr_conf are confidence intervals of the best-fit curve
    nobs = np.size(x)
    nparam = np.size(popt)
    df = nobs - nparam
    qt = stats.t.ppf(1-alpha/2, df)
    delta_f = np.sqrt(GS_new) * qt
    lwr_conf = y_new - delta_f
    upr_conf = y_new + delta_f
    # lwr_pred and upr_pred are prediction intervals of new observations
    yhat = f(x, popt)
    SSE = np.sum((y-yhat) ** 2)                 # sum of squares (residual error)
    MSE = SSE / df                              # mean square (residual error)
    syx = np.sqrt(MSE)                          # std error of the estimate
    delta_y = np.sqrt(GS_new + MSE) * qt
    lwr_pred = y_new - delta_y
    upr_pred = y_new + delta_y
    # optional additional outputs of regression statistics
    SST = np.sum(y **2) - np.sum(y) **2 / nobs  # sum of squares (total)
    SSR = SST - SSE                             # sum of squares (regression model)
    MSR = SSR / (np.size(popt)-1)              # mean square (regression model)
    Fstat = MSR / MSE           # F statistic
    dfn = np.size(popt) - 1    # df numerator = degrees of freedom for model = number of model parameters - 1
    dfd = df                    # df denomenator = degrees of freedom of the residual = df = nobs - nparam
    pvalue = 1-stats.f.cdf(Fstat, dfn, dfd)      # p-value of F test statistic
    rsquared = SSR / SST                                                        # ordinary rsquared
    adj_rsquared = 1-(1-rsquared)*(np.size(x)-1)/(np.size(x)-np.size(popt)-1)  # adjusted rsquared
    # make the dictionary of output variables from the delta-method
    result = {
            'popt': popt,
            'pcov': pcov,
            'alpha': alpha,
            'x': x,
            'y': y,
            'yhat': yhat,
            'x_new': x_new,
            'y_new': y_new,
            'lwr_conf': lwr_conf,
            'upr_conf': upr_conf,
            'lwr_pred': lwr_pred,
            'upr_pred': upr_pred,
            'grad_new': grad_new,
            'G_new': G_new,
            'GS_new': GS_new,
            'SST': SST,
            'SSR': SSR,
            'SSE': SSE,
            'MSR': MSR,
            'MSE': MSE,
            'syx': syx,
            'nobs': nobs,
            'nparam': nparam,
            'df': df,
            'qt': qt,
            'Fstat': Fstat,
            'dfn': dfn,
            'dfd': dfd,
            'pvalue': pvalue,
            'rsquared': rsquared,
            'adj_rsquared': adj_rsquared
            }
    return result