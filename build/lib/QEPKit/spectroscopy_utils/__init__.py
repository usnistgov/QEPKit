"""
Spectroscopy analysis from quantum dot experiments
    - I/O functions for expected file structure (e.g., data/<quadrant>/<grid>/<field>/dots/<dot>)
    - Peak detection and fitting
    - Power- and polarization- series analysis (FSS, saturation power)
"""

from .peaks import detect_peaks, infer_exciton_peak, get_peak_area, eval_peak_fits, wavelength_to_energy, remove_cosmic_rays_2d, remove_cosmic_rays_2d_fast
from .fitting import fit_peak_in_series

__all__ = [
    "detect_peaks",
    "infer_exciton_peak",
    "fit_peak_in_series",
    "get_peak_area",
    "eval_peak_fits",
    "wavelength_to_energy",
    "remove_cosmic_rays_2d",
    "remove_cosmic_rays_2d_fast"
]