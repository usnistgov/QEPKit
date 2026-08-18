"""
Analysis helpers for analyzing spectral and spatial experimental data
e.g., extracting FSS, saturation power, peak areas, emitter positions w.r.t. fiducials, etc...
"""

from .power_series import (
    load_power_series_data,
    fit_power_series_peaks,
    plot_power_series,
    analyze_power_series
)

from .polarization_series import (
    load_polarization_series_data,
    fit_polarization_series_peaks,
    plot_polarization_series,
    analyze_polarization_series
)

from .voltage_series import (
    load_voltage_series_data,
    fit_voltage_series_peaks,
    plot_voltage_series,
    analyze_voltage_series
)

from .saturation import (
    load_saturation_data,
    fit_saturation_data,
    plot_saturation_curve,
    analyze_saturation,
)

from .fine_structure import (
    load_fss_data,
    fit_fss_data,
    plot_fss_curve,
    analyze_fss
)

from .stark_tuning import (
    load_stark_tuning_data,
    fit_stark_tuning_data,
    plot_stark_tuning_curve,
    analyze_stark_tuning
)

from .localization import *


# from .automate import (
#     batch,
#     specs,
# )

__all__ = [
    # power series
    "load_power_series_data",
    "fit_power_series_peaks",
    "plot_power_series",
    "analyze_power_series",

    # polarization series
    "load_polarization_series_data",
    "fit_polarization_series_peaks",
    "plot_polarization_series",
    "analyze_polarization_series",

    # voltage series
    "load_voltage_series_data",
    "fit_voltage_series_peaks",
    "plot_voltage_series",
    "analyze_voltage_series",
    
    # saturation curve analysis
    "load_saturation_data",
    "fit_saturation_data",
    "plot_saturation_curve",
    "analyze_saturation",

    "load_fss_data",
    "fit_fss_data",
    "plot_fss_curve",
    "analyze_fss",

    "load_tuning_data",
    "fit_tuning_data",
    "plot_tuning_curve",
    "analyze_tuning",

    # # automation
    # # "batch",
    # # "specs",

    # # localization
    # "load_calibration_array_images",
    # "localize_field",
    # "analyze_localization"
]