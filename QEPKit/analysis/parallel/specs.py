from .batch import AnalysisSpec
from ..power_series import analyze_power_series
from ..polarization_series import analyze_polarization_series
from ..voltage_series import analyze_voltage_series
from ..fine_structure import analyze_fss
from ..saturation import analyze_saturation
from ..stark_tuning import analyze_stark_tuning
from ..localization import analyze_localization


def df_is_empty(result):
    df, _ = result
    return df.empty

def save_df_and_fig(result, dot_dir, prefix, pump):
    df, fig, ax = result
    if fig is not None:
        import matplotlib.pyplot as plt
        fig.savefig(dot_dir/f"{prefix}_{pump}.png", bbox_inches='tight')
        plt.close(fig)
    if df is not None and not df.empty:
        df.to_pickle(dot_dir/f"{prefix}_fits_{pump}.pkl")

def save_localizer_and_fig(result, field_dir, prefix, pump=None):
    fl, fig, ax = result
    if fl is None:
        return
    fl.save(field_dir/f'{prefix}.pkl')
    if fig is not None:
        import matplotlib.pyplot as plt
        fig.savefig(field_dir/'field_overlay.png', bbox_inches='tight')
        plt.close(fig)
        

POWER_SERIES_SPEC = AnalysisSpec(
    name="power_series",
    analysis_fn=analyze_power_series,
    empty_check=df_is_empty,
    save_fn = save_df_and_fig
)

SATURATION_SPEC = AnalysisSpec(
    name="saturation",
    analysis_fn=analyze_saturation,
    empty_check=df_is_empty,
    save_fn = save_df_and_fig
)

POLARIZATION_SERIES_SPEC = AnalysisSpec(
    name="polarization_series",
    analysis_fn=analyze_polarization_series,
    empty_check=df_is_empty,
    save_fn = save_df_and_fig
)

FSS_SPEC = AnalysisSpec(
    name="fss",
    analysis_fn=analyze_fss,
    empty_check=df_is_empty,
    save_fn = save_df_and_fig
)

LOCALIZATION_SPEC = AnalysisSpec(
    name = "localization",
    analysis_fn = analyze_localization,
    empty_check = df_is_empty,
    save_fn = save_localizer_and_fig
)

VOLTAGE_SERIES_SPEC = AnalysisSpec(
    name = 'voltage_series',
    analysis_fn = analyze_voltage_series,
    empty_check = df_is_empty,
    save_fn = save_df_and_fig
)

STARK_TUNING_SPEC = AnalysisSpec(
    name = 'stark_tuning',
    analysis_fn = analyze_stark_tuning,
    empty_check = df_is_empty,
    save_fn = save_df_and_fig
)
