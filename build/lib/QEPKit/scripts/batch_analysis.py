"""
The universal QEPKit analysis script with CLI support.
"""
import os
import yaml
import argparse
import time
import multiprocessing as mp
from pathlib import Path
from copy import deepcopy

# from QEPKit.analysis.parallel.specs import (
#     POWER_SERIES_SPEC, SATURATION_SPEC, POLARIZATION_SERIES_SPEC, VOLTAGE_SERIES_SPEC, STARK_TUNING_SPEC,
#     FSS_SPEC, LOCALIZATION_SPEC
# )

MAX_WORKERS = max(1, os.cpu_count()-1)

# ANALYSIS_REGISTRY = {
#     "power_series": POWER_SERIES_SPEC,
#     "saturation": SATURATION_SPEC,
#     "polarization_series": POLARIZATION_SERIES_SPEC,
#     "fss": FSS_SPEC,
#     "voltage_series": VOLTAGE_SERIES_SPEC,
#     "stark_tuning": STARK_TUNING_SPEC,
#     "localization": LOCALIZATION_SPEC
# }
ANALYSIS_NAMES = [
    "power_series", "saturation", "polarization_series", "fss", "voltage_series", "stark_tuning", "localization"
]

COMPILE_TARGETS = {
    'spectra': {'power_series', 'polarization_series', 'voltage_series', 'saturation', 'fss', 'stark_tuning'},
    'localization': {'localization'},
    'navigation': {'navigation'}
}

FILE_PATTERNS = {
    'power_series': '*power_series*.pkl',
    'saturation': '*saturation*.pkl',
    'polarization_series': '*polarization_series*.pkl',
    'fss': '*fss*.pkl',
    'voltage_series': '*voltage_series*.pkl',
    'stark_tuning': '*stark_tuning*.pkl',
    'localization': '*localization.pkl'
}

def get_parser():
    parser = argparse.ArgumentParser(
        prog="qepkit-analyze",
        description="The universal QEPKit batch analysis script."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("batch_analysis_config.yaml"),
        help="Path to the YAML configuration file for this experiment."
    )
    parser.add_argument("--run", nargs="+", choices=ANALYSIS_NAMES, help='Which analyses to run')
    parser.add_argument("--compile", nargs="+", choices=list(COMPILE_TARGETS.keys()), help='Which result types to compile')
    parser.add_argument("--compile-only", action='store_true', help='Skip analysis and only run compilation')
    parser.add_argument("--no-compile", action='store_true', help='Disable all result compilation')
    parser.add_argument("--no-galleries", action='store_true', help='Do not create HTML galleries')
    parser.add_argument("--gallery-only", action="store_true", help="Skip data compilation; only create HTML galleries")
    return parser

def parse_args():
    return get_parser().parse_args()

def resolve_datasets(data_dir: Path, path_filters: dict, analysis_dir: Path):
    ignore_names = ['logs', analysis_dir.name]
    all_dirs = [d.name for d in data_dir.iterdir() if d.is_dir() and d.name.lower() not in ignore_names]
    requested = path_filters.get('dataset')
    if requested is None: return all_dirs
    return [d for d in requested if d in all_dirs]

def resolve_compile_dirs(analysis_dir: Path):
    ignore_names = ['logs', analysis_dir.name]
    return [d for d in analysis_dir.iterdir() if d.is_dir() and d.name.lower() not in ignore_names]

def main(args):
    from QEPKit.io_utils import discover_fields, iter_dot_paths, iter_field_paths
    from QEPKit.summary import run_compilation, create_master_galleries
    from QEPKit.logging_utils import setup_analysis_loggers
    from QEPKit.analysis.parallel.batch import run_parallel

    from QEPKit.analysis.parallel.specs import (
        POWER_SERIES_SPEC, SATURATION_SPEC, POLARIZATION_SERIES_SPEC, VOLTAGE_SERIES_SPEC, STARK_TUNING_SPEC,
        FSS_SPEC, LOCALIZATION_SPEC
    )

    ANALYSIS_REGISTRY = {
        "power_series": POWER_SERIES_SPEC,
        "saturation": SATURATION_SPEC,
        "polarization_series": POLARIZATION_SERIES_SPEC,
        "fss": FSS_SPEC,
        "voltage_series": VOLTAGE_SERIES_SPEC,
        "stark_tuning": STARK_TUNING_SPEC,
        "localization": LOCALIZATION_SPEC
    }
    # define internally so it can access registry
    def resolve_run_and_compile(args):
        if args.compile_only and args.no_compile:
            raise ValueError("Cannot use --compile-only with --no-compile")
        if args.run is None:
            selected_specs = list(ANALYSIS_REGISTRY.values())
        else:
            selected_specs = [ANALYSIS_REGISTRY[name] for name in args.run]
        selected_names = {spec.name for spec in selected_specs}

        if args.no_compile:
            compile_config = None
        else:
            compile_keys = args.compile or COMPILE_TARGETS.keys()
            compile_config = {}
            for key in compile_keys:
                compile_config[key] = {
                    'enabled': True if not selected_names else bool(COMPILE_TARGETS[key] & selected_names),
                    'summary': not args.gallery_only,
                    'gallery': not args.no_galleries,
                }
        if args.compile_only:
            selected_specs = []
        return selected_specs, compile_config 

    # 1. Resolve configuration
    config_path = args.config.resolve()
    
    if config_path.is_dir():
        config_path = config_path / "batch_analysis_config.yaml"

    if not config_path.exists():
        raise FileNotFoundError(f"Could not find configuration file at {config_path}")

    with open(config_path, 'r') as f:
        yaml_config = yaml.safe_load(f)

    # 2. Dynamic Directories based on YAML location
    analysis_dir = config_path.parent
    data_dir_str = yaml_config.get('data_dir', '.')
    data_dir = (analysis_dir / data_dir_str).resolve()
    
    path_filters = yaml_config.get('path_filters', {})
    analysis_config = deepcopy(yaml_config.get('defaults', {}))
    analysis_overrides = yaml_config.get('overrides', [])

    selected_specs, compile_config = resolve_run_and_compile(args)
    compile_only = args.compile_only or (args.compile and args.run is None)

    # 3. Print Header
    print("="*60)
    print("QD ANALYSIS")
    if compile_only:
        print("RUN: None, compile only")
    else:    
        print("RUN:", [s.name for s in selected_specs])
    if compile_config:
        print("COMPILE:", {k: v for k, v in compile_config.items() if v["enabled"]})
    else:
        print("COMPILE: disabled")
    print("="*60)

    # 4. Processing Loop
    LOG_QUEUE, listener = None, None
    datasets = resolve_datasets(data_dir, path_filters, analysis_dir)
    dataset_filters = deepcopy(path_filters)
    
    try:
        if not compile_only:
            log_dir = analysis_dir / 'logs'
            log_dir.mkdir(exist_ok=True, parents=True)
            LOG_QUEUE, listener = setup_analysis_loggers(analysis_dir, [spec.name for spec in selected_specs])
            
            for dataset in datasets:
                print(f'processing dataset: {dataset}')
                dataset_filters['dataset'] = [dataset]   
                fields = discover_fields(data_dir, path_filters=dataset_filters, return_relative=True)
                
                for spec in selected_specs:
                    base_dir = data_dir if spec.name in ['power_series', 'polarization_series', 'localization'] else analysis_dir
                    target_level = 'field' if spec.name == 'localization' else 'dot'
                    
                    if target_level == 'field' and spec.name != 'localization':
                        path_iter = iter_field_paths(fields=fields, path_filters=dataset_filters, base_dir=base_dir)
                    elif target_level == 'field' and spec.name == 'localization':
                        path_iter = iter_field_paths(fields=fields, path_filters=dataset_filters, base_dir=base_dir, include_filter=True)
                    else:
                        path_iter = iter_dot_paths(fields=fields, path_filters=dataset_filters, base_dir=base_dir)
                    
                    path_list = list(path_iter)

                    run_parallel(
                        spec = spec,
                        path_list = path_list,
                        base_dir = base_dir,
                        save_dir = analysis_dir,
                        log_queue = LOG_QUEUE,
                        max_workers = MAX_WORKERS,
                        worker_kwargs = analysis_config.get(spec.name, {}),
                        analysis_overrides = analysis_overrides
                    )
        
        # 5. Compilation
        if compile_config is not None:
            compile_dirs = resolve_compile_dirs(analysis_dir)
            compile_fields = discover_fields(analysis_dir, {}, return_relative=True)
            if not compile_dirs:
                print("No compile directories found, skipping compilation")
            else:
                summaries, html_dict = run_compilation(
                    fields = compile_fields,
                    analysis_dir = analysis_dir,
                    compile_dirs = compile_dirs,
                    compile_config = compile_config,
                    file_patterns = FILE_PATTERNS,
                    max_workers = MAX_WORKERS,
                )
                create_master_galleries(
                    analysis_dir = analysis_dir,
                    html_dict = html_dict
                )
    finally:
        if listener is not None:
            listener.stop()


# --- NEW: The CLI Entry Point ---
def main_cli():
    """This function is called when the user types 'qepkit-analyze' in the terminal."""
    mp.freeze_support()
    t0 = time.time()
    cli_args = parse_args()
    main(cli_args)
    print(f"time: {time.time()-t0:.2f} s")

if __name__ == "__main__":
    main_cli()