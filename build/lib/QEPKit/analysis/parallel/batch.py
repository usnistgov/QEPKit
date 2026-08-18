"""
Single parallel worker and runner for parallelizing analyses for large amounts of pyQD data.
"""
import logging
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from typing import Callable
from dataclasses import dataclass

from ...logging_utils import init_worker_logging
from ...io_utils import extract_path_metadata

@dataclass(frozen=True)
class AnalysisSpec:
    name: str
    analysis_fn: Callable
    empty_check: Callable[[object], bool]
    save_fn: Callable

def path_matches_filters(path_meta: dict, match: dict) -> bool:
    for key, allowed in match.items():
        if allowed is None:
            continue
        if path_meta.get(key) not in allowed:
            return False
    return True

from copy import deepcopy
def deep_update(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and k in out:
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out

def analysis_worker(
    path: Path,
    spec: AnalysisSpec,
    base_dir,
    save_dir,
    analysis_kwargs: dict,
    analysis_overrides: list = None
):
    """
    Single process worker. Runs the analysis function defined in given `AnalysisSpec`
    base_dir: input data directory
    save_dir: parent analysis results directory
    """
    logger = logging.getLogger(spec.name)

    # update with any specific overrides
    path_meta = extract_path_metadata(path, base_dir=base_dir)
    kwargs = deepcopy(analysis_kwargs)
    for rule in analysis_overrides:
        if spec.name not in rule.get("analysis", {}):
            continue
        if path_matches_filters(path_meta, rule["match"]):
            kwargs = deep_update(kwargs, rule["analysis"][spec.name])

    try:
        output_dir = save_dir/path.relative_to(base_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        pump = kwargs.get('pump', "")
        # generalized return result here, saving handled by spec.save_fn
        result = spec.analysis_fn(
            path=path,
            base_dir=base_dir,
            **kwargs
        )
        # standardized return tuple from analysis
        _, fig, ax = result
        spec.save_fn(result, output_dir, f"{spec.name}", pump)

        # if plots requested, and no plotted data, log it?
        if analysis_kwargs.get('make_plot', True) and fig is None:
            logger.warning(f'Plotting Skipped: {path}')
        else:
            logger.info(f"Success: {path}")
        return {'path': path, 'status': "Success"}

    # log depening on which exception was raised
    except FileNotFoundError as e:
        logger.warning(f"No data found {path}")
    except RuntimeError as e:
        logger.warning(f"Runtime error {path}: {e}")
    except Exception:
        logger.exception(f"{path} Failed")

    return {'path': path, 'status': "Failed"}

def run_parallel(
    spec: AnalysisSpec,
    path_list: list,
    base_dir: Path,
    save_dir: Path,
    log_queue,
    max_workers: int,
    worker_kwargs: dict,
    analysis_overrides: list = None
):
    """
    Multiprocessing function to parallelize analyses for input paths.

    Args:
        path_list: list of paths to dot- or field- level directories
        base_dir: parent data directory
        save_dir: output parent analysis directory
    """
    desc = f"Processing {spec.name}"
    with ProcessPoolExecutor(max_workers=max_workers, initializer=init_worker_logging, initargs=(log_queue,)) as executor:
        futures = {
            executor.submit(
                analysis_worker,
                path = path,
                spec = spec,
                base_dir = base_dir,
                save_dir = save_dir,
                analysis_kwargs = worker_kwargs,
                analysis_overrides = analysis_overrides,
            ): path for path in path_list
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
            _ = future.result()