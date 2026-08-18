""" Base file loading utils """

import os, re
import pandas as pd
from skimage import io
from pathlib import Path
from tqdm import tqdm
from natsort import natsorted
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from .localization_utils import CalibrationModel, FieldLocalizer

# supported file type extensions for loading data and analysis results
SUPPORTED_EXTS = {'.pkl', '.pickle', '.parquet', '.csv'}
PREFFERED_EXTS = ['.parquet', '.pkl', '.pickle', '.csv']    # fastest to slowest ordering

# BPF_PATTERN = re.compile(r"(nm|bpf)", re.IGNORECASE)
# BPF_PATTERN = re.compile(r"^\d{3}nm(_bpf)?$")#, re.IGNORECASE)
# a new, more robust regex for general optical filters beyond just bandpass(including LPF, BPF, SPF, ...)
FILTER_PATTERN = re.compile(
    r"(?i)^(?:(?P<prefix>BPF|LP|SP|SPF|LPF)[-_]?)?"
    r"(?P<wavelength>\d+)"
    r"(?P<unit_wave>\s*nm)?"
    r"(?:[-_](?P<fwhm>\d+)(?P<unit_fwhm>\s*nm)?)?"
    r"(?:[-_]?(?P<suffix>BPF|LP|SP|SPF|LPF))?$"
)

DOT_PATTERN = re.compile(r"^d.*\d+")
PATH_LEVELS = [
    "dataset",
    "grid",
    "field",
    # "bpf",
    "image_filter",
    "dot",
]

class Field:
    """ Lightweight class to help in directory discovery """
    def __init__(self, rel_path:Path, dataset:str=None, grid:str=None, field:str=None):
        self.rel_path = rel_path
        self.dataset = dataset
        self.grid = grid
        self.field = field
        self.dot_pattern = DOT_PATTERN
        # self.bpf_pattern = BPF_PATTERN
        self.filter_pattern = FILTER_PATTERN
    
    def path(self, base_dir: Path) -> Path:
        return base_dir / self.rel_path
    
    def filter_dirs(self, base_dir, allowed_filters):
        field_abs = self.path(base_dir)
        if not field_abs.exists():
            return []
        
        # Updated to use the helper
        filters = [p for p in field_abs.iterdir() if p.is_dir() and is_valid_filter_name(p.name)]
        
        if allowed_filters is not None:
            filters = [b for b in filters if b.name in allowed_filters]
        if not filters:
            return [None]
        return filters

    def dot_dirs(self, base_dir:Path, filter_name:str, allowed_dots=None):
        field_abs = self.path(base_dir)
        if filter_name is not None:
            dot_base = field_abs/filter_name/'dots'
        else:
            dot_base = field_abs/'dots'
        if not dot_base.exists():
            return []
        all_dirs = [p for p in dot_base.iterdir() if p.is_dir()]
        if allowed_dots is not None:
            dot_dirs = [d for d in all_dirs if d.name in allowed_dots]
        else:
            dot_dirs = all_dirs
        return dot_dirs


# def is_field_dir(path: Path):
#     """
#     A directory is considered a "field" directory iff:
#         1. Image filter dirs exist within it (new hierarchy), OR
#         2. 'dots' or ['selected_dots.csv', '*localization*.pkl'] exist within it (old hierarchy)
#     Ignores anything with "_" in name
#     """
#     has_filter_dirs = any(p.is_dir() and FILTER_PATTERN.search(p.name) for p in path.iterdir())
#     has_dots = (path/'dots').exists()
#     has_localization = any(path.glob("*localization.pkl"))
#     # not_summary = 
#     # print(has_filter_dirs, has_dots, has_localization)
#     return has_filter_dirs or has_dots or has_localization

def is_field_dir(path: Path):
    # Updated to use the helper
    has_filter_dirs = any(p.is_dir() and is_valid_filter_name(p.name) for p in path.iterdir())
    has_dots = (path/'dots').exists()
    has_localization = any(path.glob("*localization.pkl"))
    return has_filter_dirs or has_dots or has_localization

def is_valid_filter_name(name: str) -> bool:
    """
    Checks if a string matches the optical filter pattern 
    AND contains at least one optical identifier (e.g., 'BPF', 'LP', or 'nm')
    to prevent matching pure numbers.
    """
    match = FILTER_PATTERN.match(name)
    if not match:
        return False
    
    meta = match.groupdict()
    # Ensure it's not just a pure number by checking for units/prefixes
    has_optical_identifier = any([
        meta.get('prefix'), 
        meta.get('suffix'), 
        meta.get('unit_wave'), 
        meta.get('unit_fwhm')
    ])
    
    return bool(has_optical_identifier)

def extract_path_metadata(path: Path, base_dir: Path = None) -> dict:
    """
    Extract hierarchical path metadata from a Path object.
    Assumes relative path structure:
        <dataset>/<grid>/<field>/<image_filter?>/dots/<dot>
    Returns:
        dict with keys: dataset, grid, field, image_filter, dot
    """
    if base_dir is not None:
        rel_path = path.relative_to(base_dir)
    else:
        rel_path = path
    parts = rel_path.parts
    meta = {
        'dataset': None,
        'grid': None,
        'field': None,
        # 'bpf': None,
        'image_filter': None,
        'dot': None
    }
    # simple heuristic for legacy vs new hierarchy
    if 'dots' in parts:
        dots_idx = parts.index('dots')
        # dataset / grid / field
        if dots_idx >= 3:
            meta['dataset'] = parts[0]
            meta['grid'] = parts[1]
            meta['field'] = parts[2]
        # optional BPF between field and dots
        if dots_idx == 4:
            meta['image_filter'] = parts[3]
        # the dot dir name itself
        if dots_idx + 1 < len(parts):
            meta['dot'] = parts[dots_idx + 1]
    else:
        # field-level path (no dots)
        if len(parts) >= 3:
            meta['dataset'] = parts[0]
            meta['grid'] = parts[1]
            meta['field'] = parts[2]
        if len(parts) >= 4:
            meta['image_filter'] = parts[3]
    return meta


def discover_fields(base_dir, path_filters, max_workers=8, return_relative=True):
    """
    Discovers all 'field' level directories under base_dir satisfying provided path filters
    Returns:
        - list of relative (optional full) `Fields` under base_dir
    """
    fields = []
    LEVEL_ORDER = ["dataset", "grid", "field"]
    skip_keywords = {
        "log", 'duplicate', 'analysis', 'template', 'script', 'calib_array', 'old'
    }
    def walk(path, depth):
        results = []
        level = LEVEL_ORDER[depth] if depth < len(LEVEL_ORDER) else None
        allowed = path_filters.get(level)
        for entry in path.iterdir():
            # skip if not a dir or selected ignore 
            if not entry.is_dir() or any(k in entry.name.lower() for k in skip_keywords):
                continue
            # otherwise, add to list if considered a "field" directory
            if is_field_dir(entry):
                if allowed and entry.name not in allowed:
                    continue
                # print(entry)
                field_path = entry.relative_to(base_dir) if return_relative else entry
                fields.append(Field(
                    rel_path = field_path,
                    dataset = entry.parent.parent.name,
                    grid = entry.parent.name,
                    field = entry.name
                ))
                continue
            if allowed and entry.name not in allowed:
                continue
            results.append((entry, depth + 1))
        return results

    stack = [(base_dir, 0)]
    futures = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        while stack or futures:
            while stack:
                path, depth = stack.pop()
                fut = executor.submit(walk, path, depth)
                futures[fut] = None
            for fut in list(as_completed(futures.keys())):
                try:
                    res = fut.result()
                    for r in res:
                        if isinstance(r, tuple):
                            stack.append(r)
                except Exception:
                    continue
                finally:
                    del futures[fut]
    return sorted(fields, key=lambda p: str(p.path))


def iter_dot_paths(fields, path_filters, base_dir=None):
    """
    Generator that yields the Path of each dot for all matching filters
    """
    allowed_filters = path_filters.get('image_filter', None)
    allowed_dots = path_filters.get('dot', None)
    for f in fields:
        for filter in f.filter_dirs(base_dir, allowed_filters):
            dots = f.dot_dirs(base_dir, filter.name if filter is not None else None, allowed_dots)
            for dot_path in dots:
                yield dot_path


def iter_field_paths(fields, path_filters, base_dir=None, include_filter=False):
    """
    Generator that yields the Path of each field (or child filter dir) for all matching filters
    """
    # given fields should already be filtered, but here just in case
    allowed_fields = path_filters.get('field')
    allowed_filters = path_filters.get('image_filter')
    for f in fields:
        if allowed_fields is not None and f.field not in allowed_fields:
            continue
        if include_filter:
            for img_filter in f.filter_dirs(base_dir, allowed_filters):
                if img_filter is None:
                    yield f.path(base_dir)
                else:
                    yield f.path(base_dir)/img_filter.name
        else:
            yield f.path(base_dir)


def load_file(path):
    """ Universal loader for a single file """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")
    name = path.name
    # if CSV, just load into DataFrame
    if name.endswith('.csv'):
        return pd.read_csv(path)
    # if pickle file, could be class objects, data, or analysis summaries
    elif name.endswith('.pkl'):
        obj = pd.read_pickle(path)
        # if custom class, use appropriate loader
        if isinstance(obj, dict):# and '__class__' in obj:
            if 'localization' in name:
                return FieldLocalizer.load(path)
            elif 'calib' in name:
                return CalibrationModel.load(path)
            else:
                return obj
        # otherwise just return the DataFrame (e.g., compatible with spectra data and analysis results)
        else:
            return obj
    elif name.endswith('.parquet'):
        return pd.read_parquet(path, engine='pyarrow')
    # images
    elif name.endswith('.tif'):    
        return io.imread(path)
    else:
        raise ValueError(f'Unsupported file type: {path}')


def parallel_loader(file_paths, loader_fn=load_file, max_workers=4):
    """
    Loads given list of file paths in parallel
    Returns:
        list of loaded files (in same order as file_paths)
    """
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        return list(tqdm(executor.map(loader_fn, file_paths), total=len(file_paths), desc='loading files'))


def serial_loader(file_paths, loader_fn):
    """
    Loads given list of file paths in series
    """
    return list(loader_fn(f) for f in tqdm(file_paths, desc='loading files'))


def load_series(
    path: Path,
    subdir: str,
    ext_filter: list = SUPPORTED_EXTS,
    rename_map: dict = None
) -> pd.DataFrame:
    """
    Generic loader for dot-level series data (power, voltage, polarization, etc.).
    Returns a single concatenated DataFrame for the entire series.
    """
    data_dir = path/subdir if subdir else path
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Directory {data_dir} does not exist or is not a directory.")

    # find all files matching the extension filter
    files = natsorted([
        f for f in data_dir.iterdir()
        if ext_filter is None or f.suffix.lower() in ext_filter
    ])
    if not files:
        return pd.DataFrame()

    dfs = []
    for f in files:
        try:
            df = load_file(f)
            # add pump type based on filename convention (if available) for downstream analysis
            if 'led' in f.name.lower():
                continue    # skip LED series for now
                # df['pump'] = 'led'
            else:
                df['pump'] = 'laser'
            if rename_map:
                df = df.rename(columns=rename_map)
            dfs.append(df.reset_index(drop=True))
        except Exception as e:
            continue
    if not dfs:
        return pd.DataFrame()
    
    # concatenate all pieces into a single DataFrame
    full_df = pd.concat(dfs, axis=0, ignore_index=True)
    return full_df

def load_analysis_result(
    path: Path,
    file_pattern: str,
    ext_filter: list = SUPPORTED_EXTS,
    rename_map: dict = None
) -> pd.DataFrame:
    """
    Generic loader for dot-level series data (power, voltage, polarization, etc.).
    Returns a single concatenated DataFrame for the entire series.
    """
    data_dir = path
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Directory {data_dir} does not exist or is not a directory.")
    files = list(data_dir.glob(file_pattern))
    if not files:
        raise FileNotFoundError(f"No files found in {path} matching pattern {file_pattern} and extensions {ext_filter}")
    try:
        data = load_file(files[0])
        if rename_map:
            data = data.rename(columns=rename_map)
        return data
    except Exception as e:
        raise RuntimeError(f"Failed to load file {files[0]}: {e}")


# TMP HELPERS
import shutil

def convert_pkl_to_parquet(input_path, base_dir, output_base_dir, subdir='power_series'):
    # converts raw data file from .pkl to .parquet
    df = load_series(input_path, subdir=subdir)
    path_meta = extract_path_metadata(input_path, base_dir=base_dir)

    if path_meta.get('image_filter') is None:
        save_path = output_base_dir/path_meta.get('dataset')/path_meta.get('grid')/path_meta.get('field')/'dots'/path_meta.get('dot')/subdir
    else:
        print('not implemented with image filter yet')
    
    save_path.mkdir(exist_ok=True, parents=True)
    # save_path = output_path if subdir is None else output_path/subdir
    df.to_parquet(path=save_path/'power_series.parquet', engine='pyarrow')

def copy_roi_images(dot_dir: Path, base_dir: Path, output_base_dir: Path):
    """
    Copies all ROI .tif files from a dot directory to the shared dataset.
    """
    try:
        path_meta = extract_path_metadata(dot_dir, base_dir=base_dir)
        if path_meta.get('image_filter') is None:
            save_dir = output_base_dir / path_meta.get('dataset', 'unnamed_ds') / path_meta.get('grid', 'unnamed_grid') / path_meta.get('field', 'unnamed_field') / 'dots' / path_meta.get('dot', 'unnamed_dot')
        else:
            return "Skipped: image filter not implemented"
        save_dir.mkdir(exist_ok=True, parents=True)
        copied = []
        # Iterating over all .tif files in the target dot directory
        for tif_file in dot_dir.glob('roi*.tif'):
            shutil.copy2(tif_file, save_dir / tif_file.name)
            copied.append(tif_file.name)
        if not copied:
            return f"Warning: No ROI .tif files found in {dot_dir.name}"
        return f"Success: {dot_dir.name} -> {', '.join(copied)}"
    except Exception as e:
        return f"Error processing {dot_dir.name}: {str(e)}"

def copy_and_rename_images(input_path, base_dir, output_base_dir, subdir='master_field_images'):
    # Logic to copy+rename 2 images: "*vis*.tif" and "*QD*.tif" patterns
    try:
        path_meta = extract_path_metadata(input_path, base_dir=base_dir)
        
        # Images are at the field level, so we don't go down to the 'dots' folder
        if path_meta.get('image_filter') is None:
            # Using .get() fallbacks to prevent errors if the dict is incomplete during testing
            save_dir = output_base_dir / path_meta.get('dataset', 'unnamed_ds') / path_meta.get('grid', 'unnamed_grid') / path_meta.get('field', 'unnamed_field')
        else:
            return "Skipped: image filter not implemented"
            
        save_dir.mkdir(exist_ok=True, parents=True)
        copied = []
        
        # Glob for the vis image
        input_path = input_path/subdir
        vis_files = list(input_path.glob('*vis*.tif'))
        if vis_files:
            # copy2 preserves file metadata like creation/modification dates
            shutil.copy2(vis_files[0], save_dir / 'vis.tif')
            copied.append('vis.tif')
            
        # Glob for the QD image
        qd_files = list(input_path.glob('*QD*.tif'))
        if qd_files:
            shutil.copy2(qd_files[0], save_dir / 'qd.tif')
            copied.append('qd.tif')
            
        if not copied:
            return f"Warning: No target images found in {input_path.name}"
            
        return f"Success: {input_path.name} -> {', '.join(copied)}"
        
    except Exception as e:
        return f"Error processing {input_path.name}: {str(e)}"
    
def copy_misc_field_files(input_path, base_dir, output_base_dir, subdir=None):
    # Logic to copy+rename 2 images: "*vis*.tif" and "*QD*.tif" patterns
    try:
        path_meta = extract_path_metadata(input_path, base_dir=base_dir)
        
        # Images are at the field level, so we don't go down to the 'dots' folder
        if path_meta.get('image_filter') is None:
            # Using .get() fallbacks to prevent errors if the dict is incomplete during testing
            save_dir = output_base_dir / path_meta.get('dataset', 'unnamed_ds') / path_meta.get('grid', 'unnamed_grid') / path_meta.get('field', 'unnamed_field')
        else:
            return "Skipped: image_filter not implemented"
        save_dir.mkdir(exist_ok=True, parents=True)
        copied = []
        file_pats = ['filtered_dots.pkl', '*dot_distances.pkl', '*time_dict.pkl']
        for pat in file_pats:
            files = list(input_path.glob(pat))
            shutil.copy2(files[0], save_dir / files[0].name)
            copied.append(files[0].name)
        if not copied:
            return f"Warning: No target images found in {input_path.name}"
        return f"Success: {input_path.name} -> {', '.join(copied)}"
    except Exception as e:
        return f"Error processing {input_path.name}: {str(e)}"