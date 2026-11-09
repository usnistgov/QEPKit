# analysis/gds_utils/targeted_layout.py
import sys
import re
import time
import gdstk
import itertools
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path

from matplotlib import patches
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection, LineCollection

from shapely.strtree import STRtree
from shapely.ops import unary_union
from shapely.affinity import translate, rotate
from shapely.geometry import box, Polygon, MultiPolygon

from .utils import cell_area
# from .fiducial_layout import LayoutSpec
from .configs import DeviceSpec, LibrarySpec, LabelSpec, AssignmentSpec, LayoutSpec
from .text import (
    text_to_polygons,
    load_fonts,
    get_font_scale,
)

from typing import Union, Dict, List
from functools import wraps

import logging

def timeit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        t1 = time.time()
        print(f"[TIMER] {func.__name__}: {t1-t0:.3f}s")
        return result
    return wrapper

class TargetedLayout:
    """Engine for assigning and assembling customized nanophotonic devices onto a pre-existing fiducial layout.

    The TargetedLayout class uses experimental spectral and spatial data, 
    checks spectral compatibility and spatial overlap constraints, and programmatically 
    places the corresponding device footprints into a final hierarchical GDSII mask.

    Attributes:
        df (pd.DataFrame): The experimental dataset containing emitter coordinates and properties, continuously updated with assignment states.
        layout_spec (LayoutSpec): The structural hierarchy of the fiducial mask.
        footprint_library (gdstk.Library): The loaded GDS library containing device footprint cells.
        reference_library (gdstk.Library): The loaded GDS library containing fiducial/marker patterns.
        output_library (gdstk.Library): The fully assembled final GDS library.
    """
    def __init__(
        self,
        df: pd.DataFrame,
        layout_spec: LayoutSpec,
        footprint_library_spec: LibrarySpec,#Union[str, Path, gdstk.Library],
        reference_library_spec: LibrarySpec,#Optional[Union[str, Path, gdstk.Library]],
        label_spec: LabelSpec,
        device_specs: dict,
        assignment_spec = AssignmentSpec,
    ):
        """Initializes the TargetedLayout engine.

        Args:
            df (pd.DataFrame): The experimental dataset containing emitter coordinates and properties.
            layout_spec (LayoutSpec): Specification defining the hierarchy (quadrants, grids, fields) and coordinate mapping.
            footprint_library_spec (LibrarySpec): Specification for the GDS library containing device footprints.
            reference_library_spec (LibrarySpec): Specification for the GDS library containing the base fiducial patterns.
            label_spec (LabelSpec): Specification for device text labeling parameters (font, anchor, layer).
            device_specs (dict): Dictionary mapping device string names to `DeviceSpec` objects.
            assignment_spec (AssignmentSpec, optional): Specification defining assignment logic and conflict resolution thresholds.
        """
        # setup some logging
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)
        # Prevent adding multiple handlers if the cell is run multiple times in Jupyter
        if not self.logger.handlers:
            # 1. Console/Jupyter Output
            c_handler = logging.StreamHandler(sys.stdout)
            c_handler.setFormatter(logging.Formatter('%(message)s'))
            self.logger.addHandler(c_handler)
            # 2. File Output
            f_handler = logging.FileHandler('layout_generation.log', mode='w')
            f_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(f_handler)

        self.history = {}   # record of dataframe states

        # cleans df and prepares necessary rows
        self.df = self._initialize_df(df=df) 
        self.logger.info(f"Initialized TargetedLayout with {len(self.df)} target emitters.")

        self.assignment_spec = assignment_spec
        self.layout_spec = layout_spec

        # import the libraries and clean to prevent conflicts with output lib convention
        self.footprint_spec = footprint_library_spec
        self.reference_spec = reference_library_spec
        if footprint_library_spec is not None:
            self.footprint_library = footprint_library_spec.load()
        else:
            self.footprint_library = None
        if reference_library_spec is not None:
            self.reference_library = reference_library_spec.load()
        else:
            self.reference_library = None
        if "TOP" in [c.name for c in self.reference_library.cells]:
            self.reference_library.rename_cell("TOP", "TOP_REF")
        self.footprint_cells = {c.name: c for c in self.footprint_library.cells}
        self.reference_cells = {c.name: c for c in self.reference_library.cells}

        # footprint-specific DeviceSpecs for device assignment and trimming
        self.device_specs = device_specs or {name: DeviceSpec() for name in self.footprint_cells.keys()}
        self.device_priority = {name: spec.priority for name, spec in self.device_specs.items()}
        self.device_rotations = {name: spec.rotations or [0] for name, spec in self.device_specs.items()}
        self.compatibility_df = self._build_compatibility_df()    # df to record dot-device spectral compatibility
        self.failed_device_types = set()                          # records devices that were not assigned successfully

        # shapely geometries for overlap detection
        self.marker_bboxes = self._extract_cell_bboxes(target_cells=self.assignment_spec.marker_names)
        self.marker_tree = STRtree(self.marker_bboxes)
        self.footprint_areas = {name: cell_area(cell) for name, cell in self.footprint_cells.items()}
        self.footprint_polys = self._extract_footprint_polygons(
            layer=self.footprint_spec.input_layers['etch'][0],
            datatype=self.footprint_spec.input_layers['etch'][1])
        self.undercut_polys = {dev_name: poly.buffer(3) for dev_name, poly in self.footprint_polys.items()}
        self.footprint_bboxes = self._extract_footprint_bboxes(pad=0.0)

        # setup fonts and determine correct pt->um scaling
        load_fonts(font_dir = Path(__file__).parent/'fonts')
        self.label_spec = label_spec
        self.font_scale = get_font_scale(font=label_spec.font, height_um=label_spec.height)

        # --- THE FIX: DYNAMIC COORDINATE SYSTEM ---
        self.hierarchy_coords = self._build_hierarchy_coords()
        self._build_global_origins()
        # ------------------------------------------

        # private attributes & flags
        self._output_library = None
        self._assembled_cells = None
        self._label_cells = None
        self._overlap_graph = None
        self._hierarchy_cells = None
        self._labels_dirty = True
        self._devices_dirty = True
        self._graph_dirty = True
        self._hierarchy_dirty = True

    @property
    def output_library(self):
        if self._output_library is None or any([self._devices_dirty, self._hierarchy_dirty, self._labels_dirty]):
            self._build_output_library()
        return self._output_library
    @property
    def assembled_cells(self):
        if self._assembled_cells is None or any([self._devices_dirty, self._labels_dirty]):
            self._build_all_assembled_device_cells()
        return self._assembled_cells
    @property
    def label_cells(self):
        if self._label_cells is None or self._labels_dirty:
            self._build_all_label_cells(layer=self.label_spec.layer, anchor=self.label_spec.anchor, font=self.label_spec.font)
        return self._label_cells
    @property
    def hierarchy_cells(self):
        if self._hierarchy_cells is None or self._hierarchy_dirty:
            self._build_device_hierarchy()
        return self._hierarchy_cells
    @property
    def overlap_graph(self):
        if self._overlap_graph is None or self._graph_dirty:
            self._build_overlap_graph(mode=self.assignment_spec.overlap_mode, thresh=self.assignment_spec.overlap_thresh)
        return self._overlap_graph

    def _build_hierarchy_coords(self) -> Dict[str, Dict]:
        coords = {}
        for level in self.layout_spec.levels:
            lvl_dict = {}
            start_x = -((level.columns - 1) * level.pitch_x) / 2.0
            start_y = ((level.rows - 1) * level.pitch_y) / 2.0
            
            for c in range(level.columns):
                for r in range(level.rows):
                    x = start_x + (c * level.pitch_x)
                    y = start_y - (r * level.pitch_y)
                    
                    # The name_formatter is now the ULTIMATE source of truth!
                    sub_id = level.name_formatter(c, r) if level.name_formatter else f"{c}x{r}"
                    
                    # We just map the formatter's exact string to the coordinates
                    lvl_dict[sub_id] = (x, y)
                    
            coords[level.child.lower()] = lvl_dict
        return coords
    
    ###############################################################
    ######################## PUBLIC METHODS #######################
    ###############################################################
    # def compute_spectral_restrictiveness(self, device_name):
    #     spec = self.device_specs.get(device_name, None)
    #     if spec is None:
    #         return 0
    #     compatible_dots = self.df[
    #         self.df['x_wavl'].between(spec['center'] - spec['fwhm']/2,
    #                                   spec['center'] + spec['fwhm']/2)
    #     ]
    #     return 1/max(len(compatible_dots), 1)   # more restrictive = higher value

    # def _is_compatible(self, emitter_idx, device_type):
    #     """ Helper to determine if dot-device pair was deemed compatible """
    #     if self.compatibility_df is None:
    #         return True
    #     return self.compatibility_df.at[emitter_idx, device_type]

    @classmethod
    def from_snapshot(cls, snapshot_df: pd.DataFrame, base_layout: "TargetedLayout") -> "TargetedLayout":
        """Creates a new TargetedLayout instance from a specific dataframe state snapshot.

        This is useful for reverting to or inspecting a specific state in the assignment history.

        Args:
            snapshot_df (pd.DataFrame): The dataframe snapshot to initialize with.
            base_layout (TargetedLayout): The existing layout instance to inherit configuration specs from.

        Returns:
            TargetedLayout: A new instance initialized with the snapshot's dataset state.
        """
        return cls(
            df = snapshot_df.copy(),
            device_specs = base_layout.device_specs,
            assignment_spec = base_layout.assignment_spec,
            label_spec = base_layout.label_spec,
            reference_library_spec = base_layout.reference_spec,
            footprint_library_spec = base_layout.footprint_spec,
            layout_spec = base_layout.layout_spec
        )

    # @classmethod
    # def get_field_coords(self):
    #     """Generates a dictionary of field labels and their coordinates relative to the grid center.

    #     Returns:
    #         dict: Mapping of field IDs (e.g., 'A1') to (x, y) coordinate tuples.
    #     """
    #     field_dict = dict()
    #     letters = list(string.ascii_uppercase[:9])
    #     field_origins = np.ndarray((9,9), dtype=tuple)
    #     for row in range(len(field_origins[0])):
    #         for col in range(len(field_origins[1])):
    #             origin = (-200+50*col, 200-50*row)        # determined from GDS array layout
    #             field_id = letters[col]+str(row+1)
    #             field_dict[field_id] = origin
    #     return field_dict

    def compute_priority(
        self,
        priority_map=None,
        size_tol=0.1,
        balance_weight=0.0,
    ):
        """Calculates and populates the assignment priority score for each device.

        Used primarily for conflict resolution (e.g., MWIS trimming). If no priority map is provided, 
        it defaults to a heuristic scoring system based on device footprint area and dataset distribution balance.

        Args:
            priority_map (dict, optional): Custom dictionary mapping device names to base priority scores.
            size_tol (float, optional): Fractional area tolerance for grouping devices into the same size bin. Defaults to 0.1.
            balance_weight (float, optional): Weight (0.0 to 1.0) applied to maintaining an even distribution of device types. Defaults to 0.0.
        """
        # if no user-defined priority map, default to size+num devices priority
        if priority_map is None:
            sorted_devices = sorted(self.footprint_areas.items(), key=lambda x: -x[1])
            groups = []
            current_group = []
            for name, area in sorted_devices:
                if not current_group:
                    current_group.append(name)
                    base_area = area
                    continue
                if abs(area-base_area)/base_area <= size_tol:
                    current_group.append(name)
                else:
                    groups.append(current_group)
                    current_group = [name]
                    base_area = area
            if current_group:
                groups.append(current_group)
            # a simple integer scoring based on footprint size 
            priority_map = {}
            for score, group in enumerate(reversed(groups), start=1):
                for name in group:
                    priority_map[name] = score
        # normalize scores to [0,1]
        max_score = np.max(list(priority_map.values()))
        base_scores = {name: score/max_score for name, score in priority_map.items()}
        counts = self.df['device_type'].value_counts(dropna=True)
        max_counts = counts.max() if not counts.empty else 1
        norm_counts = {name: counts.get(name, 0)/max_counts for name in priority_map}
        # include coverage_score
        def score_fn(name):
            if name is None:
                return 0
            base = base_scores.get(name, 0)
            balance = norm_counts.get(name, 0)
            return (
                (1-balance_weight)*base +
                balance_weight*(1-balance)
            )
        # assign priority scores to the devices
        self.df['priority'] = self.df['device_type'].map(score_fn)


    @timeit
    def run_auto_assignment(self) -> List:
        """Assigns devices to targeting emitters using a compatibility-aware, round-robin scheme.

        Sorts devices into size bins, evaluates spectral compatibility, assigns them iteratively, 
        and resolves physical overlaps. 
        """
        self.logger.info("Starting auto-assignment and overlap resolution...")
        total_targets = len(self.df)

        # trim_options = trim_options or {'size_tol': 0.1, 'balance_weight': 0.5}
        size_bins = self._bin_devices_by_size(tol=self.assignment_spec.size_thresh)

        # --- Log the Binning Summary ---
        self.logger.info(f"\nGrouped footprint library into {len(size_bins)} size-ranked bins:")
        for i, bin_devices in enumerate(size_bins):
            dev_names = [name for name, _ in bin_devices]
            # bin_devices contains tuples of (name, area), so we can extract the average area per bin
            avg_area = sum([area for _, area in bin_devices]) / len(bin_devices)
            self.logger.info(f"  - Bin {i+1}: {dev_names} (~{avg_area:.1f} µm²)")
        self.logger.info("-" * 40) # visual separator
        # ------------------------------------

        for i, bin_devices in enumerate(size_bins):
            if not bin_devices:
                continue
            device_list = [name for name, _ in bin_devices]
            num_devices = len(device_list)

            self.logger.info(f"\n[{i+1}/{len(size_bins)}] Assigning size bin: {device_list} (Default orientations)")

            # device_indices = {name: idx for idx, name in enumerate(device_list)}
            # --- Default orientation pass ---
            mask = self.df['device_type'].isna()
            unassigned = self.df.loc[mask].index
            if len(unassigned) == 0:
                continue
            # Compatibility matrix: candidate_dots x devices in bin
            compat_matrix = self.compatibility_df.loc[unassigned, device_list].to_numpy(dtype=bool)
            candidate_mask = compat_matrix.any(axis=1)
            candidate_dots = unassigned[candidate_mask]
            compat_matrix = compat_matrix[candidate_mask, :]
            num_candidates = len(candidate_dots)
            if num_candidates == 0:
                continue
            # Round-robin assignment per bin
            # Build a per-dot list of compatible devices
            assigned_devices = []
            device_counters = np.zeros(num_devices, dtype=int)  # track counts per device
            for j in range(num_candidates):
                compatible_indices = np.flatnonzero(compat_matrix[j])
                # pick the compatible device with the fewest current assignments
                counts = device_counters[compatible_indices]
                chosen_idx = compatible_indices[np.argmin(counts)]
                assigned_devices.append(device_list[chosen_idx])
                device_counters[chosen_idx] += 1
            # Assign default orientation
            default_orients = [self.device_rotations[dev][0] for dev in assigned_devices]
            self.df.loc[candidate_dots, 'device_type'] = assigned_devices
            self.df.loc[candidate_dots, 'rotation_deg'] = default_orients
            # update geometry columns for overlap checks
            self._update_df(rows = candidate_dots)

            # Run trimming            
            self.trim_incompatible_devices()
            self.trim_marker_overlaps()
            self.trim_device_overlaps(rule=self.assignment_spec.trim_rule)

            # Then, do an extra pass for any other rotations of that device
            for dev_name, _ in bin_devices:
                extra_orients = self.device_rotations[dev_name][1:]
                for theta in extra_orients:
                    self.logger.info(f"\n[{i+1}/{len(size_bins)}] Fallback assignment: '{dev_name}' rotated {theta} degrees")
                    mask = self.df['device_type'].isna()
                    unassigned = self.df.loc[mask].index
                    if len(unassigned) == 0:
                        self.logger.info("  - No unassigned emitters left for this footprint.")
                        break
                    compat_matrix = self.compatibility_df.loc[unassigned, device_list].to_numpy(dtype=bool)
                    candidate_mask = compat_matrix.any(axis=1)
                    candidate_dots = unassigned[candidate_mask]
                    compat_matrix = compat_matrix[candidate_mask, :]
                    num_candidates = len(candidate_dots)
                    if num_candidates == 0:
                        self.logger.info("  - No compatible emitters found for this footprint.")
                        continue
                    # Round-robin assignment for extra orientation
                    assigned_devices = []
                    device_counters = np.zeros(num_devices, dtype=int)
                    for i in range(num_candidates):
                        compatible_indices = np.flatnonzero(compat_matrix[i])
                        counts = device_counters[compatible_indices]
                        chosen_idx = compatible_indices[np.argmin(counts)]
                        assigned_devices.append(device_list[chosen_idx])
                        device_counters[chosen_idx] += 1
                    self.df.loc[candidate_dots, 'device_type'] = assigned_devices
                    self.df.loc[candidate_dots, 'rotation_deg'] = theta
                    self._update_df(rows = candidate_dots)
                    self._devices_dirty = True
                    self._graph_dirty = True
                    self._hierarchy_dirty = True
                    self.trim_incompatible_devices()
                    self.trim_marker_overlaps()
                    self.trim_device_overlaps(rule=self.assignment_spec.trim_rule)
        # some more logging output
        final_assigned = self.df['device_type'].notna().sum()
        yield_pct = (final_assigned / total_targets) * 100 if total_targets > 0 else 0
        self.logger.info(f"Assignment complete: {final_assigned}/{total_targets} devices successfully placed ({yield_pct:.1f}% yield).")


    def trim_incompatible_devices(self):
        """Removes assignments for devices that are spectrally incompatible with their targeted emitters.

        Cross-references the assigned `device_type` with the calculated `compatibility_df`. If invalid, 
        the device assignment is cleared from the dataframe.
        """
        active_before = self.df['device_type'].notna().sum()

        clear_cols = ['device_type', 'bbox', 'poly', 'undercut']
        device_col = self.df['device_type']
        row_idx = self.compatibility_df.index.get_indexer(device_col.index)
        col_idx = self.compatibility_df.columns.get_indexer(device_col.values)
        valid_mask = (row_idx >= 0) & (col_idx >= 0)
        compat_array = self.compatibility_df.to_numpy()
        is_compatible = np.zeros(len(device_col), dtype=bool)
        is_compatible[valid_mask] = compat_array[row_idx[valid_mask], col_idx[valid_mask]]
        self.df.loc[~is_compatible, clear_cols] = None
        self._snapshot_df('incompatible_trim')
        self._graph_dirty = True
        self._devices_dirty = True
        self._hierarchy_dirty = True

        # some more logging output
        active_after = self.df['device_type'].notna().sum()
        dropped = active_before - active_after
        if dropped > 0:
            self.logger.info(f"  - Dropped {dropped} devices: Spectrally incompatible.")

    def trim_marker_overlaps(self):
        """Trims assigned devices whose physical footprint intersects with fiducial markers.

        Queries the spatial STRtree of metallic marker bounding boxes against the core etch features 
        (Shapely polygons) of the assigned devices. If an intersection is detected, the device assignment is cleared.
        """
        if not self.marker_bboxes or len(self.marker_bboxes) == 0 or self.marker_tree is None:
            return
        active_before = self.df['device_type'].notna().sum()

        clear_cols = ["device_type", "bbox", "poly", "undercut"]
        active_mask = self.df['device_type'].notna().values
        active_idx = self.df.index[active_mask].values
        # --- Physical device core ONLY ---
        active_polys = self.df.loc[active_idx, 'poly'].to_numpy()
        if len(active_polys) == 0:
            return
        for idx, poly in zip(active_idx, active_polys):
            if poly is None:
                continue
            # Query spatial tree against metallic marker bounding boxes
            hits = self.marker_tree.query(poly)
            # Trim if physical core intersects any marker box
            if any(poly.intersects(self.marker_bboxes[m_idx]) for m_idx in hits):
                self.df.loc[idx, clear_cols] = None
        self._snapshot_df('marker_overlap_trim')
        self._devices_dirty = True
        self._hierarchy_dirty = True
        self._graph_dirty = True

        # some more logging output
        active_after = self.df['device_type'].notna().sum()
        dropped = active_before - active_after
        if dropped > 0:
            self.logger.info(f"  - Dropped {dropped} devices: Intersects fiducial markers.")

    def trim_device_overlaps(self, rule='mis'):
        """Resolves spatial conflicts between adjacent assigned devices using graph theory.

        Constructs an overlap graph where nodes are devices and edges are spatial overlaps.
        Uses independent set algorithms to determine which devices to keep to maximize yield.

        Args:
            rule (str, optional): Conflict resolution strategy. 
                'mis' uses Maximum Independent Set (unweighted, maximizes raw count).
                'mwis' uses Maximum Weight Independent Set (weighted by device priority). 
                Defaults to 'mis'.

        Raises:
            ValueError: If an invalid overlap trim rule is provided.
        """
        active_before = self.df['device_type'].notna().sum()
        # make sure priority is updated if using MWIS trimming
        if rule == 'mwis':
            self.compute_priority(
                size_tol = self.assignment_spec.size_thresh,
                balance_weight = self.assignment_spec.weight,
                priority_map = self.device_priority
            )
        clear_cols = ['device_type', 'bbox', 'poly', 'undercut']
        for comp in nx.connected_components(self.overlap_graph):
            subG = self.overlap_graph.subgraph(comp)
            if rule == 'mis':
                keep_nodes = set(self._solve_mis(subG))
            elif rule == 'mwis':
                keep_nodes = set(self._solve_mwis(subG))
            else:
                raise ValueError(f'Invalid overlap trim rule {rule}')
            remove_nodes = list(subG.nodes - keep_nodes)
            if remove_nodes:
                self.df.loc[remove_nodes, clear_cols] = None
        self._snapshot_df('device_overlap_trim')
        self._graph_dirty = True
        self._devices_dirty = True
        self._hierarchy_dirty = True

        # some more logging output
        active_after = self.df['device_type'].notna().sum()
        dropped = active_before - active_after
        if dropped > 0:
            self.logger.info(f"  - Dropped {dropped} devices: Device-to-device spatial conflict ({rule.upper()}).")
    

    def plot_assignment_hist(self, nbins=30, ax=None) -> tuple:
        """Plots a stacked histogram of assigned device wavelengths overlaid on the total available emitters.

        Args:
            nbins (int, optional): Number of histogram bins. Defaults to 30.
            ax (matplotlib.axes.Axes, optional): Pre-existing axes for the plot. If None, a new figure is created.

        Returns:
            tuple: (fig, ax) containing the matplotlib figure and axes.
        """
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        else:
            fig = ax.get_figure()
            
        assigned = self.df.dropna(subset=['device_type', 'x_wavl'])
        grouped = assigned.groupby('device_type')
        
        valid_wvls = self.df["x_wavl"].dropna().values
        if len(valid_wvls) == 0:
            print("No valid wavelengths found to plot.")
            return fig, ax
            
        bins = np.linspace(np.min(valid_wvls), np.max(valid_wvls), nbins+1)
        
        wvls = []
        labels = []
        for name, group in grouped:
            wvls.append(group['x_wavl'].values)
            labels.append(name)
            
        if wvls:
            ax.hist(wvls, bins=bins, alpha=1, label=labels, edgecolor='k', stacked=True)
            
        # Plot all available dots in the background
        ax.hist(valid_wvls, bins=bins, alpha=0.1, edgecolor='k', color='grey')
        ax.set_xlabel('QD Wavelength (nm)')
        ax.set_ylabel('Count')
        # Only draw legend if we actually have assigned devices
        if labels:
            ax.legend(loc='lower left', bbox_to_anchor=(0, 1))
        return fig, ax
    
    def plot_device_count(self, ax=None, color='b', alpha=1, label="") -> tuple:
        """Plots a bar chart detailing the total count of each successfully assigned device type.

        Args:
            ax (matplotlib.axes.Axes, optional): Pre-existing axes for the plot. If None, a new figure is created.
            color (str, optional): Face color for the bars. Defaults to 'b'.
            alpha (float, optional): Opacity for the bars. Defaults to 1.
            label (str, optional): Legend label. Defaults to "".

        Returns:
            tuple: (fig, ax) containing the matplotlib figure and axes.
        """
        import textwrap
        if ax is None:
            fig, ax = plt.subplots(1,1,figsize=(6,5))
        else:
            fig = ax.get_figure() 
        counts = self.df['device_type'].value_counts(dropna=True)
        labels_wrapped = [textwrap.fill(label, width=12) for label in counts.index]
        # counts.plot(kind='bar', figsize=(6,5), ax=ax)
        ax.bar(labels_wrapped, counts.values, facecolor=color, alpha=alpha, edgecolor='k', label=label)
        ax.set_ylabel('Count')
        ax.set_xlabel('Device type')
        plt.xticks(rotation=22.5, ha='center')
        # ax.set_xticks(ticks=self.df.device_type.values,rotation=45, ha='right')
        return fig, ax
        
    def plot_overlap_graph(
        self,
        ax = None,
        field = None,
        grid = None,
        quadrant = None,
    ) -> tuple:
        """Visualizes the spatial overlap graph of devices and fiducial markers.

        Draws device polygons and bounding boxes. Highlights conflicting devices (red) vs independent 
        devices (green). Connects overlapping devices with lines representing the graph edges.

        Args:
            ax (matplotlib.axes.Axes, optional): Pre-existing axes. If None, a new figure is created.
            field (str, optional): Filter rendering to a specific field ID (e.g., 'A0'). Defaults to None.
            grid (str, optional): Filter rendering to a specific grid ID. Defaults to None.
            quadrant (str, optional): Filter rendering to a specific quadrant ID. Defaults to None.

        Returns:
            tuple: (fig, ax) containing the matplotlib figure and axes.
        """
        if self.overlap_graph is None or self._graph_dirty:
            self._build_overlap_graph(mode=self.assignment_spec.overlap_mode, thresh=self.assignment_spec.overlap_thresh)
            
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(6,6))
        else:
            fig = ax.get_figure()
            
        df_subset = self.df.copy()
        if quadrant is not None:
            df_subset = df_subset[df_subset.quadrant == quadrant]
        if grid is not None:
            df_subset = df_subset[df_subset.grid == grid]
        if field is not None:
            df_subset = df_subset[df_subset.field == field]
            
        df_subset = df_subset.dropna(subset=['device_type'])
        subset_nodes = [i for i in self.overlap_graph.nodes if i in df_subset.index]
        
        if not subset_nodes:
            print("No devices match the filter criteria.")
            return fig, ax
            
        H = self.overlap_graph.subgraph(subset_nodes).copy()
        pos = {}
        node_colors = []
        dev_polys = []
        xmin = ymin = float(np.inf)
        xmax = ymax = float(-np.inf)
        
        for n in subset_nodes:
            (x0, y0), (x1, y1) = df_subset.at[n, "bbox"]
            x, y = df_subset.at[n, 'undercut'].simplify(0.5).exterior.xy
            coords = list(zip(x, y))
            poly = patches.Polygon(coords, closed=True)
            dev_polys.append(poly)
            
            xmin, xmax = min(xmin, x0), max(xmax, x1)
            ymin, ymax = min(ymin, y0), max(ymax, y1)
            
            node_colors.append("red" if H.degree[n] else "green")
            pos[n] = self.df.at[n, 'global_origin']
            
        dev_pc = PatchCollection(dev_polys, facecolor=node_colors, edgecolor='black', alpha=0.5)
        ax.add_collection(dev_pc)
        
        if self.marker_bboxes:
            fid_rects = []
            for bb in self.marker_bboxes:
                x0, y0, x1, y1 = bb.bounds
                rect = patches.Rectangle((x0, y0), np.abs(x1-x0), np.abs(y1-y0))
                fid_rects.append(rect)
            fid_pc = PatchCollection(fid_rects, facecolor='grey', edgecolor='black', alpha=1)
            ax.add_collection(fid_pc)
            
        lines = [((pos[u][0], pos[u][1]), (pos[v][0], pos[v][1])) for u, v in H.edges]
        lc = LineCollection(lines, colors='black', linewidth=1.5, zorder=-1)
        ax.add_collection(lc)
        
        badge_style = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.85)

        for q in df_subset.quadrant.unique():
            qpos = self.hierarchy_coords.get('quadrant', {}).get(q, (0.0, 0.0))
            if str(q).strip() != "":
                # 2. Add the bbox and zorder=10 to force it to the front
                ax.text(x=qpos[0], y=qpos[1], s=f'Quadrant {q}', ha='center', 
                        bbox=badge_style, zorder=10, clip_on=True)
                
            for g in df_subset.grid.unique():
                gpos_local = self.hierarchy_coords.get('grid', {}).get(g, (0.0, 0.0))
                gpos = np.sum([gpos_local, qpos], axis=0)
                
                dy = -300 if "1" in str(g) or "2" in str(g) else 300
                ax.text(x=gpos[0], y=gpos[1]+dy, s=f'Grid {g}', ha='center', 
                        bbox=badge_style, zorder=10, clip_on=True)

        pad = 50
        ax.set_xlim(xmin-pad, xmax+pad)
        ax.set_ylim(ymin-pad, ymax+pad)
        ax.set_aspect('equal')
        return fig, ax

    @timeit
    def write_gds(self, out_path: Union[str, Path]):
        """Builds the final hierarchical GDS library and writes it to disk.

        Forces a build of the assembly hierarchy, referencing the base layout, generating custom labels, 
        and placing the assigned footprints, before saving the compiled binary.

        Args:
            out_path (Union[str, Path]): Destination file path (e.g., 'output_mask.gds').
        """
        self.output_library.write_gds(str(out_path))

    ###############################################################
    ###################### PROPERTY BUILDERS ######################
    ###############################################################
    """ These builder are designed to exclusively mutate private attrs rather than return them """
    def _build_all_label_cells(self, layer, font, anchor):
        """
        Creates cells for each unique label in the dataframe.
        For now, only "D123" pattern text to conserve space
        """
        # should we have a default labeler to fallback to if there is no label text/cells?
        self._label_cells = {}
        # for label in self.df.label_text.unique():
        for _, row in self.df[['label_cell', 'label_text']].drop_duplicates().iterrows():
            cell = self._text_to_cell(
                cell_name = row['label_cell'],
                text = row['label_text'],
                font = font,#self.label_spec.font,
                alignment = anchor,#self.label_spec.anchor,
                layer = layer#self.label_spec.layer
            )
            # then, assign each row the corresponding cell to be referenced later
            self._label_cells[row['label_cell']] = cell
        self._labels_dirty = False


    def _build_global_origins(self):
        """ Vectorizes global coordinate calculation dynamically based on LayoutSpec. """
        d_coords = self.df[['x_um', 'y_um']].to_numpy()
        global_origins = d_coords.copy() 
        
        # sum up all hierarchical levels
        for level in self.layout_spec.levels:
            lvl_name = level.child.lower()  
            if lvl_name in self.df.columns and lvl_name in self.hierarchy_coords:
                lvl_map = self.hierarchy_coords[lvl_name]
                vecs = np.stack(self.df[lvl_name].map(lvl_map).to_numpy())
                global_origins += vecs
                
        # add the global offset defined in LayoutSpec
        if self.layout_spec.global_offset:
            global_origins += np.array(self.layout_spec.global_offset)
            
        self.df['global_origin'] = list(global_origins)

    def _build_single_assembled_device_cell(self, row) -> gdstk.Cell:
        """
        Helper to construct a single assembled cell that contains a
        footprint reference, label reference, and bounding-/write-field box
        """
        foot_cell = self.footprint_cells[row["device_type"]]
        cell_name = row['cell_name']
        wrapped_cell = gdstk.Cell(cell_name)
        # access self.attr to get updated values
        lab_cell = self.label_cells[row['label_cell']]
        foot_ref = gdstk.Reference(foot_cell, origin=(0,0), rotation=np.deg2rad(row['rotation_deg']))
        undercut_poly = self.undercut_polys[row['device_type']]#.buffer(2.0)
        undercut_poly = rotate(undercut_poly, np.deg2rad(row['rotation_deg']), origin=(0,0), use_radians=True)
        undercut_poly = translate(undercut_poly, xoff=foot_ref.origin[0], yoff=foot_ref.origin[1])
        undercut_ref = gdstk.Polygon(
            undercut_poly.exterior.coords,
            layer=self.footprint_spec.output_layers['undercut'][0],
            datatype=self.footprint_spec.output_layers['undercut'][1],
        )
        wrapped_cell.add(undercut_ref)
        wrapped_cell.add(foot_ref)
        
        # get default offset and update in the case of device rotation
        label_offset = self.device_specs[row['device_type']].label_offset
        theta = row['rotation_deg']
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
        label_offset = R @ np.array(label_offset)# + np.array(label_offset)
        wrapped_cell.add(gdstk.Reference(lab_cell, origin=label_offset))
        return wrapped_cell

    
    def _update_df(self, rows=None):
        if rows is None:
            rows = self.df.index[self.df["device_type"].notna()]
        
        for idx in rows:
            row = self.df.loc[idx]
            origin = row.global_origin
            
            if pd.isna(origin).any():
                self.df.at[idx, 'device_type'] = None
                continue
            
            theta = np.deg2rad(row['rotation_deg'])
            foot_poly = self.footprint_polys[row['device_type']]
            undercut_poly = self.undercut_polys[row['device_type']]
            
            if theta != 0:
                rot_poly = rotate(foot_poly, theta, origin=(0,0), use_radians=True)
                rot_undercut = rotate(undercut_poly, theta, origin=(0,0), use_radians=True)
            else:
                rot_poly = foot_poly
                rot_undercut = undercut_poly
                
            abs_poly = translate(rot_poly, xoff=origin[0], yoff=origin[1])
            abs_undercut = translate(rot_undercut, xoff=origin[0], yoff=origin[1])

            if self.assignment_spec.overlap_mode=='coarse':
                abs_bb = (abs_poly.bounds[0:2], abs_poly.bounds[2:])
            elif self.assignment_spec.overlap_mode=='fine':
                abs_bb = (abs_undercut.bounds[0:2], abs_undercut.bounds[2:])
                
            self.df.at[idx, 'bbox'] = abs_bb
            self.df.at[idx, 'poly'] = abs_poly
            self.df.at[idx, 'undercut'] = abs_undercut
            
        self._snapshot_df('assignment')
        
    def _build_all_assembled_device_cells(self):
        """
        Constructs all unique footprint+label cells for assigned devices.
        Stores them in self.assembled_cells keyed by row['cell_label'] 
        """
        if 'bbox' not in self.df.columns:
            self.df['bbox'] = None
        if 'poly' not in self.df.columns:
            self.df['poly'] = None

        self._assembled_cells = {}
        for i, row in self.df.iterrows():
            cell_name = row['cell_name']
            
            if pd.isna(row.get('device_type')):
                continue
            
            if row['cell_name'] in self._assembled_cells:
                continue
            cell = self._build_single_assembled_device_cell(row)
            self._assembled_cells[cell_name] = cell
        self._devices_dirty = False

    def _build_device_hierarchy(self):
        """ Dynamically builds the hierarchy strictly Top-Down (Grid -> Field -> Device). """
        self._hierarchy_dirty = False        
        hierarchy = {
            'root': gdstk.Cell("ASSIGNED_DEVICES"),
            'cells': {}
        }
        root = hierarchy['root']
        global_offset = self.layout_spec.global_offset or (0.0, 0.0)

        level_names = [lvl.child.lower() for lvl in reversed(self.layout_spec.levels)]

        def build_level(df_subset, level_idx, parent_cell, parent_prefix):
            if level_idx >= len(level_names):
                for _, row in df_subset.iterrows():
                    if pd.notna(row.get('device_type')):
                        dev_inst = self.assembled_cells[row['cell_name']]
                        origin = (row['x_um'], row['y_um'])
                        parent_cell.add(gdstk.Reference(dev_inst, origin=origin))
                return

            current_level = level_names[level_idx]
            
            # Gracefully skip if this hierarchy level is entirely missing
            if current_level not in df_subset.columns or df_subset[current_level].isna().all():
                build_level(df_subset, level_idx + 1, parent_cell, parent_prefix)
                return
                
            for level_val, group in df_subset.groupby(current_level, dropna=False):
                if pd.isna(level_val):
                    build_level(group, level_idx + 1, parent_cell, parent_prefix)
                    continue

                # Create a clean prefix for unique GDS cell naming (e.g., "grid 1" -> "grid 1_A0")
                current_prefix = f"{parent_prefix}_{level_val}" if parent_prefix else str(level_val)
                cell_name = f"{current_prefix}_DEVICES"
                
                # Safely create or fetch the cell to avoid GDS duplication issues
                if cell_name not in hierarchy['cells']:
                    level_cell = gdstk.Cell(cell_name)
                    hierarchy['cells'][cell_name] = level_cell
                else:
                    level_cell = hierarchy['cells'][cell_name]
                
                # Recurse downward into the next tier
                build_level(group, level_idx + 1, level_cell, current_prefix)
                
                # Fetch local origin for this specific container
                origin = self.hierarchy_coords.get(current_level, {}).get(level_val, (0.0, 0.0))
                
                # Apply the global layout shift ONLY at the absolute top-most level
                if level_idx == 0:
                    origin = (origin[0] + global_offset[0], origin[1] + global_offset[1])
                    
                parent_cell.add(gdstk.Reference(level_cell, origin=origin))

        # Kick off the recursion from the root with an empty prefix
        build_level(self.df, 0, root, "")
        self._hierarchy_cells = hierarchy


    def _extract_footprint_polygons(self, layer=0, datatype=0):
        """
        Extracts polygons necessary for exact overlap checks.
        Uses apply_repetitions and include_paths to guarantee complex paths are flattened.
        """
        poly_dict = {}
        for name, cell in self.footprint_cells.items():
            # gdstk automatically flattens paths and references into primitive polygons
            all_polys = cell.get_polygons(apply_repetitions=True, include_paths=True)
            
            # Filter down to the core etch layer
            target_polys = [p for p in all_polys if p.layer == layer and p.datatype == datatype]
            
            if target_polys:
                shapely_polys = [Polygon(p.points) for p in target_polys]
                poly = unary_union(shapely_polys) 
            else:
                poly = Polygon()
                
            pad = self.device_specs[name].buffer
            if pad != 0.0 and not poly.is_empty:
                poly = poly.buffer(pad)
                
            poly_dict[name] = poly
        return poly_dict


    @timeit
    def _build_output_library(self):
        """
        Construct the output libary using the current assignment info in self.df
        """
        _ = self.label_cells
        _ = self.assembled_cells
        _ = self.hierarchy_cells
        _ = self.overlap_graph

        # collect the "active" df with assigned devices
        active_df = self.df[self.df.device_type.notna()]
        lib = gdstk.Library()
        top_cell = gdstk.Cell("TOP")
        top_cell.add(gdstk.Reference(self.hierarchy_cells['root'], origin=(0,0)))

        # collect only the used footprint and label cells
        used_footprints = active_df["device_type"].unique()
        used_labels = active_df['label_cell'].unique()
        used_instances = active_df['cell_name'].unique()
        for foot in used_footprints:
            lib.add(self.footprint_cells[foot])
        for lab in used_labels:
            lib.add(self.label_cells[lab])
        for inst in used_instances:
            lib.add(self.assembled_cells[inst])
        # lib.add(self.hierarchy_cells['root'])
        # lib.add(*self.hierarchy_cells['quadrants'].values())
        # lib.add(*self.hierarchy_cells['grids'].values())
        # lib.add(*self.hierarchy_cells['fields'].values())
        # NEW DYNAMIC WAY:
        lib.add(self.hierarchy_cells['root'])
        if 'cells' in self.hierarchy_cells:
            lib.add(*self.hierarchy_cells['cells'].values())

        # add the reference patterns if present
        if getattr(self, "reference_cells"):
            lib.add(*self.reference_cells.values())
            top_cell.add(gdstk.Reference(self.reference_cells['TOP_REF']))
        lib.add(top_cell)
        layer_maps = []
        for spec in [self.footprint_spec, self.reference_spec]:
            layers = {spec.input_layers[key]: spec.output_layers[key] for key in spec.input_layers.keys()
                          if key in spec.output_layers.keys()}
            layer_maps.append(layers)
        layer_map = layer_maps[0]|layer_maps[1]
        lib.remap(layer_map)
        self._output_library = lib

    def _build_overlap_graph(self, mode='coarse', thresh=0.0):
        """
        Constructs a networkx overlap graph using bounding boxes of devices.
        Optimized to chunk processing by quadrant and grid to avoid O(N^2) global checks.
        """
        G = nx.Graph()
        valid_df = self.df.dropna(subset=['device_type', 'bbox'])
        G.add_nodes_from(valid_df.index)

        # CHUNK THE CHECKS: Only compare devices within the same quadrant & grid
        # for (q, g), group in valid_df.groupby(['quadrant', 'grid']):
        for (q, g), group in valid_df.groupby(['quadrant', 'grid'], dropna=False):
            indices = group.index.to_numpy()
            if len(indices) < 2:
                continue

            bboxes_list = []
            for idx in indices:
                row = group.loc[idx]
                device_buffer = self.device_specs[row['device_type']].buffer
                xmin, ymin = row["bbox"][0]
                xmax, ymax = row["bbox"][1]
                if device_buffer != 0.0:
                    xmin -= device_buffer
                    ymin -= device_buffer
                    xmax += device_buffer
                    ymax += device_buffer
                bboxes_list.append([xmin, ymin, xmax, ymax])

            bboxes = np.array(bboxes_list)
            x_min = bboxes[:, 0][:, None]
            y_min = bboxes[:, 1][:, None]
            x_max = bboxes[:, 2][:, None]
            y_max = bboxes[:, 3][:, None]

            N = len(bboxes)
            for i in range(N):
                if i + 1 >= N:
                    continue
                    
                overlap_mask = (x_min[i] < x_max[i+1:].flatten()) & (x_max[i] > x_min[i+1:].flatten()) & \
                               (y_min[i] < y_max[i+1:].flatten()) & (y_max[i] > y_min[i+1:].flatten())
                overlap_j = np.where(overlap_mask)[0] + (i + 1)

                idx_i = indices[i]
                poly_i = self.df.loc[idx_i, 'poly']
                undercut_i = self.df.loc[idx_i, 'undercut']
                
                for j in overlap_j:
                    idx_j = indices[j]
                    if mode == 'coarse':
                        G.add_edge(idx_i, idx_j)
                        continue
                    elif mode == 'fine':
                        poly_j = self.df.loc[idx_j, 'poly']
                        undercut_j = self.df.loc[idx_j, 'undercut']
                        
                        if poly_i.intersects(poly_j):
                            G.add_edge(idx_i, idx_j)
                            continue
                            
                        overlap = undercut_i.intersection(undercut_j)
                        if overlap:
                            if thresh == 0:
                                G.add_edge(idx_i, idx_j)
                                continue
                            min_area = np.min([undercut_i.area, undercut_j.area])
                            if (overlap.area / min_area) > thresh:
                                G.add_edge(idx_i, idx_j)

        self._overlap_graph = G
        self._graph_dirty = False
    ###############################################################
    ####################### PRIVATE METHODS #######################
    ###############################################################

    def _snapshot_df(self, label):
        i = 0
        key = f"{label}_{i}"
        # auto index depending on iteration of duplicate trims
        while key in self.history:
            i+=1
            key = f"{label}_{i}"
        self.history[key] = self.df.copy()

    def _bin_devices_by_size(self, tol=0.1):
        areas = {name: cell_area(cell) for name,cell in self.footprint_cells.items()}
        devices_sorted = sorted(areas.items(), key=lambda x: x[1], reverse=True)
        bins = []
        current = [devices_sorted[0]]
        for name, area in devices_sorted[1:]:
            ref_area = current[0][1]
            if abs(area-ref_area)/ref_area <= tol:
                current.append((name, area))
            else:
                bins.append(current)
                current = [(name, area)]
        bins.append(current)
        return bins

    def _extract_footprint_polygons(self, layer=0, datatype=0):
        """
        Helper for one-time extraction of polygons necessary for exact overlap checks.
        Uses get_polygons() to guarantee paths and references are fully flattened.
        """
        poly_dict = {}
        for name, cell in self.footprint_cells.items():
            # gdstk automatically flattens paths and references into polygons
            all_polys = cell.get_polygons(apply_repetitions=True, include_paths=True)
            
            # Filter manually to the core etch layer
            target_polys = [p for p in all_polys if p.layer == layer and p.datatype == datatype]
            
            if target_polys:
                shapely_polys = [Polygon(p.points) for p in target_polys]
                poly = unary_union(shapely_polys) 
            else:
                poly = Polygon()
                
            pad = self.device_specs[name].buffer
            if pad != 0.0 and not poly.is_empty:
                poly = poly.buffer(pad)
                
            poly_dict[name] = poly
        return poly_dict
    def _extract_footprint_bboxes(self, pad=0.0):
        bbox_dict = {}
        for name, cell in self.footprint_cells.items():
            bb = cell.bounding_box()
            bbox_dict[name] = bb
        return bbox_dict
    
    def _solve_mis(self, G):
        """ solves unweighted MIS """
        if len(G.nodes)>15:
            # approximate MIS for "large" clusters
            return nx.algorithms.approximation.maximum_independent_set(G)
        else:
            # otherwise brute-force true MIS
            return self._extract_true_mis(G)
        
    def _extract_true_mis(self, G):
        """ helper to get true max independent set for small graphs """
        nodes = sorted(list(G.nodes))
        best_set = []
        # try all subsets
        for r in range(len(nodes)+1):
            for subset in itertools.combinations(nodes,r):
                if all(not G.has_edge(u,v) for u,v in itertools.combinations(subset,2)):
                    if len(subset)>len(best_set):
                        best_set = subset
        return sorted(set(best_set))

    def _solve_mwis(self, G):
        """ solves weighted MIS """
        nodes = sorted(list(G.nodes))
        for idx in nodes:
            G.nodes[idx]['weight'] = self.df.loc[idx, 'priority']
        if len(G.nodes) > 15:
            return self._approx_mwis(G)
        else:
            return self._extract_true_mwis(G)
        
    def _approx_mwis(self, G):
        """ approximate max-weight independent set by sorting weighted nodes for large graphs """
        nodes_sorted = sorted(G.nodes, key=lambda n: G.nodes[n]['weight'], reverse=True)
        keep_nodes = set()
        removed = set()
        for n in nodes_sorted:
            if n not in removed:
                keep_nodes.add(n)
                removed.update(G.neighbors(n))
                removed.add(n)
        return keep_nodes
    
    def _extract_true_mwis(self, G):
        """
        Exact max-weight independent set by brute force on small graphs.
        """
        nodes = sorted(list(G.nodes))
        best_set = set()
        best_weight = -np.inf
        # Brute for all possible subsets of nodes
        for r in range(len(nodes)+1):
            for subset in itertools.combinations(nodes, r):
                # check independence
                if all(not G.has_edge(u,v) for u,v in itertools.combinations(subset,2)):
                    total_weight = sum(G.nodes[n]['weight'] for n in subset)
                    if total_weight > best_weight:
                        best_weight = total_weight
                        best_set = set(subset)
        return best_set

    def _build_compatibility_df(self):
        compatibility = pd.DataFrame(False, index=self.df.index, columns=self.footprint_cells.keys())
        for device_type in self.footprint_cells:
            # spec = self.device_specs.get(device_type, None)
            spec = self.device_specs[device_type]
            if spec is None or spec.center is None or spec.fwhm is None:
                compatibility[device_type] = True
            else:
                compatibility[device_type] = (np.abs(self.df['x_wavl']-spec.center)<spec.fwhm/2)
        return compatibility

    def _initialize_df(self, df):
        """ 
        A helper to wrap all df setup into single function. This will initialize
        all important columns for labels, cellnames, device_type, score, ...
        """
        df = df.copy()
        # can we wrap all of this into an "initialize_df" function for tidyness
        df[['quadrant', 'grid', 'field', 'dot_id']] = df.apply(self._normalize_hierarchy, axis=1)
        # for easy reference, include strings for label text and cell names
        if 'label_text' not in df.columns:
            df['label_text'] = df.apply(self._get_label_text, axis=1)
            df['label_cell'] = df['label_text']+"_label"
        if 'cell_name' not in df.columns:
            df['cell_name'] = df.apply(self._get_unique_cell_id, axis=1)
        if 'device_type' not in df.columns:
            df['device_type'] = None
        if 'rotation_deg' not in df.columns:
            df['rotation_deg'] = 0.0
        if 'bbox' not in df.columns:
            df['bbox'] = None
        if 'poly' not in df.columns:
            df['poly'] = None
        if 'undercut' not in df.columns:
            df['undercut'] = None
        if 'priority' not in df.columns:
            df['priority'] = 1.0
        return df

    def _extract_cell_bboxes(self, target_cells):
        """
        Extracts absolute Shapely box geometries for all instances of cell names in target_cells,
        properly accounting for parent cell reference translations/rotations.
        """
        if target_cells is None or len(target_cells) == 0 or not getattr(self, "reference_library", None):
            return []
            
        top_cell = self.reference_library.top_level()[0]
        bboxes = []

        def traverse(cell, current_origin=(0.0, 0.0)):
            for r in cell.references:
                # Accumulate absolute origin
                abs_origin = (current_origin[0] + r.origin[0], current_origin[1] + r.origin[1])
                
                if r.cell.name in target_cells:
                    (xmin, ymin), (xmax, ymax) = r.bounding_box()
                    # Apply absolute shift
                    abs_bb = box(
                        xmin + current_origin[0], 
                        ymin + current_origin[1], 
                        xmax + current_origin[0], 
                        ymax + current_origin[1]
                    )
                    bboxes.append(abs_bb)
                
                # Recurse down sub-references
                if r.cell.references:
                    traverse(r.cell, abs_origin)

        traverse(top_cell)
        return bboxes

    @staticmethod
    def _load_library(src, unit, filter):
        """ Helper to load by path/str or use an existing gdstk.Library """
        if isinstance(src, (str, Path)):
            lib = gdstk.read_gds(str(src), unit=unit, filter=filter)
            return lib#{c.name: c for c in lib.cells}
        elif isinstance(src, gdstk.Library):
            return src#{c.name: c for c in src.cells}
        else:
            raise TypeError("Expected path or gdstk.Library")

    # should we have a more flexible version that parses better?
    def _normalize_hierarchy(self, row):
        """ Helper to clean basic IDs without forcing empty strings for missing data """
        def parse_id(val):
            m = re.search(r'\d+', str(val))
            return int(m.group()) if m else 0
            
        return pd.Series({
            # Use None instead of "" so pd.isna() can catch it later
            "quadrant": str(row["quadrant"]).strip() if pd.notna(row.get("quadrant")) else None,
            "grid": str(row["grid"]).strip() if pd.notna(row.get("grid")) else None,
            "field": str(row["field"]).strip().upper() if pd.notna(row.get("field")) else None,
            "dot_id": parse_id(row.get("dot_id", 0))
        })
    
    def _get_label_text(self, row):
        s = f"D{row['dot_id']}"
        s = s.lower().strip('dot')
        return s

    def _get_unique_cell_id(self, row):
        parts = []
        # Only append the hierarchy parts if they actually exist
        if pd.notna(row.get('quadrant')):
            parts.append(str(row['quadrant']))
        if pd.notna(row.get('grid')):
            parts.append(str(row['grid']))
        if pd.notna(row.get('field')):
            parts.append(str(row['field']))
            
        parts.append(f"D{row.get('dot_id', 0)}")
        
        return "_".join(parts)

    def _text_to_cell(
        self,
        cell_name,
        text,
        font = 'Aerorelix Stencil',
        layer = (0,0),
        alignment = 'center',
    ):
        cell = gdstk.Cell(cell_name)
        polys = text_to_polygons(
            text = text,
            font = font,
            position = (0,0),
            scale = self.font_scale,
            layer = layer[0],
            datatype = layer[1],
            alignment = alignment
        )
        shapely_undercut = MultiPolygon([Polygon(poly.points) for poly in polys]).buffer(2.0)
        undercuts = []
        
        if isinstance(shapely_undercut, Polygon):
            x,y = shapely_undercut.exterior.xy
            coords = list(zip(x,y))
            undercuts.append(gdstk.Polygon(
                coords, 
                layer=self.footprint_spec.output_layers['undercut'][0],
                datatype=self.footprint_spec.output_layers['undercut'][1])
            )
        else:
            for p in shapely_undercut.geoms:
                x,y = p.exterior.coords
                coords = list(zip(x,y))
                undercuts.append(gdstk.Polygon(
                    coords,
                    layer=self.footprint_spec.output_layers['undercut'][0],
                    datatype=self.footprint_spec.output_layers['undercut'][1]))
        # undercut = Polygon(polys.points).buffer(2.0)
        cell = gdstk.Cell(cell_name)
        cell.add(*polys)
        cell.add(*undercuts)
        return cell