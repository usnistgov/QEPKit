# analysis/gds_utils/assembler.py
import gdstk
import pandas as pd
import numpy as np
import string
import re
import time
import copy
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import patches
from matplotlib.collections import PatchCollection, LineCollection
import itertools
import networkx as nx

from shapely.prepared import prep
from shapely.strtree import STRtree
from shapely.affinity import translate, rotate
from shapely.geometry import box, Polygon, MultiPolygon
from shapely.ops import unary_union


from QEPKit.gds_utils.text import (
    text_to_polygons,
    load_fonts,
    get_font_scale,
)
from QEPKit.gds_utils.utils import cell_area
from QEPKit.gds_utils.configs import DeviceSpec, LibrarySpec, LabelSpec, AssignmentSpec
from pathlib import Path
from typing import Union, Dict, Optional, Callable, Tuple, List



def timeit(func):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        t1 = time.time()
        print(f"[TIMER] {func.__name__}: {t1-t0:.3f}s")
        return result
    return wrapper

# my v2
class TargetedLayout:
    @timeit
    def __init__(
        self,
        df: pd.DataFrame,
        footprint_library_spec: LibrarySpec,#Union[str, Path, gdstk.Library],
        reference_library_spec: LibrarySpec,#Optional[Union[str, Path, gdstk.Library]],
        label_spec: LabelSpec,
        device_specs: dict,
        assignment_spec = AssignmentSpec,
    ):
        self.history = {}   # record of dataframe states

        # cleans df and prepares necessary rows
        self.df = self._initialize_df(df=df) 
        self.assignment_spec = assignment_spec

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

        # nominal hierarchy coordinates
        self.field_coords = self.get_field_coords()
        self.grid_coords = self.get_grid_coords()
        self.quadrant_coords = self.get_quadrant_coords()
        self._build_global_origins()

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
    def from_snapshot(cls, snapshot_df: pd.DataFrame, base_layout: "TargetedLayout"):
        return cls(
            df = snapshot_df.copy(),
            device_specs = base_layout.device_specs,
            assignment_spec = base_layout.assignment_spec,
            label_spec = base_layout.label_spec,
            reference_library_spec = base_layout.reference_spec,
            footprint_library_spec = base_layout.footprint_spec
        )

    @classmethod
    def get_field_coords(self):
        """
        Returns dictionary of field labels and their coordinates relative to grid center
        """
        field_dict = dict()
        letters = list(string.ascii_uppercase[:9])
        field_origins = np.ndarray((9,9), dtype=tuple)
        for row in range(len(field_origins[0])):
            for col in range(len(field_origins[1])):
                origin = (-200+50*col, 200-50*row)        # determined from GDS array layout
                field_id = letters[col]+str(row+1)
                field_dict[field_id] = origin
        return field_dict

    def get_grid_coords(self):
        return {
            0: (0, 0),      # here if reference pattern is just single grid
            1: (-500, 500),
            2: (500, 500),
            3: (500, -500),
            4: (-500, -500)
        }
    
    def get_quadrant_coords(self):
        return {
            0: (0, 0),      # here if reference pattern is just single quadrant
            1: (-2500, 2500),
            2: (2500, 2500),
            3: (2500, -2500),
            4: (-2500, -2500)
        }

    def compute_priority(
        self,
        priority_map=None,
        size_tol=0.1,
        balance_weight=0.0,
    ):
        """
        populates self.df['priority'] with values for MWIS trimming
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
        """
        Assign devices to emitters using a compatibility-aware, round-robin scheme
        within size bins. Aims for a fair distribution of devices in the same bin.
        Returns a list of TargetedLayouts to inspect assignment history
        """
        history = []
        # trim_options = trim_options or {'size_tol': 0.1, 'balance_weight': 0.5}
        size_bins = self._bin_devices_by_size(tol=self.assignment_spec.size_thresh)
        for i, bin_devices in enumerate(size_bins):
            if not bin_devices:
                continue
            device_list = [name for name, _ in bin_devices]
            num_devices = len(device_list)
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
                    mask = self.df['device_type'].isna()
                    unassigned = self.df.loc[mask].index
                    if len(unassigned) == 0:
                        break
                    compat_matrix = self.compatibility_df.loc[unassigned, device_list].to_numpy(dtype=bool)
                    candidate_mask = compat_matrix.any(axis=1)
                    candidate_dots = unassigned[candidate_mask]
                    compat_matrix = compat_matrix[candidate_mask, :]
                    num_candidates = len(candidate_dots)
                    if num_candidates == 0:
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
            


    # @timeit
    def trim_incompatible_devices(self):
        """ Removes spectrally incompatible devices """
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


    # @timeit
    def trim_marker_overlaps(self):
        """
        Trims devices from self.df that have bbox overlaps with the given marker
        cell names (e.g., 'corner_dots' or 'A1,A2,A3,A4...' field labels)
        """
        clear_cols = ["device_type", "bbox", "poly", "undercut"]
        active_mask = self.df['device_type'].notna().values
        active_idx = self.df.index[active_mask].values
        active_polys = self.df.loc[active_idx, 'poly'].to_numpy()
        if len(active_polys)==0:
            return
        for idx, poly in zip(self.df.index[active_idx], active_polys):
            hits = self.marker_tree.query(poly)
            if any(poly.intersects(self.marker_bboxes[m]) for m in hits):
                self.df.loc[idx, clear_cols] = None
        self._snapshot_df('marker_overlap_trim')
            
        # we've mutated self.df, so flag for updates
        self._devices_dirty = True
        self._hierarchy_dirty = True
        self._graph_dirty = True

    # @timeit
    def trim_device_overlaps(self, rule='mis'):
        """
        Trims devices from self.df following the specified rule
        """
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

    def plot_assignment_hist(self, nbins=30, ax=None):
        if ax is None:
            fig, ax = plt.subplots(1,1,figsize=(8,5))
        else:
            fig = ax.get_figure()
        assigned = self.df.dropna(subset=['device_type', 'x_wavl'])
        grouped = assigned.groupby('device_type')
        all_wvls = self.df["x_wavl"].values
        bins = np.linspace(np.min(all_wvls), np.max(all_wvls), nbins+1)
        wvls = []
        labels = []
        for name, group in grouped:
            wvls.append(group['x_wavl'])
            labels.append(name)
            # ax.hist(group['x_wavl'], bins=bins, alpha=0.5, label=name, edgecolor='k', stacked=False)
        ax.hist(wvls, bins=bins, alpha=1, label=labels, edgecolor='k', stacked=True)
        ax.hist(self.df.x_wavl.values, bins=bins, alpha=0.1, edgecolor='k', color='grey')
        ax.set_xlabel('QD Wavelength (nm)')
        ax.set_ylabel('Count')
        ax.legend(loc='lower left', bbox_to_anchor=(0,1))
        return fig,ax
    
    def plot_device_count(self, ax=None, color='b', alpha=1, label=""):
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
    ):
        """
        Plotter to visualize the overlap graph
        """
        if self.overlap_graph is None or self._graph_dirty:
            self.build_overlap_graph(device_buffer=self.device_buffer)
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(6,6))
        else:
            fig = ax.get_figure()
        df_subset = self.df.copy()
        if quadrant is not None:
            df_subset = df_subset[df_subset.quadrant==quadrant]
        if grid is not None:
            df_subset = df_subset[df_subset.grid==grid]
        if field is not None:
            df_subset = df_subset[df_subset.field==field]
        df_subset = df_subset.dropna(subset=['device_type'])
        subset_nodes = [i for i in self.overlap_graph.nodes if i in df_subset.index]
        self.tmp_nodes = subset_nodes
        self.tmp_df = df_subset
        if not subset_nodes:
            print("No devices match the filter criteria.")
            return
        # Build subgraph
        H = self.overlap_graph.subgraph(subset_nodes).copy()
        pos = {}
        node_colors = []
        # rects for device boxes
        dev_rects = []
        dev_polys = []
        xmin = ymin = float(np.inf)
        xmax = ymax = float(-np.inf)
        for n in subset_nodes:
            (x0, y0), (x1, y1) = df_subset.at[n, "bbox"]
            x,y = df_subset.at[n, 'undercut'].simplify(0.5).exterior.xy
            coords = list(zip(x,y))
            poly = patches.Polygon(coords, closed=True)
            dev_polys.append(poly)
            # update bounds
            xmin = min(xmin, x0)
            xmax = max(xmax, x1)
            ymin = min(ymin, y0)
            ymax = max(ymax, y1)
            # rect = patches.Rectangle((x0,y0), np.abs(x1-x0), np.abs(y1-y0))
            # dev_rects.append(rect)
            node_colors.append("red" if H.degree[n] else "green")
            # pos[n] = ((x0 + x1) / 2, (y0 + y1) / 2)
            pos[n] = self.df.at[n, 'global_origin']
        # dev_pc = PatchCollection(dev_rects, facecolor=node_colors, edgecolor='black', alpha=0.5)
        dev_pc = PatchCollection(dev_polys, facecolor=node_colors, edgecolor='black', alpha=0.5)
        ax.add_collection(dev_pc)
        # rects for marker boxes
        fid_rects = []
        if self.marker_bboxes:
            for bb in self.marker_bboxes:
                x0, y0, x1, y1 = bb.bounds#bb
                rect = patches.Rectangle((x0,y0), np.abs(x1-x0), np.abs(y1-y0))
                fid_rects.append(rect)
            fid_pc = PatchCollection(fid_rects, facecolor='grey', edgecolor='black', alpha=1)
            ax.add_collection(fid_pc)
        lines = [((pos[u][0], pos[u][1]), (pos[v][0], pos[v][1])) for u, v in H.edges]
        lc = LineCollection(lines, colors='black', linewidth=1.5, zorder=-1)
        ax.add_collection(lc)
        for q in df_subset.quadrant.unique():
            qpos = self.quadrant_coords[q]
            qtext = f'quadrant {q}'
            ax.text(x=qpos[0], y=qpos[1], s=qtext, ha='center', clip_on=True)
            for g in df_subset.grid.unique():
                gpos = self.grid_coords[g]
                gpos = np.sum([gpos, qpos], axis=0)
                gtext = f'grid {g}'
                if g in [1,2]:
                    dy=-300
                else:
                    dy=300
                ax.text(x=gpos[0], y=gpos[1]+dy, s=gtext, ha='center', clip_on=True)
        pad = 50
        ax.set_xlim(xmin-pad, xmax+pad)
        ax.set_ylim(ymin-pad, ymax+pad)
        ax.set_aspect('equal')
        return fig, ax

    @timeit
    def write_gds(self, out_path: Union[str, Path]):
        """
        Builds and write assembled layout to GDS file
        using the current state of self.df
        """
        self.output_library.write_gds(str(out_path))

    ###############################################################
    ###################### PROPERTY BUILDERS ######################
    ###############################################################
    """ These builder are designed to exclusively mutate private attrs rather than return them """
    # @timeit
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

    def _build_global_origins(self,):
        """
        A helper to vectorize global coordinate calculation on initialization
        """
        q_coords = np.stack([np.array(self.quadrant_coords[q]) for q in sorted(self.quadrant_coords)])
        g_coords = np.stack([np.array(self.grid_coords[g]) for g in sorted(self.grid_coords)])
        d_coords = self.df[['x_um', 'y_um']].to_numpy()
        q_idx = self.df['quadrant'].to_numpy()
        g_idx = self.df['grid'].to_numpy()
        q_vecs = q_coords[q_idx]
        g_vecs = g_coords[g_idx]
        f_vecs = np.stack(self.df['field'].map(self.field_coords).to_numpy())#f_coords[f_idx]
        global_origins = q_vecs+g_vecs+f_vecs+d_coords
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
        """
        Updates self.df with bbox and poly info given the currently assigned device
        """
        if rows is None:
            rows = self.df.index[self.df["device_type"].notna()]
        
        for idx in rows:
            row = self.df.loc[idx]
            theta = np.deg2rad(row['rotation_deg'])
            origin = row.global_origin#[row['cell_name']]
            foot_poly = self.footprint_polys[row['device_type']]
            undercut_poly = self.undercut_polys[row['device_type']]
            if theta != 0:
                # rot_poly = rotate(foot_poly, theta, origin=rot_origin, use_radians=True)
                rot_poly = rotate(foot_poly, theta, origin=(0,0), use_radians=True)
                rot_undercut = rotate(undercut_poly, theta, origin=(0,0), use_radians=True)
            else:
                rot_poly = foot_poly
                rot_undercut = undercut_poly
            abs_poly = translate(rot_poly, xoff=origin[0], yoff=origin[1])
            abs_undercut = translate(rot_undercut, xoff=origin[0], yoff=origin[1])

            # use different bbox polygons depending on how overlap should be checked
            if self.assignment_spec.overlap_mode=='coarse':
                # if coarse, use device bbox for speed
                abs_bb = (abs_poly.bounds[0:2], abs_poly.bounds[2:])
            elif self.assignment_spec.overlap_mode=='fine':
                # if fine, use undercut bbox for checking undercut overlap instead
                abs_bb = (abs_undercut.bounds[0:2], abs_undercut.bounds[2:])
            # for each assigned device, also include global bounding bboxes, device polygon(s), undercut polys
            self.df.at[row.name, 'bbox'] = abs_bb
            self.df.at[row.name, 'poly'] = abs_poly
            self.df.at[row.name, 'undercut'] = abs_undercut
        self._snapshot_df(f'assignment') # update history after assignment
        

    # @timeit
    def _build_all_assembled_device_cells(self):
        """
        Constructs all unique footprint+label cells for assigned devices.
        Stores them in self.assembled_cells keyed by row['cell_label'] 
        """
        # we must initialize an empty column or pandas gets confused
        if 'bbox' not in self.df.columns:
            self.df['bbox'] = None
        if 'poly' not in self.df.columns:
            self.df['poly'] = None

        self._assembled_cells = {}
        for i, row in self.df.iterrows():
            cell_name = row['cell_name']
            # skip the row if it doesn't need updated
            if not row.get('device_type'):
                continue
            if row['cell_name'] in self._assembled_cells:
                continue
            cell = self._build_single_assembled_device_cell(row)
            self._assembled_cells[cell_name] = cell
        self._devices_dirty = False

    # @timeit
    def _build_device_hierarchy(self):
        """
        Builds and populates the quadrant/grid/field hierarchy assigned devices
        e.g., ASSIGNED_DEVICES-> QX_DEVICES -> QX_GY_DEVICES -> QX_GY_FZ_DEVICES -> dev instances
        """
        self._hierarchy_dirty = False        
        hierarchy = {
            'root': gdstk.Cell("ASSIGNED_DEVICES"),
            'quadrants': {},
            'grids': {},
            'fields': {}
        }
        root = hierarchy['root']
        for q, group_q in self.df.groupby('quadrant'):
            quadrant_cell = gdstk.Cell(f"Q{q}_DEVICES")
            hierarchy['quadrants'][q] = quadrant_cell
            quadrant_origin = self.quadrant_coords[q]

            for g, group_g in group_q.groupby('grid'):
                grid_cell = gdstk.Cell(f"Q{q}_G{g}_DEVICES")
                hierarchy['grids'][(q,g)] = grid_cell
                grid_origin = self.grid_coords[g]

                for f, group_f in group_g.groupby('field'):
                    field_cell = gdstk.Cell(f"Q{q}_G{g}_{f}_DEVICES")
                    hierarchy['fields'][(q,g,f)] = field_cell
                    field_origin = self.field_coords[f]

                    for _, row in group_f.iterrows():
                        # skip unassigned devices
                        if row.device_type is None:
                            continue
                        dev_instance = self.assembled_cells[row['cell_name']]
                        origin = (row['x_um'], row['y_um'])
                        field_cell.add(gdstk.Reference(dev_instance, origin=origin))
                    grid_cell.add(gdstk.Reference(field_cell, origin=field_origin))
                quadrant_cell.add(gdstk.Reference(grid_cell, origin=grid_origin))
            root.add(gdstk.Reference(quadrant_cell, origin=quadrant_origin))
        self._hierarchy_cells = hierarchy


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
        lib.add(self.hierarchy_cells['root'])
        lib.add(*self.hierarchy_cells['quadrants'].values())
        lib.add(*self.hierarchy_cells['grids'].values())
        lib.add(*self.hierarchy_cells['fields'].values())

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


    # @timeit
    def _build_overlap_graph(self, mode='coarse', thresh=0.0):
        """
        Constructs a networkx overlap graph using bounding boxes of devices.
        Fully vectorized for fast execution on large layouts.
        """
        G = nx.Graph()
        indices = []
        bboxes_list = []
        # Collect valid devices
        for idx, row in self.df.iterrows():
            if row['device_type'] is None or row['bbox'] is None:
                continue
            device_buffer = self.device_specs[row['device_type']].buffer
            indices.append(idx)
            xmin, ymin = row["bbox"][0]
            xmax, ymax = row["bbox"][1]
            if device_buffer != 0.0:
                xmin -= device_buffer
                ymin -= device_buffer
                xmax += device_buffer
                ymax += device_buffer
            bboxes_list.append([xmin, ymin, xmax, ymax])
            G.add_node(idx)
        if not bboxes_list:
            self._overlap_graph = G
            self._graph_dirty = False
            return
        indices = np.array(indices)
        bboxes = np.array(bboxes_list)  # shape (N, 4)
        x_min = bboxes[:, 0][:, None]
        y_min = bboxes[:, 1][:, None]
        x_max = bboxes[:, 2][:, None]
        y_max = bboxes[:, 3][:, None]

        # Vectorized bbox intersection check
        # Each cell compared only to cells with index > i
        N = len(bboxes)
        for i in range(N):
            # Compare i-th box to all boxes with j > i
            if i + 1 >= N:
                continue
            # slice remaining boxes
            x_min_j = x_min[i+1:].flatten()
            y_min_j = y_min[i+1:].flatten()
            x_max_j = x_max[i+1:].flatten()
            y_max_j = y_max[i+1:].flatten()
            # Overlap condition
            overlap_mask = (x_min[i] < x_max_j) & (x_max[i] > x_min_j) & \
                        (y_min[i] < y_max_j) & (y_max[i] > y_min_j)
            overlap_j = np.where(overlap_mask)[0] + (i + 1)  # adjust indices
            # Add edges for overlapping boxes

            # trying an undercut overlap area criteria to consider intersecting
            undercut_i = self.df.loc[indices[i], 'undercut']
            poly_i = self.df.loc[indices[i], 'poly']
            for j in overlap_j:
                # use this for only bbox (this is bbox of device region) overlap 
                if mode=='coarse':
                    G.add_edge(indices[i], indices[j])
                    continue

                elif mode=='fine':
                    undercut_j = self.df.loc[indices[j], 'undercut']
                    poly_j = self.df.loc[indices[j], 'poly']
                    # hard rule: overlapping if ANY device polygons intersect
                    if poly_i.intersects(poly_j):
                        G.add_edge(indices[i], indices[j])
                        continue
                    # soft_rule, overlapping if undercut overlap
                    overlap = undercut_i.intersection(undercut_j)
                    if overlap:
                        if thresh==0:
                            G.add_edge(indices[i], indices[j])
                            continue
                        min_area = np.min([undercut_i.area, undercut_j.area])
                        frac_overlap = overlap.area/min_area
                        if frac_overlap > thresh:
                            G.add_edge(indices[i], indices[j])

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
        Helper for one-time extraction of polygons necessary for exact overlap checks
        """
        poly_dict = {}
        for name, cell in self.footprint_cells.items():
            polys = [Polygon(p.points) for p in cell.polygons if p.layer==layer and p.datatype==datatype]
            poly = MultiPolygon(polys)
            pad = self.device_specs[name].buffer
            if pad != 0.0:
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
        Extracts a list of absolute ((xmin,ymin),(xmax,ymax)) bounding boxes of
        all instances of cells with names in `target_cells`
        """
        if target_cells is None or len(target_cells)==0:
            return []
        top_cell = self.reference_library.top_level()[0]
        bboxes = []
        def traverse(refs, origin=(0,0)):
            for r in refs:
                abs_origin = (origin[0] + r.origin[0], origin[1] + r.origin[1])
                if r.cell.name in target_cells:
                    (xmin, ymin), (xmax, ymax) = r.bounding_box()
                    abs_bb = (
                        (xmin + origin[0], ymin + origin[1]),
                        (xmax + origin[0], ymax + origin[1])
                    )
                    bboxes.append(box(abs_bb[0][0], abs_bb[0][1], abs_bb[1][0], abs_bb[1][1]))
                if r.cell.references:
                    traverse(r.cell.references, abs_origin)
        traverse(top_cell.references)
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
    
    def _normalize_hierarchy(self, row):
        """ Helper to convert quadrant,grid,dot_id strings to integers """
        def parse_id(val):
            m = re.search(r'\d+', str(val))
            return int(m.group()) if m else 0
        return pd.Series({
            "quadrant": parse_id(row["quadrant"]),
            "grid": parse_id(row["grid"]),
            "field": row["field"].upper(),
            "dot_id": parse_id(row["dot_id"])
        })
    
    def _get_label_text(self, row):
        s = f"D{row['dot_id']}"
        s = s.lower().strip('dot')
        return s

    def _get_unique_cell_id(self, row):
        s = f"Q{row.quadrant}_G{row.grid}_{row.field}_D{row.dot_id}"
        return s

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
                    layer=self.footprint_spec.output_layersc['undercut'][0],
                    datatype=self.footprint_spec.output_layers['undercut'][1]))
        # undercut = Polygon(polys.points).buffer(2.0)
        cell = gdstk.Cell(cell_name)
        cell.add(*polys)
        cell.add(*undercuts)
        return cell