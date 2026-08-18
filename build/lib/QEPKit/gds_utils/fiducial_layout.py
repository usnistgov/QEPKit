"""
Fiducial Layout Generator

This module provides a programmatic interface for defining and generating hierarchical 
GDSII reference marker layouts (e.g., coordinate grids, alignment markers, and labels).
All length and coordinate parameters assume micrometers (µm).
"""
import gdstk
import numpy as np
import pandas as pd
# from dataclasses import dataclass, field
from typing import Tuple, Dict#List, Tuple, Callable, Union, Dict, Optional
from pathlib import Path
from .text import get_font_scale, text_to_polygons, load_fonts

from .configs import (
    DotArrayPatternSpec, CrossPatternSpec, SquarePatternSpec, 
    OverlayArrayPatternSpec, ArrowPatternSpec, EBLTargetPatternSpec,
    # Pattern, WriteFieldSpec, LevelSpec,
    LayoutSpec, PatternType
)

# =============================================================================
# Core Generator Logic
# =============================================================================
class FiducialLayout:
    """
    Engine for generating GDSII reference structures from a hierarchical specification.
    
    This class handles the conversion of parametric `LayoutSpec` objects into 
    compiled `gdstk.Library` files, managing cell caching, fonts, and coordinate transforms.
    """
    def __init__(self, spec: LayoutSpec):
        """
        Initializes the layout generator with a given layout specification.

        Args:
            spec (LayoutSpec): The configuration defining the hierarchical layout.
        """
        self.spec = spec
        self.lib = gdstk.Library()
        self._pattern_cache: Dict[str, gdstk.Cell] = {}
        self._cell_cache: Dict[str, gdstk.Cell] = {}
        self._scale_cache: Dict[Tuple[str, float], float] = {}
        self._base_pseudo_emitters: Dict[Tuple[int, str], List[dict]] = {}

        # have to load fonts, otherwise we get "font not found" errors
        font_directory = Path(__file__).parent / 'fonts'
        if font_directory.exists():
            load_fonts(font_directory)
        else:
            print(f"Warning: Default font directory {font_directory} not found.")
        
    def _get_font_scale(self, font: str, size: float) -> float:
        """ Fetches or calculates the um scaling factor for a specific font and target size. """
        key = (font, size)
        if key not in self._scale_cache:
            self._scale_cache[key] = get_font_scale(font, height_um=size)
        return self._scale_cache[key]

    def _get_or_create_label_cell(self, text: str, font: str, size: float, layer: int, alignment: str = 'center') -> gdstk.Cell:
        """ Instantiates a GDS cell containing the vectorized text, utilizing a cache to avoid duplicates. """
        cell_name = f"LABEL_{text}" 
        if cell_name in self._cell_cache:
            return self._cell_cache[cell_name]
        cell = gdstk.Cell(cell_name)
        
        # an option to use native gdspy/gdstk fonts
        if font.lower() in ['default', 'gdspy', 'gdstk']:
            polys = gdstk.text(text, size, position=(0, 0), layer=layer)
            
            if polys and alignment == 'center':
                min_x = min(p.bounding_box()[0][0] for p in polys)
                min_y = min(p.bounding_box()[0][1] for p in polys)
                max_x = max(p.bounding_box()[1][0] for p in polys)
                max_y = max(p.bounding_box()[1][1] for p in polys)
                cx = (min_x + max_x) / 2.0
                cy = (min_y + max_y) / 2.0
                for p in polys:
                    p.translate(-cx, -cy)
        
        # Or, use my custom font renderer
        else:
            scale = self._get_font_scale(font, size)
            polys = text_to_polygons(
                text=text, 
                font=font, 
                scale=scale, 
                position=(0, 0), 
                layer=layer, 
                alignment=alignment
            )
            for p in polys:
                p.layer = layer
                
        cell.add(*polys)
        self.lib.add(cell)
        self._cell_cache[cell_name] = cell
        return cell

    def _get_or_create_pattern(self, pattern_spec: PatternType, name: str = None) -> gdstk.Cell:
        """ Generates the requested pattern geometry, utilizing custom names when provided. """
        cache_key = f"{name}_{str(pattern_spec)}" if name else str(pattern_spec)
        if cache_key in self._pattern_cache:
            return self._pattern_cache[cache_key]

        if name:
            cell_name = name
        else:
            spec_type = type(pattern_spec).__name__.replace('PatternSpec', '').replace('Spec', '').upper()
            cell_name = f"PATTERN_{spec_type}"

        base_name = cell_name
        counter = 1
        while cell_name in self._cell_cache:
            cell_name = f"{base_name}_{counter}"
            counter += 1

        pattern_cell = gdstk.Cell(cell_name)
        self._cell_cache[cell_name] = pattern_cell 

        if isinstance(pattern_spec, CrossPatternSpec):
            layer_props = {"layer": pattern_spec.layer, "datatype": getattr(pattern_spec, 'datatype', 0)}
            pattern_cell.add(gdstk.cross((0, 0), pattern_spec.length, pattern_spec.width, **layer_props))
            
        elif isinstance(pattern_spec, SquarePatternSpec):
            layer_props = {"layer": pattern_spec.layer, "datatype": getattr(pattern_spec, 'datatype', 0)}
            half = pattern_spec.size / 2.0
            pattern_cell.add(gdstk.rectangle((-half, -half), (half, half), **layer_props))
            
        elif isinstance(pattern_spec, DotArrayPatternSpec):
            layer_props = {"layer": pattern_spec.layer, "datatype": getattr(pattern_spec, 'datatype', 0)}
            radius = pattern_spec.dot_diameter / 2.0
            start_x = -((pattern_spec.columns - 1) * pattern_spec.pitch_x) / 2.0
            start_y = ((pattern_spec.rows - 1) * pattern_spec.pitch_y) / 2.0
            
            for col in range(pattern_spec.columns):
                for row in range(pattern_spec.rows):
                    cx = start_x + (col * pattern_spec.pitch_x)
                    cy = start_y - (row * pattern_spec.pitch_y)
                    pattern_cell.add(gdstk.ellipse((cx, cy), radius, **layer_props))
                    
        elif isinstance(pattern_spec, OverlayArrayPatternSpec):
            metal_radius = pattern_spec.metal_diameter / 2.0
            m_start_x = -((pattern_spec.columns - 1) * pattern_spec.pitch_x) / 2.0
            m_start_y = ((pattern_spec.rows - 1) * pattern_spec.pitch_y) / 2.0
            
            for col in range(pattern_spec.columns):
                for row in range(pattern_spec.rows):
                    cx = m_start_x + (col * pattern_spec.pitch_x)
                    cy = m_start_y - (row * pattern_spec.pitch_y)
                    pattern_cell.add(gdstk.ellipse((cx, cy), metal_radius, layer=pattern_spec.metal_layer, datatype=pattern_spec.datatype))
                    
            if pattern_spec.columns > 1 and pattern_spec.rows > 1:
                etch_radius = pattern_spec.etch_diameter / 2.0
                e_start_x = -((pattern_spec.columns - 2) * pattern_spec.pitch_x) / 2.0
                e_start_y = ((pattern_spec.rows - 2) * pattern_spec.pitch_y) / 2.0
                
                for col in range(pattern_spec.columns - 1):
                    for row in range(pattern_spec.rows - 1):
                        cx = e_start_x + (col * pattern_spec.pitch_x)
                        cy = e_start_y - (row * pattern_spec.pitch_y)
                        pattern_cell.add(gdstk.ellipse((cx, cy), etch_radius, layer=pattern_spec.etch_layer, datatype=pattern_spec.datatype))

        elif isinstance(pattern_spec, ArrowPatternSpec):
            import numpy as np
            layer_props = {"layer": pattern_spec.layer, "datatype": getattr(pattern_spec, 'datatype', 0)}
            hl, hw = pattern_spec.head_length, pattern_spec.head_width
            l, w = pattern_spec.length, pattern_spec.width
            
            head = gdstk.Polygon([(0, 0), (-hl, hw/2.0), (-hl, -hw/2.0)], **layer_props)
            shaft = gdstk.Polygon([(-hl, w/2.0), (-l, w/2.0), (-l, -w/2.0), (-hl, -w/2.0)], **layer_props)
            
            rotations = {'right': 0, 'up': np.pi/2, 'left': np.pi, 'down': -np.pi/2}
            theta = rotations.get(pattern_spec.direction.lower(), 0)
            
            head.rotate(theta, (0,0))
            shaft.rotate(theta, (0,0))
            pattern_cell.add(head, shaft)

        elif isinstance(pattern_spec, EBLTargetPatternSpec):
            target_cell = self._get_or_create_pattern(pattern_spec.target, name=f"{cell_name}_TARGET")
            pattern_cell.add(gdstk.Reference(target_cell, origin=(0,0)))

            t_layer = getattr(pattern_spec.target, 'layer', getattr(pattern_spec.target, 'metal_layer', 1))
            t_datatype = getattr(pattern_spec.target, 'datatype', 0)
            
            d = pattern_spec.gap
            def add_pointer(direction, dx, dy):
                arrow = ArrowPatternSpec(
                    layer=t_layer, datatype=t_datatype,
                    length=pattern_spec.arrow_length, 
                    width=pattern_spec.arrow_width,
                    head_length=pattern_spec.arrow_head_length, 
                    head_width=pattern_spec.arrow_head_width,  
                    direction=direction
                )
                arrow_cell = self._get_or_create_pattern(arrow) 
                pattern_cell.add(gdstk.Reference(arrow_cell, origin=(dx, dy)))

            if pattern_spec.num_arrows >= 2:
                add_pointer('right', -d, 0)  
                add_pointer('left', d, 0)    
            if pattern_spec.num_arrows == 4:
                add_pointer('down', 0, d)    
                add_pointer('up', 0, -d)  
                    
        self.lib.add(pattern_cell)
        self._pattern_cache[cache_key] = pattern_cell
        return pattern_cell

    def _build_master_level(self, level_idx: int) -> gdstk.Cell:
        """ Recursively builds the GDS hierarchy starting from the lowest level up. """
        level_spec = self.spec.levels[level_idx]
        cell_name = f"MASTER_{level_spec.parent.upper()}"
        
        if cell_name in self._cell_cache:
            return self._cell_cache[cell_name]
            
        current_cell = gdstk.Cell(cell_name)
        self._cell_cache[cell_name] = current_cell
        
        # 1. DEDICATED WRITE FIELD
        if level_spec.write_field:
            wf = level_spec.write_field
            wf_name = f"WRITE_FIELD_{wf.width}x{wf.height}"
            if wf_name not in self._cell_cache:
                wf_cell = gdstk.Cell(wf_name)
                half_w, half_h = wf.width / 2.0, wf.height / 2.0
                wf_cell.add(gdstk.rectangle((-half_w, -half_h), (half_w, half_h), layer=wf.layer, datatype=wf.datatype))
                self.lib.add(wf_cell)
                self._cell_cache[wf_name] = wf_cell
                
            current_cell.add(gdstk.Reference(self._cell_cache[wf_name], origin=wf.offset))

        # 2. LOCAL PATTERNS
        for pattern in level_spec.local_patterns:
            p_pattern = self._get_or_create_pattern(pattern.pattern_spec, name=pattern.name) 
            for (px, py) in pattern.positions:
                current_cell.add(gdstk.Reference(p_pattern, origin=(px, py)))

        # 3. CORNER PATTERNS
        if level_spec.corner_patterns:
            c_spec = level_spec.corner_patterns
            c_pattern = self._get_or_create_pattern(c_spec.pattern_spec, name=c_spec.name)
            v_start_x = -(level_spec.columns * level_spec.pitch_x) / 2.0
            v_start_y = (level_spec.rows * level_spec.pitch_y) / 2.0
            for col in range(level_spec.columns + 1):
                for row in range(level_spec.rows + 1):
                    vx = v_start_x + (col * level_spec.pitch_x)
                    vy = v_start_y - (row * level_spec.pitch_y)
                    for (ox, oy) in c_spec.positions:
                        current_cell.add(gdstk.Reference(c_pattern, origin=(vx + ox, vy + oy)))

        # 4. TILES & DYNAMIC LABELS
        t_start_x = -((level_spec.columns - 1) * level_spec.pitch_x) / 2.0
        t_start_y = ((level_spec.rows - 1) * level_spec.pitch_y) / 2.0

        for col in range(level_spec.columns):
            for row in range(level_spec.rows):
                tx = t_start_x + (col * level_spec.pitch_x)
                ty = t_start_y - (row * level_spec.pitch_y)
                
                child_sub_id = level_spec.name_formatter(col, row) if level_spec.name_formatter else f"{col}x{row}"
                master_child = self._build_master_level(level_idx - 1) if level_idx > 0 else None

                # --- Pseudo Emitters ---
                if level_spec.pseudo_emitters:
                    pes = level_spec.pseudo_emitters
                    dot_spec = DotArrayPatternSpec(
                        layer=pes.layer, datatype=pes.datatype, 
                        dot_diameter=pes.dot_diameter, rows=1, columns=1
                    )
                    pattern_cell = self._get_or_create_pattern(dot_spec, name='PSEUDO_EMITTER')
                    
                    rel_x = (np.random.rand(pes.emitters_per_field) - 0.5) * pes.field_size
                    rel_y = (np.random.rand(pes.emitters_per_field) - 0.5) * pes.field_size
                    
                    field_dots = []
                    for idx, (dx, dy) in enumerate(zip(rel_x, rel_y)):
                        field_dots.append({
                            'dot_id': idx + 1,
                            'x_um': dx, 
                            'y_um': dy, 
                            # 'wavelength': np.random.normal(738, 2)
                        })
                        current_cell.add(gdstk.Reference(pattern_cell, origin=(tx + dx, ty + dy)))
                        
                    self._base_pseudo_emitters[(level_idx, child_sub_id)] = field_dots
                
                # --- Anchor Calculation ---
                anchor_x, anchor_y = 0.0, 0.0
                if level_spec.label_anchor == "top_center":
                    anchor_y = level_spec.pitch_y / 2.0
                elif level_spec.label_anchor == "bottom_center":
                    anchor_y = -level_spec.pitch_y / 2.0
                    
                lx = tx + anchor_x + level_spec.label_offset[0]
                ly = ty + anchor_y + level_spec.label_offset[1]
                
                if level_spec.wrap_children:
                    wrapper_name = str(child_sub_id)
                    if wrapper_name in self._cell_cache:
                        wrapper_cell = self._cell_cache[wrapper_name]
                    else:
                        wrapper_cell = gdstk.Cell(wrapper_name)
                        self._cell_cache[wrapper_name] = wrapper_cell
                        self.lib.add(wrapper_cell)
                        
                        if master_child:
                            wrapper_cell.add(gdstk.Reference(master_child, origin=(0,0)))

                        if level_spec.render_labels:
                            label_cell = self._get_or_create_label_cell(
                                text=child_sub_id,
                                font=level_spec.text_font,
                                size=level_spec.text_size,
                                layer=level_spec.text_layer,
                                alignment=level_spec.label_anchor)
                            
                            wrapper_cell.add(gdstk.Reference(label_cell, origin=(anchor_x + level_spec.label_offset[0], 
                                                                                 anchor_y + level_spec.label_offset[1])))
                            
                    current_cell.add(gdstk.Reference(wrapper_cell, origin=(tx, ty)))
                else:
                    if master_child:
                        current_cell.add(gdstk.Reference(master_child, origin=(tx, ty)))
                    if level_spec.render_labels:
                        label_cell = self._get_or_create_label_cell(
                            text=child_sub_id,
                            font=level_spec.text_font,
                            size=level_spec.text_size,
                            layer=level_spec.text_layer,
                            alignment=level_spec.label_anchor
                        )
                        current_cell.add(gdstk.Reference(label_cell, origin=(lx, ly)))

        self.lib.add(current_cell)
        return current_cell

    # def get_pseudo_emitter_df(self) -> pd.DataFrame:
    #     """
    #     Compiles the full hierarchical DataFrame of all pseudo-emitters 
    #     generated during the layout creation.
        
    #     Returns:
    #         pd.DataFrame: A dataset containing the hierarchical locations and relative 
    #                       coordinates of the dots.
    #     """
    #     active_nodes = [{'hierarchy': {}, 'level_paths': {}}]
        
    #     for i, level in enumerate(self.spec.levels):
    #         new_nodes = []
    #         for node in active_nodes:
    #             for col in range(level.columns):
    #                 for row in range(level.rows):
    #                     sub_id = level.name_formatter(col, row) if level.name_formatter else f"{col}x{row}"
                        
    #                     new_hierarchy = node['hierarchy'].copy()
    #                     new_hierarchy[level.parent.capitalize()] = sub_id
    #                     if i == len(self.spec.levels) - 1:
    #                         new_hierarchy[level.child.capitalize()] = sub_id
                            
    #                     new_paths = node['level_paths'].copy()
    #                     new_paths[i] = sub_id
                        
    #                     new_nodes.append({
    #                         'hierarchy': new_hierarchy,
    #                         'level_paths': new_paths
    #                     })
    #         active_nodes = new_nodes
            
    #     emitter_data = []
    #     for node in active_nodes:
    #         for i, level in enumerate(self.spec.levels):
    #             if level.pseudo_emitters:
    #                 sub_id = node['level_paths'][i]
    #                 dots = self._base_pseudo_emitters.get((i, sub_id), [])
    #                 for dot in dots:
    #                     row_data = dot.copy()
    #                     row_data.update(node['hierarchy'])
    #                     emitter_data.append(row_data)
                        
    #     return pd.DataFrame(emitter_data)
    
    # def get_pseudo_emitter_df(self) -> pd.DataFrame:
    #     """
    #     Walks the LayoutSpec hierarchy to expand the master pseudo-emitters 
    #     into a full DataFrame, including all hierarchical level names.
    #     """
    #     import pandas as pd
        
    #     if not hasattr(self, '_base_pseudo_emitters') or not self._base_pseudo_emitters:
    #         print("No pseudo-emitters were generated.")
    #         return pd.DataFrame()

    #     all_emitters = []

    #     # Recursive function to walk top-down
    #     def walk_hierarchy(level_idx: int, current_labels: dict):
    #         if level_idx < 0:
    #             return

    #         level_spec = self.spec.levels[level_idx]

    #         for col in range(level_spec.columns):
    #             for row in range(level_spec.rows):
    #                 # 1. Determine the label for this specific child
    #                 sub_id = level_spec.name_formatter(col, row) if level_spec.name_formatter else f"{col}x{row}"
                    
    #                 # 2. Add it to our running dictionary of labels
    #                 new_labels = current_labels.copy()
    #                 new_labels[level_spec.child] = sub_id

    #                 # 3. Check if this level generated pseudo-emitters
    #                 if getattr(level_spec, 'pseudo_emitters', None):
                        
    #                     # Safely fetch the dots generated for this sub_id
    #                     # Handles both nested dicts and flat dicts
    #                     if level_spec.child in self._base_pseudo_emitters:
    #                         dots = self._base_pseudo_emitters[level_spec.child].get(sub_id, [])
    #                     else:
    #                         dots = self._base_pseudo_emitters.get(sub_id, [])
                        
    #                     # Add the hierarchical labels to every dot
    #                     for dot in dots:
    #                         record = new_labels.copy()
    #                         record.update(dot)  # Adds x_um, y_um, wavelength
    #                         all_emitters.append(record)

    #                 # 4. Continue walking down to the next level
    #                 walk_hierarchy(level_idx - 1, new_labels)

    #     # Start the walk from the top level (e.g., Quadrant -> Grid -> Field)
    #     top_idx = len(self.spec.levels) - 1
    #     walk_hierarchy(top_idx, {})

    #     # Return a nicely formatted DataFrame
    #     df = pd.DataFrame(all_emitters)
        
    #     # Reorder columns so the hierarchy labels are on the far left
    #     if not df.empty:
    #         # self.spec.levels[::-1] reads top-to-bottom
    #         label_cols = [l.child for l in self.spec.levels[::-1]]
    #         data_cols = [c for c in df.columns if c not in label_cols]
    #         df = df[label_cols + data_cols]
            
    #     return df
    
    def get_pseudo_emitter_df(self) -> pd.DataFrame:
        """
        Walks the LayoutSpec hierarchy to expand the master pseudo-emitters 
        into a full DataFrame, including all hierarchical level names.
        """
        import pandas as pd
        
        if not hasattr(self, '_base_pseudo_emitters') or not self._base_pseudo_emitters:
            print("No pseudo-emitters were generated.")
            return pd.DataFrame()

        all_emitters = []

        def walk_hierarchy(level_idx: int, current_labels: dict):
            if level_idx < 0:
                return

            level_spec = self.spec.levels[level_idx]

            for col in range(level_spec.columns):
                for row in range(level_spec.rows):
                    # 1. Determine the label for this specific child
                    sub_id = level_spec.name_formatter(col, row) if level_spec.name_formatter else f"{col}x{row}"
                    
                    new_labels = current_labels.copy()
                    new_labels[level_spec.child] = sub_id

                    # 2. Check for the tuple key! e.g., (0, 'A0')
                    dict_key = (level_idx, sub_id)
                    if dict_key in self._base_pseudo_emitters:
                        dots = self._base_pseudo_emitters[dict_key]
                        for dot in dots:
                            record = new_labels.copy()
                            record.update(dot)
                            all_emitters.append(record)

                    # 3. Keep walking down
                    walk_hierarchy(level_idx - 1, new_labels)

        # Start from the highest level
        top_idx = len(self.spec.levels) - 1
        walk_hierarchy(top_idx, {})

        df = pd.DataFrame(all_emitters)
        
        # Organize columns so hierarchy labels are first
        if not df.empty:
            label_cols = [l.child for l in self.spec.levels[::-1]]
            data_cols = [c for c in df.columns if c not in label_cols]
            df = df[label_cols + data_cols]
            
        return df

    def generate(self, top_cell_name: str = 'TOP') -> gdstk.Library:
        """ 
        Generates the full layout and sets the top-level reference cell. 
        
        Args:
            top_cell_name (str): The name for the uppermost cell in the GDS hierarchy. Defaults to 'TOP'.
            
        Returns:
            gdstk.Library: The compiled GDSII library containing all generated structures.
        """
        top_level_idx = len(self.spec.levels) - 1
        top_master = self._build_master_level(top_level_idx)
        
        top_cell = gdstk.Cell(top_cell_name)
        
        top_cell.add(gdstk.Reference(top_master, origin=self.spec.global_offset))
        
        for pattern in self.spec.global_patterns:
            pattern_cell = self._get_or_create_pattern(pattern.pattern_spec)
            for (px, py) in pattern.positions:
                gx = px + self.spec.global_offset[0]
                gy = py + self.spec.global_offset[1]
                top_cell.add(gdstk.Reference(pattern_cell, origin=(gx, gy)))

        self.lib.add(top_cell)
        return self.lib