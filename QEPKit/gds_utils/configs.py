"""
Configuration Specifications

Contains helper dataclasses that group related input parameters to 
reduce the clutter of Layout object signatures. It provides a single 
import source for both targeted assignment specs and fiducial layout specs.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Union, Callable
from pathlib import Path
import gdstk

# =============================================================================
# Targeted Assignment Specifications
# =============================================================================

@dataclass
class DeviceSpec:
    """ 
    Centralizes footprint-specific parameters for device assignment. 
    
    Attributes:
        center (Optional[float]): The target central wavelength in nm.
        fwhm (Optional[float]): The spectral tolerance (Full Width at Half Maximum) in nm.
        priority (float): Weighting score used for overlap resolution.
        rotations (List[float]): Allowed rotation angles (in degrees) during assignment.
        buffer (float): Additional physical clearance buffer added around the device in µm.
        label_offset (Tuple[float, float]): (x, y) shift for the text label relative to the device origin.
    """
    center: Optional[float] = None
    fwhm: Optional[float] = None
    priority: float = 1.0
    rotations: List[float] = field(default_factory=lambda: [0.0])
    buffer: float = 0.0
    label_offset: Tuple[float, float] = (0.0, 0.0)

@dataclass
class LibrarySpec:
    """ 
    Centralizes GDS library-specific parameters for footprint extraction. 
    
    Attributes:
        source (Union[Path, gdstk.Library, str]): Path to the .gds file or an active gdstk.Library.
        input_layers (Dict[str, Tuple[int, int]]): Mapping of layer logic names to (layer, datatype).
        output_layers (Dict[str, Tuple[int, int]]): Mapping for layer re-assignment during assembly.
        scale (float): Scaling factor to apply to the library upon load.
        exclude_cells (Optional[List[str]]): Specific cell names to ignore during loading.
    """
    source: Union[Path, gdstk.Library, str]
    input_layers: Dict[str, Tuple[int, int]]
    output_layers: Dict[str, Tuple[int, int]]
    scale: float = 1.0
    exclude_cells: Optional[List[str]] = None

    def load(self) -> gdstk.Library:
        if isinstance(self.source, gdstk.Library):
            lib = self.source
        elif isinstance(self.source, (str, Path)):
            lib = gdstk.read_gds(str(self.source), filter=self.input_layers.values())
        else:
            raise TypeError(f"Unsupported library source: {type(self.source)}")
        return lib

@dataclass
class LabelSpec:
    """
    Configuration for dynamic text label generation.
    
    Attributes:
        layer (Tuple[int, int]): GDS (layer, datatype) for the text.
        font (str): Name of the TTF font to use (e.g., 'Aerorelix Stencil').
        height (float): Font height in µm.
        anchor (str): Alignment anchor for the text bounding box (e.g., 'center').
    """
    layer: Tuple[int, int] = (0, 0)
    font: str = "Aerorelix Stencil"
    height: float = 3.0  
    anchor: str = 'center'

@dataclass
class AssignmentSpec:
    """
    Configuration for resolving spatial conflicts and overlap trimming.
    
    Attributes:
        marker_names (List[str]): List of metallic/reference cell names to strictly avoid overlapping.
        overlap_mode (str): 'coarse' (bounding boxes) or 'fine' (exact polygon intersections).
        overlap_thresh (float): Fractional area threshold above which an overlap is considered a collision.
        size_thresh (float): Tolerance threshold for grouping devices into the same size bin.
        trim_rule (str): Graph resolution algorithm to use (e.g., 'mwis' or 'mis').
        weight (float): Balance weight between device size and assignment equality during MWIS.
    """
    marker_names: List[str] = field(default_factory=list)
    overlap_mode: str = "fine"
    overlap_thresh: float = 0.01
    size_thresh: float = 0.1
    trim_rule: str = 'mwis'
    weight: float = 0.0


# =============================================================================
# Fiducial Geometry Specifications
# =============================================================================

@dataclass
class BasePatternSpec:
    """ Base specification for all pattern geometries. """
    layer: int
    datatype: int = 0

@dataclass
class DotArrayPatternSpec(BasePatternSpec):
    """ Specifies a grid array of circular dots. """
    dot_diameter: float = 1.0
    rows: int = 3
    columns: int = 3
    pitch_x: float = 2.5
    pitch_y: float = 2.5

@dataclass
class CrossPatternSpec(BasePatternSpec):
    """ Specifies a simple cross (plus-sign) marker. """
    length: float = 10.0
    width: float = 2.0

@dataclass
class SquarePatternSpec(BasePatternSpec):
    """ Specifies a simple square box. """
    size: float = 1000.0

@dataclass
class ArrowPatternSpec(BasePatternSpec):
    """ Specifies a directional arrow. """
    length: float = 50.0
    width: float = 5.0
    head_length: float = 15.0
    head_width: float = 15.0
    direction: str = 'up'

@dataclass
class OverlayArrayPatternSpec:
    """ Specifies a complex multi-layer overlay array. """
    metal_layer: int
    etch_layer: int
    datatype: int = 0
    metal_diameter: float = 1.0 
    etch_diameter: float = 0.8 
    rows: int = 12
    columns: int = 12
    pitch_x: float = 5
    pitch_y: float = 5
    offset_x: float = 2.5
    offset_y: float = 2.5

@dataclass
class EBLTargetPatternSpec:
    """ Specifies an EBL target pattern with a central marker and pointer arrows. """
    target: 'PatternType'
    arrow_length: float = 20.0
    arrow_width: float = 10.0
    arrow_head_width: float = 15
    arrow_head_length: float = 15
    gap: float = 50.0 
    num_arrows: int = 4 

@dataclass
class PseudoEmitterSpec:
    """ Configuration for injecting mock pseudo-emitters (random dots) into a layout level. """
    emitters_per_field: int = 10
    field_size: float = 80.0
    layer: int = 3
    datatype: int = 0
    dot_diameter: float = 0.2

PatternType = Union[
    DotArrayPatternSpec, CrossPatternSpec, SquarePatternSpec, 
    OverlayArrayPatternSpec, ArrowPatternSpec, EBLTargetPatternSpec,
    PseudoEmitterSpec
]


# =============================================================================
# Fiducial Hierarchy & Layout Specifications
# =============================================================================

@dataclass
class Pattern:
    """ Pairs a pattern geometry specification with absolute or relative insertion coordinates. """
    name: str
    pattern_spec: PatternType
    positions: List[Tuple[float, float]]

@dataclass
class WriteFieldSpec:
    """ Specifies the boundary box for a lithography write field. """
    layer: int
    datatype: int = 0
    width: float = 1000.0
    height: float = 1000.0
    offset: float = 0.0

@dataclass
class LevelSpec:
    """ Defines a single hierarchical step in the array layout (e.g., Quadrant, Grid, or Field). """
    parent: str
    child: str
    columns: int                
    rows: int                   
    pitch_x: float              
    pitch_y: float              
    
    corner_patterns: Optional[Pattern] = None
    write_field: Optional[WriteFieldSpec] = None
    local_patterns: List[Pattern] = field(default_factory=list)
    
    name_formatter: Optional[Callable[[int, int], str]] = None
    
    render_labels: bool = False
    text_size: float = 10.0
    text_layer: int = 1
    text_font: str = 'Aerorelix Stencil'
    label_anchor: str = "center" 
    label_offset: Tuple[float, float] = (0.0, 0.0)
    wrap_children: bool = False
    pseudo_emitters: Optional[PseudoEmitterSpec] = None


@dataclass
class LayoutSpec:
    """ The master configuration container for generating the complete fiducial layout. """
    levels: List[LevelSpec]
    global_patterns: List[Pattern] = field(default_factory=list)
    global_offset: Tuple[float, float] = (0.0, 0.0)