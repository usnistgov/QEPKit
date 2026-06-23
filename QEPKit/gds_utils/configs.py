"""
Contains some helper classes that group related input parameters to 
reduce clutter of Layout object signatures
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Union
from gdstk import Library, read_gds
from pathlib import Path
# ----------------------------
# Configuration dataclasses
# ----------------------------
@dataclass
class DeviceSpec:
    """ A class to centralize footprint-specific parameters """
    center: Optional[float] = None
    fwhm: Optional[float] = None
    priority: Optional[List] = 1
    rotations: Optional[List] = None
    buffer: float = 0.0
    label_offset: Tuple[float,float] = (0,0)

@dataclass
class LibrarySpec:
    """ A class to centralize GDS library-specific parameters """
    source: Union[Path, Library, str]
    input_layers: Dict[str, Tuple[int, int]]
    output_layers: Dict[str, Tuple[int, int]]
    scale: float = 1.0
    exclude_cells: Optional[List[str]] = None

    def load(self) -> Library:
        if isinstance(self.source, Library):
            lib = self.source
        elif isinstance(self.source, str) or isinstance(self.source, Path):
            lib = read_gds(str(self.source), filter=self.input_layers.values())
        else:
            raise TypeError(f"Unsupported library source: {type(self.source)}")
        return lib

@dataclass
class LabelSpec:
    layer: Tuple[int, int] = (0,0)
    font: str = "Aerorelix Stencil"
    height: float = 3.0  # in um
    anchor: str = 'center'



@dataclass
class AssignmentSpec:
    marker_names: str = ""
    overlap_mode: str = "fine"
    overlap_thresh: float = 0.01
    size_thresh: float = 0.1
    trim_rule: str = 'mwis'
    weight: float = 0.0

