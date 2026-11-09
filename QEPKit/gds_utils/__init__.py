from .targeted_layout import TargetedLayout
from .fiducial_layout import FiducialLayout
from .assignment import (
    assign_devices_custom,
    assign_devices_randomly,
    assign_devices_round_robin,
    assign_devices_largest
)

from .configs import (
    DeviceSpec,
    LibrarySpec,
    LabelSpec,
    AssignmentSpec,
    LayoutSpec,
    # BaseMarkerSpec,
    # DotArrayMarkerSpec,
    # CrossMarkerSpec,
    # SquareMarkerSpec,
    # LevelSpec,
    # GlobalPattern,
    # LayoutSpec,
    # MarkerType
)

from .utils import cell_area
from .text import text_to_polygons, load_fonts, get_cell_scale, get_font_scale

__all__ = [
    # GDS layout assembler
    "TargetedLayout",
    "FiducialLayout",

    # device assignemnts
    "assign_devices_custom",
    "assign_devices_randomly",
    "assign_devices_round_robin",
    "assign_devices_largest"

    # input specs
    "DeviceSpec",
    "LibrarySpec",
    "LabelSpec",
    "AssignmentSpec",
    "LayoutSpec",

    # misc utilities
    "text_to_polygons",
    "load_fonts",
    "get_font_scale",
    "get_cell_scale",
    "cell_area",
]


# LAYOUT REF:
# gds_utils/
#     targeted_layout.py   → for emitter-targeted devices
#         class TargetedLayout
#             - assign_devices()
#             - build_labels_library()
#             - build_cells()
#             - build_final_library()

#     grid_layout.py       → for array/grid-like device patterns
#         class GridLayout
#             - from_grid() or from_array()
#             - build_labels_library()
#             - build_cells()
#             - build_final_library()
    
#     fiducial_layout.py   → for fiducials, field labels, calibration marks
#         functions or a small PatternLayout class
#             - make_fiducial()
#             - make_field_label()
#             - make_quadrant()
#             - make_grid_unit()
