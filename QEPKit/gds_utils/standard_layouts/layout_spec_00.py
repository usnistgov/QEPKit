import string

from ..configs import (
    LayoutSpec, 
    LevelSpec, 
    DotArrayPatternSpec, 
    OverlayArrayPatternSpec,
    EBLTargetPatternSpec,
    SquarePatternSpec,
    Pattern,
    WriteFieldSpec,
    CrossPatternSpec
)

# free to choose grid naming convention, this is 'serpentine' style
GRID_MAPPING = [
    ["grid 1", "grid 2"],
    ["grid 4", "grid 3"]
]

# defines custom field naming convention (e.g., 'A1', 'B2', etc.. or 'X1Y1', ...)
def field_formatter(col: int, row: int) -> str:
    letters = list(string.ascii_uppercase)
    return f"{letters[col]}{row}"

# corner markers that get placed at field vertices (e.g., 3x3 metallic dots arrays or crosses)
field_fiducials = Pattern(
    name = 'field_fiducial',
    pattern_spec = DotArrayPatternSpec(
        layer=1, datatype=0,
        dot_diameter=1.0, rows=3, columns=3, pitch_x=2.5, pitch_y=2.5
    ),
    positions = [(0,0)] # this is local offset from field vertices! NOT absolute positions
)

# generally we keep each 'grid' contained within a single write field (here max is 1mm by 1mm)
wf_box = WriteFieldSpec(layer=10, datatype=0, width=1000, height=1000, offset=(0,0))

# calibration array for
metal_calib_array = Pattern(
    name="metal_calibration_array",
    pattern_spec=DotArrayPatternSpec(
        layer=1, datatype=0, dot_diameter=1.0, rows=24, columns=24, pitch_x=2.5, pitch_y=2.5
    ),
    positions=[(-300, -440), (-300, 440), (300,440), (300,-440)]  
)
# same pattern as above, but different layer to indicate etched pattern
etch_calib_array = Pattern(
    name="etch_calibration_array",
    pattern_spec=DotArrayPatternSpec(
        layer=2, datatype=0, dot_diameter=1.0, rows=24, columns=24, pitch_x=2.5, pitch_y=2.5
    ),
    positions=[(-100, -440), (-100, 440), (100,440), (100,-440)]  
)

# metallic dots with interlaced etched pattern (to be writted with devices to measure EBL overlay)
overlay_array = Pattern(
    name = 'overlay_array',
    pattern_spec = OverlayArrayPatternSpec(
        metal_layer = 1,
        etch_layer = 2,
        datatype = 0,
        metal_diameter = 1,
        etch_diameter = 0.6,
        rows = 12,
        columns = 12,
        pitch_x = 5,
        pitch_y = 5,
        offset_x = 2.5,
        offset_y = 2.5,
    ),
    positions=[(-200, -440), (-200, 440), (200,440), (200,-440)]  
)

# 8um square boxes (with optional arrows) for Raith EBL system (within each grid)
ebl_local_mark = Pattern(
    name = 'ebl_local_mark',
    pattern_spec = EBLTargetPatternSpec(
        target = SquarePatternSpec(size=8, layer=1, datatype=0),
        arrow_width = 0,
        arrow_length = 0,
        arrow_head_width = 10,
        arrow_head_length = 15,
        gap = 30,
        num_arrows = 4
    ),
    positions = [(-440,440),(-440,-440),(440,440),(440,-440),(-440,0),(440,0),(0,-440)]
)

# same as above, but global chip alignment marks
ebl_global_mark = Pattern(
    name = 'ebl_global_mark',
    pattern_spec = EBLTargetPatternSpec(
        target = SquarePatternSpec(size=8, layer=1, datatype=0),
        arrow_width = 10,
        arrow_length = 50,
        arrow_head_width = 25,
        arrow_head_length = 15,
        gap = 50,
        num_arrows = 4
    ),
    positions = [(-1450,1450),(-1450,-1450),(1450,1450),(1450,-1450),(-1450,0),(1450,0),(0,-1450),(0,1450)]
)

# some crosses for potential MLA processing
mla_global_mark = Pattern(
    name = 'mla_global_mark',
    pattern_spec = CrossPatternSpec(
        layer = 1,
        datatype = 0,
        length = 300,
        width = 10,
    ),
    positions = [(-1450,725),(-1450,-725),(-725,-1450),(725,-1450),(1450,725),(1450,-725)]
)

# define the hierarchy
layout_spec_00 = LayoutSpec(
    levels=[
        # define our grid of fields
        LevelSpec(
            parent= "grid",
            child = 'field',
            columns=14, rows=14, pitch_x=50.0, pitch_y=50.0,
            corner_patterns=field_fiducials,  
            write_field=wf_box,           
            local_patterns=[
                metal_calib_array,
                etch_calib_array,
                overlay_array,
                ebl_local_mark,
            ],
            render_labels=True,   # generates field labels               
            wrap_children=False,
            text_layer=1,
            text_size=4.0,
            text_font='Aerorelix Stencil',
            name_formatter=field_formatter,
            label_offset = (0,25),   # offset from field center
            label_anchor = 'center'
        ),
        # arrangement of grids 
        LevelSpec(
            parent="quadrant",
            child = 'grid',
            columns=2, rows=2, pitch_x=1000.0, pitch_y=1000.0,
            local_patterns = [ebl_global_mark, mla_global_mark],
            render_labels=True,
            wrap_children=True,
            label_offset=(0, 440.0), 
            text_layer=1,
            text_size=20.0,
            text_font='Aerorelix Stencil', 
            name_formatter=lambda c, r: GRID_MAPPING[r][c],
        )
    ],
    global_patterns=[] # and global level patterns
)
# generator = FiducialLayout(spec)
# lib = generator.generate()
# lib.write_gds("test_fiducial_layout.gds")

# print(f"Generated layout with {len(lib.cells)} cells.")