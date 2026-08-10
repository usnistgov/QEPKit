# This one replicates Carol's layout, but in a hierarchical design

import string
# Add your custom text imports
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

# Load your fonts into matplotlib's cache (update the path as needed)
# load_fonts('./path_to_your_fonts_directory') 

def field_formatter(col: int, row: int) -> str:
    letters = list(string.ascii_uppercase)
    return f"{letters[col]}{row}"

# we define grid naming convention
GRID_MAPPING = [
    ["grid-1", "grid-2"],
    ["grid-4", "grid-3"]
]


field_fiducials = Pattern(
    name = 'field_fiducial',
    pattern_spec = DotArrayPatternSpec(
        layer=1, datatype=0,
        dot_diameter=1.0, rows=3, columns=3, pitch_x=2.5, pitch_y=2.5
    ),
    positions = [(0,0)] # this is local offset from field vertices! NOT absolute positions
)


# wf_box = SquarePatternSpec(layer=10, datatype=0, size=1000.0)
wf_box = WriteFieldSpec(layer=10, datatype=0, width=1000, height=1000, offset=(-2.5,2.5))


metal_calib_array = Pattern(
    name="metal_calibration_array",
    pattern_spec=DotArrayPatternSpec(
        layer=1, datatype=0, dot_diameter=1.0, rows=24, columns=24, pitch_x=2.5, pitch_y=2.5
    ),
    positions=[
        (-323.75, 440-18.75+2.5),
        (323.75+2.5, 440-18.75+2.5), 
        (323.75+2.5, -440+18.75-2.5*2),
        (-323.75, -440+18.75-2.5*2)
    ]  
)
etch_calib_array = Pattern(
    name="etch_calibration_array",
    pattern_spec=DotArrayPatternSpec(
        layer=2, datatype=0, dot_diameter=1.0, rows=24, columns=24, pitch_x=2.5, pitch_y=2.5
    ),
    positions=[
        (-100-2.5/2-9*2.5, 440-2.5/2-6*2.5),
        (100+2.5/2+10*2.5, 440-2.5/2-6*2.5),
        (100+2.5/2+10*2.5,-440+2.5/2+5*2.5),
        (-100-2.5/2-9*2.5, -440+2.5/2+5*2.5)
    ]  
)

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
    positions=[
        (-225, 425),
        (225,425),
        (225,-425),
        (-225,-425)
    ]  
)

ebl_local_mark = Pattern(
    name = 'ebl_local_mark',
    pattern_spec = EBLTargetPatternSpec(
        target = SquarePatternSpec(size=8, layer=1, datatype=0),
        arrow_width = 10,
        arrow_length = 20,
        arrow_head_width = 40,
        arrow_head_length = 10,
        gap = 30,
        num_arrows = 4
    ),
    positions = [
        (-440-12.5,440+12.5),
        (-440-12.5,-440-12.5+5),
        (440+12.5-5,440+12.5),
        (440+12.5-5,-440-12.5+5),
        (-440-12.5,2.5),
        (440+12.5-5,2.5),
        (-2.5,-440-12.5+5),
        (-2.5,440+12.5)
    ]
)

dx,dy= (2.5,2.5)
ebl_global_mark1 = Pattern(
    name = 'ebl_global_mark1',
    pattern_spec = EBLTargetPatternSpec(
        target = SquarePatternSpec(size=8, layer=1, datatype=0),
        arrow_width = 10,
        arrow_length = 50,
        arrow_head_width = 40,
        arrow_head_length = 10,
        gap = 50,
        num_arrows = 4
    ),
    positions = [(-1450-dx,1450+dy),(-1450-dx,-1450+dy),(1450-dx,1450+dy),(1450-dx,-1450+dy),(-1450-dx,dy),(1450-dx,dy),(-dx,-1450+dy),(-dx,1450+dy)]
)
ebl_global_mark2 = Pattern(
    name = 'ebl_global_mark2',
    pattern_spec = EBLTargetPatternSpec(
        target = SquarePatternSpec(size=8, layer=1, datatype=0),
        arrow_width = 10,
        arrow_length = 100,
        arrow_head_width = 40,
        arrow_head_length = 20,
        gap = 50,
        num_arrows = 4
    ),
    positions = [(-1850-dx,dy),(1850-dx,dy),(-dx,-1850+dy),(-dx,1850+dy)]
)

mla_global_mark = Pattern(
    name = 'mla_global_mark',
    pattern_spec = CrossPatternSpec(
        layer = 1,
        datatype = 0,
        length = 300,
        width = 5,
    ),
    positions = [(-1850-dx,700+dy),(-1850-dx,-700+dy),(-700-dx,-1850+dy),(700-dx,-1850+dy),(1850-dx,700+dy),(1850-dx,-700+dy)]
)

layout_spec_01 = LayoutSpec(
    levels=[
        # Level 0: The Grid 
        LevelSpec(
            parent='grid',
            child="field",
            columns=14, rows=14, pitch_x=50.0, pitch_y=50.0,
            corner_patterns=field_fiducials,  
            write_field=wf_box,           
            local_patterns=[
                metal_calib_array,
                etch_calib_array,
                overlay_array,
                ebl_local_mark,
            ],
            render_labels=True,                  
            wrap_children=False,
            text_layer=1,
            text_size=7,
            text_font='default',  # <--- Explicitly set your font here
            name_formatter=field_formatter,
            label_offset = (-13,25-4.5),
            label_anchor = 'bottom_left'
        ),
        # Level 1: The Quadrant
        LevelSpec(
            parent='quadrant',
            child="grid",
            columns=2, rows=2, pitch_x=1000.0, pitch_y=1000.0,
            local_patterns = [ebl_global_mark1, ebl_global_mark2, mla_global_mark],
            render_labels=False,
            wrap_children=True,
            label_offset=(0, 440.0), 
            text_layer=1,
            text_size=20.0,
            text_font='Aerorelix Stencil',             # <--- You can use a different font for the Quadrant headers!
            # name_formatter=lambda c, r: f"grid-{(r * 2) + c + 1}",
            name_formatter=lambda c, r: GRID_MAPPING[r][c],
        )
    ],
    global_patterns=[],
    global_offset = (2.5, -2.5)
)