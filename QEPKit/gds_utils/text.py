import gdstk
import numpy as np
import string
from pathlib import Path
from matplotlib.textpath import TextPath
from matplotlib import font_manager as fm

STANDARD_FONT_SIZE = 50
REF_STRING = string.ascii_uppercase[0:9]+'1234567890'

# dict to map convenient font names to 
font_map = {}


def text_to_polygons(
    text,
    font = 'Aerorelix Stencil',
    scale = 1.0,
    position = (0, 0),
    layer = 0,
    datatype = 0,
    alignment = 'center' #'lower_left', 'upper_right, ...'
):
    font_prop = fm.FontProperties(family=font, size=STANDARD_FONT_SIZE)
    # found that this combo enabled <=3um tall text
    tolerance = 0.01#np.min([0.01, height_um*0.01])
    precision = 1e-3#height_um*1e-3
    path = TextPath(xy=position, s=text, size=STANDARD_FONT_SIZE, prop=font_prop)
    polys = []
    xmax = position[0]
    for points, code in path.iter_segments(simplify=False, snap=False):
        points = np.array(points)*scale
        if code == path.MOVETO:
            c = gdstk.Curve(points, tolerance=tolerance)
        elif code == path.LINETO:
            c.segment(points.reshape(points.size // 2, 2))
        elif code == path.CURVE3:
            c.quadratic(points.reshape(points.size // 2, 2))
        elif code == path.CURVE4:
            c.cubic(points.reshape(points.size // 2, 2))
        elif code == path.CLOSEPOLY:
            pts = c.points()
            if pts.size > 0:
                poly = gdstk.Polygon(pts, layer=layer, datatype=datatype)
                if pts[:, 0].min() < xmax:
                    i = len(polys) - 1
                    while i >= 0:
                        if polys[i].contain_any(*poly.points):
                            if poly.area() < 1e-6:
                                continue
                            p = polys.pop(i)
                            poly = gdstk.boolean(p, poly, "xor", precision)[0]
                            break
                        elif poly.contain_any(*polys[i].points):
                            p = polys.pop(i)
                            poly = gdstk.boolean(p, poly, "xor", precision)[0]
                        i -= 1
                xmax = max(xmax, poly.points[:, 0].max())
                polys.append(poly)

    # text alignment
    all_points = np.vstack([p.points for p in polys])
    bbox = ((all_points[:,0].min(), all_points[:,1].min()),
            (all_points[:,0].max(), all_points[:,1].max()))
    ref_point = get_bbox_ref_point(bbox, origin_ref=alignment)
    translation = np.array(position) - ref_point
    for p in polys:
        p.translate(*translation)
    return polys


def get_font_scale(font, height_um=5.0, ref_str=REF_STRING, size=STANDARD_FONT_SIZE):
    """ calculates a standarized scale factor from mpl units to um """
    font_prop = fm.FontProperties(family=font, size=size)
    path = TextPath(xy=(0,0), s=ref_str, size=STANDARD_FONT_SIZE, prop=font_prop)
    bbox = path.get_extents()
    current_height = bbox.height
    scale = height_um/current_height
    return scale


def get_bbox_ref_point(bbox, origin_ref="lower_left"):
    """Helper to align text"""
    (xmin, ymin), (xmax, ymax) = bbox
    xmid = (xmin + xmax) / 2
    ymid = (ymin + ymax) / 2
    mapping = {
        "lower_left": np.array([xmin, ymin]),
        "lower_center": np.array([xmid, ymin]),
        "lower_right": np.array([xmax, ymin]),
        "center_left": np.array([xmin, ymid]),
        "center": np.array([xmid, ymid]),
        "center_right": np.array([xmax, ymid]),
        "upper_left": np.array([xmin, ymax]),
        "upper_center": np.array([xmid, ymax]),
        "upper_right": np.array([xmax, ymax]),
    }
    if origin_ref not in mapping:
        raise ValueError(f"Unknown origin_ref '{origin_ref}'")
    return mapping[origin_ref]


def get_cell_scale(cell, target_height):
    (_, ymin), (_, ymax) = cell.bounding_box()
    scale = target_height/np.abs(ymax-ymin)
    return scale


def load_fonts(font_dir):
    """
    Adds fonts provided in font_dir to matplotlib cache to reference by name
    Only adds fonts that don't already exist in the mpl cache
    """
    font_dir = Path(font_dir)
    font_paths = [name for name in font_dir.iterdir() if name.suffix.lower() in ['.ttf']]
    existing_fonts = set(fm.findSystemFonts())
    for font in font_paths:
        if str(font.resolve()) not in existing_fonts:
            fm.fontManager.addfont(str(font))
    fm._get_fontconfig_fonts()