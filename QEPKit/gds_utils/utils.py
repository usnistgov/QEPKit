import numpy as np
import gdstk


def cell_area(cell: gdstk.Cell) -> float:
    # bounding_box() returns ((xmin, ymin), (xmax, ymax))
    (xmin, ymin), (xmax, ymax) = cell.bounding_box()
    if xmin is None:  # cell is empty
        return 0.0
    width = xmax - xmin
    height = ymax - ymin
    return width * height

