import pandas as pd
import numpy as np
from QEPKit.gds_utils.utils import cell_area



def assign_devices_custom(df: pd.DataFrame, rule: callable) -> pd.Series:
    """
    Assign device types using a user-defined function.
    Parameters
    ----------
    rule : callable
        Function that accepts the DataFrame and returns a pd.Series of device_type.
    """
    assigned = rule(df)
    if not isinstance(assigned, pd.Series) or len(assigned) != len(df):
        raise ValueError("Rule must return a pandas Series of same length as df")
    return assigned

def assign_devices_round_robin(df, footprint_cells):
    n_types = len(footprint_cells)
    names = [c.name for c in footprint_cells.values()]
    assigned = [names[i % n_types] for i in range(len(df))]
    return pd.Series(assigned, index=df.index)

def assign_devices_randomly(df, footprint_cells):
    assigned = np.random.choice(list(footprint_cells.keys()), size=len(df))
    return pd.Series(assigned, index=df.index)

def assign_devices_largest(df, footprint_cells, tol=0.1, randomize=False):
    """
    Assigns largest footprints to available dots. For similarly sized devices,
    assigns together in a round-robin by default or randomly if randomize=True
    """
    if not footprint_cells:
        return pd.Series(index=df.index)
    # get areas of devices that aren't yet assigned
    areas = {name:cell_area(cell) for name,cell in footprint_cells.items()}
    largest = max(areas.values())
    top_group = [name for name, a in areas.items() if abs(a-largest)/largest <= tol]
    if randomize:
        # shuffle for some variability between runs
        np.random.shuffle(top_group)
    else:
        # sort for reproducibility
        top_group = sorted(top_group)#, key=lambda x: (x[0], x[1]))
    # evenly distribute similarly sized devices to unassigned dots
    device_cycle = np.resize(top_group, len(df))
    assigned = pd.Series(device_cycle, index=df.index)
    return assigned
