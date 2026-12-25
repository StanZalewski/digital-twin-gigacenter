"""Find out from the measurements how much the racks warm each other's inlet air."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

BLOCK_S = 600          # s, means over 10 min have almost no sensor noise
MAX_REPEATED = 0.95    # -, limit for the correlation of two blocks, keeps the error finite
SPIKE_READINGS = 3     # samples, the median of 3 readings removes a single wild one


@dataclass(frozen=True)
class Coupling:
    """Inlet of rack i = supply air + offset[i] + sum over j of matrix[i, j] * rise of rack j.

    The rise of a rack is its return air temperature minus the supply air temperature.
    """

    rack_ids: np.ndarray
    matrix: np.ndarray        # -, share of the rise of rack j that comes back to rack i
    matrix_error: np.ndarray  # -, standard deviation of every share
    offset: np.ndarray        # degC, constant difference between the two air sensors


def calibrate_coupling(measurements: pd.DataFrame) -> Coupling:
    """Fit the inlet air of every rack with least squares.

    The fit does not assume who stands next to whom. The racks need different load profiles:
    when they all warm up at the same time, nobody can tell whose heat it is and
    matrix_error is large.

    Raises:
        ValueError: If there are fewer blocks of data than unknown values.
    """
    block = (measurements["time_s"] // BLOCK_S).rename("block")
    signals = ["temp_supply_meas", "temp_return_meas", "temp_inlet_meas"]
    means = measurements.groupby([block, "rack_id"])[signals].mean().unstack().dropna()
    supply = means["temp_supply_meas"].to_numpy()
    rise = means["temp_return_meas"].to_numpy() - supply
    inlet_rise = means["temp_inlet_meas"].to_numpy() - supply

    design = np.column_stack([rise, np.ones(len(rise))])  # the last column gives the offset
    n_blocks, n_unknown = design.shape
    if n_blocks <= n_unknown:
        raise ValueError(f"Need more than {n_unknown} complete blocks of {BLOCK_S} s")
    covariance = np.linalg.inv(design.T @ design + 1e-9 * np.eye(n_unknown))  # never singular
    solution = covariance @ design.T @ inlet_rise  # one column per rack
    residual = inlet_rise - design @ solution
    residual_var = (residual**2).sum(axis=0) / (n_blocks - n_unknown)
    # A slow disturbance lasts for many blocks, so there are fewer independent blocks
    repeated = (residual[1:] * residual[:-1]).sum(axis=0) / (residual**2).sum(axis=0)
    repeated = np.clip(repeated, 0, MAX_REPEATED)
    residual_var *= (1 + repeated) / (1 - repeated)
    error = np.sqrt(np.outer(np.diag(covariance), residual_var))
    return Coupling(
        rack_ids=means["temp_return_meas"].columns.to_numpy(),
        matrix=solution[:-1].T,
        matrix_error=error[:-1].T,
        offset=solution[-1],
    )


def calculate_inlet(measurements: pd.DataFrame, coupling: Coupling) -> pd.Series:
    """Inlet air of every row calculated without the inlet sensor, NaN without supply reading."""
    table = measurements.pivot(index="time_s", columns="rack_id")
    supply = table["temp_supply_meas"][coupling.rack_ids]
    temp_return = table["temp_return_meas"][coupling.rack_ids]
    temp_return = temp_return.rolling(SPIKE_READINGS, min_periods=1).median().ffill()
    # Only rows with a supply reading, because multiplying NaN gives warnings on some computers
    is_known = (supply.notna() & temp_return.notna()).all(axis=1).to_numpy()
    rise = (temp_return - supply).to_numpy()
    inlet = np.full(rise.shape, np.nan)
    inlet[is_known] = rise[is_known] @ coupling.matrix.T
    inlet = supply + coupling.offset + inlet

    rows = inlet.index.get_indexer(measurements["time_s"])
    columns = inlet.columns.get_indexer(measurements["rack_id"])
    return pd.Series(inlet.to_numpy()[rows, columns], index=measurements.index)
