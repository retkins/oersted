"""Low frequency time domain (transient) eddy current solver interface for oersted"""

from .solver import DEFAULT_SETTINGS

from .mesh import Mesh
from numpy import float64
from numpy.typing import NDArray
from ._oersted import transient_solve as _transient_solve
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class CyclicSymmetry:
    n_sectors: int
    low_angle_rad: float
    high_angle_rad: float
    atol_distance: float = 1e-9
    atol_angle_rad: float = 1e-9


class TransientResults:
    time: NDArray[float64]
    j: NDArray[float64]
    a: NDArray[float64]
    b: NDArray[float64]

    def __init__(self, time, j, a, b):
        self.time = time
        self.j = j
        self.a = a
        self.b = b


def transient_solve(
    mesh: Mesh,
    rho_values: list[float],
    rho_indices: list[int],
    nt: int,
    tmax: float,
    a_ext: NDArray[float64],
    b_ext: NDArray[float64],
    settings=DEFAULT_SETTINGS,
    cyclic: CyclicSymmetry | None = None,
) -> TransientResults:
    """Solve a low-frequency (time-domain) eddy current problem"""

    assert nt > 1 and tmax > 0.0
    assert len(rho_values) == len(rho_indices)
    assert b_ext.ndim == 3 and a_ext.ndim == 3
    assert b_ext.shape[2] == 3 and a_ext.shape == b_ext.shape
    assert a_ext.shape == (nt, mesh.num_elems, 3)

    octree_element_integration = settings.integration == "element"
    if cyclic is None:
        cyclic = CyclicSymmetry(
            n_sectors=1,
            low_angle_rad=0.0,
            high_angle_rad=0.0,
            atol_distance=1e-9,
            atol_angle_rad=1e-9,
        )

    (time, j, a, b) = _transient_solve(
        mesh.nodes,
        mesh.connectivity,
        rho_values,
        rho_indices,
        nt,
        tmax,
        a_ext,
        b_ext,
        settings.transient_method,
        settings.rtol,
        settings.theta,
        settings.expansion_order(),
        settings.max_leaf_size,
        octree_element_integration,
        settings.batch_size,
        settings.n_threads,
        settings.verbose,
        cyclic.n_sectors,
        cyclic.low_angle_rad,
        cyclic.high_angle_rad,
        cyclic.atol_distance,
        cyclic.atol_angle_rad,
    )

    return TransientResults(time, j, a, b)
