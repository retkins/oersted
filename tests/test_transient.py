"""Compute the torque acting on a torus with a ring coil inside of it, when the
ring coil suddenly loses current and the resultant eddy currents in the torus interact
with a cross field.
"""

import oersted
from oersted import Mesh
import numpy as np
from numpy.typing import NDArray
from numpy import float64
import matplotlib.pyplot as plt
from time import perf_counter

# Constants
cross_field = np.array([1.0, 0.0, 0.0])  # (T)
MAX_ERR: float = 3e-2

# Time properties
nt = 50
t_end = 0.015  # (s)
t_ramp = 0.010  # (s)
time = np.linspace(0, t_end, nt)
scale = np.maximum(1.0 - time / t_ramp, 0.0)

# Make a torus
rho = 0.5e-7
major_radius = 0.10
minor_radius = 0.02
wall_thickness = 0.005
mesh_size = 0.012
torus = oersted.testing.make_torus(
    major_radius, minor_radius, wall_thickness, mesh_size
)

# Make a ring coil
ring_current = 1e6
b = 0.005
h = 0.005
ring_jmag = ring_current / (b * h)
ring, ring_jdensity = oersted.testing.make_ring(
    major_radius, 0.0, b, h, b, jmag=ring_jmag
)


def compute_external_fields(
    mesh: Mesh, make_plot: bool = False
) -> tuple[NDArray[float64], NDArray[float64], NDArray[float64]]:
    # Compute external fields acting on the torus (from the ring coil) over time
    a_ext = np.zeros((nt, mesh.num_elems, 3))
    b_ext = np.zeros((nt, mesh.num_elems, 3))

    # A and B fields at maximum coil current
    a_unit = oersted.a_field(ring, mesh.centroids, jdensity=ring_jdensity)
    b_unit = oersted.b_field(ring, mesh.centroids, jdensity=ring_jdensity)

    # Scale the fields to produce a simple linear decay over time
    a_ext = scale[:, None, None] * a_unit
    b_ext = scale[:, None, None] * b_unit

    if make_plot:
        fig, ax = plt.subplots()
        ax.plot(time, scale * ring_current)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Current (A)")
        ax.set_title("Total Current in Driving Coil")
        fig.savefig("docs/figs/driving-coil-current.svg")

    return (a_unit, a_ext, b_ext)


def compute_analytic_torque(mesh: Mesh, a_unit: NDArray[float64]) -> NDArray[float64]:
    """Compute semi-analytic solution by estimating mutual inductance and L/R properties
    # of the torus, using a thin-walled approximation good for R/a <= 5.0"""

    phi = np.atan2(torus.centroids[:, 1], torus.centroids[:, 0])
    a_phi = -a_unit[:, 0] * np.sin(phi) + a_unit[:, 1] * np.cos(phi)
    a_phi_avg = np.sum(a_phi * torus.volumes) / np.sum(torus.volumes)
    M = a_phi_avg * 2.0 * np.pi * major_radius / ring_current
    L_tw = (
        oersted.MU0 * major_radius * (np.log(8.0 * major_radius / minor_radius) - 2.0)
    )
    R_tw = (
        rho
        * (2.0 * np.pi * major_radius)
        / (2.0 * np.pi * minor_radius * wall_thickness)
    )
    tau = L_tw / R_tw
    emf = M * ring_current / t_ramp
    I_ss = emf / R_tw
    current = np.where(
        time <= t_ramp,
        I_ss * (1.0 - np.exp(-time / tau)),
        I_ss * (1.0 - np.exp(-t_ramp / tau)) * np.exp(-(time - t_ramp) / tau),
    )
    m_z = current * np.pi * major_radius**2
    torque = m_z * cross_field[0]

    # Make into Nx3
    return np.column_stack(
        (
            np.zeros(
                nt,
            ),
            torque,
            np.zeros((nt,)),
        )
    )


def rotate(
    centroids: NDArray[float64], jdensity: NDArray[float64], angle_rad: float
) -> tuple[NDArray[float64], NDArray[float64]]:
    """Rotate a mesh and current density vector map by a specified angle
    about the z-axis"""

    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rot_matrix = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return centroids @ rot_matrix.T, jdensity @ rot_matrix.T


def compute_dense_direct() -> tuple[float, NDArray[float64]]:
    """Compute torque acting on torus using dense direct solver"""

    a_unit, a_ext, b_ext = compute_external_fields(torus)

    # Solve
    settings = oersted.SolverSettings(transient_method="dense-direct", verbose=True)
    start = perf_counter()
    results = oersted.transient_solve(
        torus, [rho], [0], nt, t_end, a_ext, b_ext, settings=settings
    )
    elapsed = perf_counter() - start

    # Torque about centroid of torus, which is the origin
    # f = np.cross(results.j, cross_field) * torus.volumes[None, :, None]
    # torque = np.sum(np.cross(torus.centroids[None, :, :], f), axis=1)
    torque = oersted.results.torque(
        torus, results.j, cross_field * np.ones_like(results.j)
    )

    return elapsed, torque


def compute_dense_iterative() -> tuple[float, NDArray[float64]]:
    """Compute torque acting on torus using dense direct solver"""

    a_unit, a_ext, b_ext = compute_external_fields(torus)

    # Solve
    settings = oersted.SolverSettings(transient_method="dense-iterative", verbose=True)
    start = perf_counter()
    results = oersted.transient_solve(
        torus, [rho], [0], nt, t_end, a_ext, b_ext, settings=settings
    )
    elapsed = perf_counter() - start

    # Torque about centroid of torus, which is the origin
    torque = oersted.results.torque(
        torus, results.j, cross_field * np.ones_like(results.j)
    )

    return elapsed, torque


def compute_octree() -> tuple[float, NDArray[float64]]:
    """Compute torque acting on torus using octree solver"""

    a_unit, a_ext, b_ext = compute_external_fields(torus)

    # Solve
    settings = oersted.SolverSettings(transient_method="octree", verbose=True)
    start = perf_counter()
    results = oersted.transient_solve(
        torus, [rho], [0], nt, t_end, a_ext, b_ext, settings=settings
    )
    elapsed = perf_counter() - start

    # Torque about origin
    torque = oersted.results.torque(
        torus, results.j, cross_field * np.ones_like(results.j)
    )

    return elapsed, torque


def compute_octree_cyclic() -> tuple[float, NDArray[float64]]:

    n_sectors: int = 8
    mesh = Mesh.from_step("tests/data/torus-45deg.step", mesh_size, n_sectors)
    a_unit, a_ext, b_ext = compute_external_fields(mesh)
    settings = oersted.SolverSettings(transient_method="octree")
    cyclic = oersted.CyclicSymmetry(
        n_sectors=n_sectors, low_angle_rad=-np.pi / 8, high_angle_rad=np.pi / 8
    )

    start = perf_counter()
    results = oersted.transient_solve(
        mesh, [rho], [0], nt, t_end, a_ext, b_ext, settings, cyclic=cyclic
    )
    elapsed = perf_counter() - start

    torque = np.zeros((nt, 3))
    for s in range(0, n_sectors):
        angle_rad = s * 2 * np.pi / n_sectors
        centroids, j_density = rotate(mesh.centroids, results.j, angle_rad)
        f = np.cross(j_density, cross_field) * mesh.volumes[None, :, None]
        torque += np.sum(np.cross(centroids[None, :, :], f), axis=1)

    return elapsed, torque


# Compute torque acting on each
(a_unit, a_ext, b_ext) = compute_external_fields(torus)
torque_analytic = compute_analytic_torque(torus, a_unit)


def test_dense_direct():
    elapsed, torque_dense_direct = compute_dense_direct()
    err = oersted.testing.mean_verr(torque_analytic, torque_dense_direct)

    assert err < MAX_ERR


# def test_dense_iterative():
#     elapsed, torque_dense_iterative = compute_dense_iterative()
#     err = oersted.testing.mean_verr(torque_analytic, torque_dense_iterative)

#     assert err < MAX_ERR


def test_octree():
    elapsed, torque_octree = compute_octree()
    err = oersted.testing.mean_verr(torque_analytic, torque_octree)

    assert err < MAX_ERR


def test_octree_cyclic():
    elapsed, torque_octree = compute_octree_cyclic()
    err = oersted.testing.mean_verr(torque_analytic, torque_octree)

    assert err < MAX_ERR


def plot(
    torque_dense_direct: NDArray | None = None,
    torque_dense_iterative: NDArray | None = None,
    torque_octree: NDArray | None = None,
    torque_octree_cyclic: NDArray | None = None,
):
    fig, ax = plt.subplots()
    ax.plot(time, torque_analytic[:, 1], "r--", label="analytic")
    if torque_dense_direct is not None:
        ax.plot(time, torque_dense_direct[:, 1], label="dense-direct")
    if torque_dense_iterative is not None:
        ax.plot(time, torque_dense_iterative[:, 1], label="dense-iterative")
    if torque_octree is not None:
        ax.plot(time, torque_octree[:, 1], label="octree")
    if torque_octree_cyclic is not None:
        ax.plot(time, torque_octree_cyclic[:, 1], label="octree-cyclic")

    ax.legend()
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque on Torus (N*m)")
    ax.set_title("Torque on Torus During Transient Coil Event")
    fig.savefig("docs/figs/torus_torque.svg")
    plt.show()


if __name__ == "__main__":
    print(f"Number of elements in full model: {torus.num_elems}")
    elapsed_dense_direct, torque_dense_direct = compute_dense_direct()
    elapsed_octree, torque_octree = compute_octree()
    elapsed_octree_cyclic, torque_octree_cyclic = compute_octree_cyclic()
    plot(
        torque_dense_direct=torque_dense_direct,
        torque_octree=torque_octree,
        torque_octree_cyclic=torque_octree_cyclic,
    )
