import oersted
from oersted import Mesh, transient_solve, SolverSettings, CyclicSymmetry
import numpy as np
from numpy import float64, pi
from numpy.typing import NDArray
from time import perf_counter
import matplotlib.pyplot as plt

settings = SolverSettings(
    method="octree", theta=0.5, transient_method="octree", verbose=True
)
cyclic = CyclicSymmetry(n_sectors=8, low_angle_rad=-pi / 8, high_angle_rad=pi / 8)

# Time properties
nt = 50
t_end = 0.015  # (s)
t_ramp = 0.010  # (s)
time = np.linspace(0, t_end, nt)
scale = np.maximum(1.0 - time / t_ramp, 0.0)

# Make a ring coil
ring_current = 1e6
major_radius = 0.10
b = 0.005
h = 0.005
ring_jmag = ring_current / (b * h)
ring, ring_jdensity = oersted.testing.make_ring(
    major_radius, 0.0, b, h, b, jmag=ring_jmag
)


def compute_external_fields(
    mesh: Mesh,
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

    return (a_unit, a_ext, b_ext)


mesh_sizes = [5e-3, 4e-3]  # , 3e-3, 2e-3]
elem_counts = []
solve_times = []


for mesh_size in mesh_sizes:
    mesh = oersted.Mesh.from_step("tests/data/torus-45deg.step", mesh_size, n_sectors=8)
    (a_unit, a_ext, b_ext) = compute_external_fields(mesh)

    start = perf_counter()
    results = transient_solve(
        mesh, [0.5e-7], [0], nt, t_end, a_ext, b_ext, settings, cyclic
    )
    end = perf_counter()
    solve_times.append(end - start)
    elem_counts.append(mesh.num_elems)

fig, ax = plt.subplots()
ax.plot(elem_counts, solve_times)
ax.set_xlabel("Element Count")
ax.set_ylabel("Total Solve Time [s]")
ax.set_title(
    "oersted Transient Solver Benchmarks\nTorus Eddy Current Decay, 45deg Cyclic"
)
plt.show()
