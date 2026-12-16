from numpy.typing import NDArray
import oersted
import numpy as np

gl_order = 8
MAX_REL_ERR = 5e-3


def test_solenoid_axis():
    """Test solenoid fields on the axis"""

    # Solenoid dimensions, from previous tests
    r_center = 0.0375
    z_center = 0.0
    width = 0.001
    height = 0.05
    jmag = 1e10
    current = jmag * width * height

    n = 1000
    z_vals = np.linspace(-2 * height, 2 * height, n)
    targets = np.zeros((n, 3))
    targets[:, 2] = z_vals

    bz_analytical = np.zeros((n, 3))
    # Analytic solution
    for i, z in enumerate(z_vals):
        bz_analytical[i, 2] = oersted.testing.bz_finite_length_solenoid(
            jmag, height, r_center, width, z
        )

    bz_coil = oersted.Coil(
        r_center, z_center, width, height, gl_order=gl_order
    ).b_field(current, targets)

    # import matplotlib.pyplot as plt
    # plt.plot(z_vals, bz_analytical[:,2], label="Analytic")
    # plt.plot(z_vals, bz_coil[:,2], label="Coil")
    # plt.legend()
    # plt.show()

    max_err = np.abs(bz_coil - bz_analytical).max() / np.linalg.norm(
        bz_analytical, axis=1
    ).max(axis=0)
    assert max_err < MAX_REL_ERR


def test_solenoid_vs_mesh():
    """Test Coil vs mesh solenoid, with target points inside the bore"""

    # Discretization error of mesh starts to matter at smaller radii/element size ratios
    r_center = 0.2
    z_center = 0.0
    width = 0.05
    height = 0.05
    mesh_size = 0.01
    jmag = 1e8
    r_inner = r_center - width / 2
    buffer = 0.2 * r_inner
    current = jmag * width * height

    n = 10000
    rng = np.random.default_rng(0)
    r = rng.uniform(0.0, r_inner - buffer, n)
    theta = rng.uniform(0.0, 2 * np.pi, n)
    z = rng.uniform(-2 * height, 2 * height, n)
    targets = np.column_stack((r * np.cos(theta), r * np.sin(theta), z))

    mesh, j_density = oersted.testing.make_ring(
        r_center, z_center, width, height, mesh_size, jmag
    )

    b_mesh = oersted.b_field(mesh, targets, jdensity=j_density)
    b_coil = oersted.Coil(r_center, z_center, width, height, gl_order=gl_order).b_field(
        current, targets
    )

    max_err_bore = oersted.testing.max_verr(b_coil, b_mesh)

    b_mesh = oersted.b_field(mesh, mesh.centroids, jdensity=j_density)
    b_coil = oersted.Coil(r_center, z_center, width, height, gl_order=gl_order).b_field(
        current, mesh.centroids
    )

    max_err_mesh = np.abs(b_coil - b_mesh).max() / np.linalg.norm(b_mesh, axis=1).max(
        axis=0
    )

    assert max_err_bore < MAX_REL_ERR
    assert max_err_mesh < MAX_REL_ERR


def compute_total_coil_forces(
    mesh: oersted.Mesh, mask: NDArray[np.bool], forces: NDArray[np.float64]
):
    fvecs = forces[mask, :]
    fz = np.sum(fvecs[:, 2])

    fxy = np.sqrt(fvecs[:, 0] ** 2 + fvecs[:, 1] ** 2)
    theta = np.atan2(mesh.centroids[mask, 1], mesh.centroids[mask, 0])
    alpha = np.atan2(fvecs[:, 1], fvecs[:, 0]) - theta
    fr = np.sum(fxy * np.cos(alpha))
    return np.array([fr, fz])


def test_forces():
    """Test that the CoilSet force calculation provides the same results
    as a mesh solution"""

    jmag = 1e8
    r = 0.2
    d = 0.2
    height = 0.02
    width = 0.02
    current = jmag * (height * width)
    mesh_size = 0.01
    gl_order = 8

    mesh, jdensity = oersted.testing.make_helmholtz(
        "tests/data/ring.stp", mesh_size, jmag
    )
    coilset = oersted.CoilSet(
        [r, r], [d / 2, -d / 2], [width, width], [height, height], gl_order=gl_order
    )

    mask_upper = mesh.centroids[:, 2] > 0.0
    mask_lower = mesh.centroids[:, 2] < 0.0
    b_mesh = oersted.b_field(mesh, mesh.centroids, jdensity=jdensity)
    forces = oersted.results.lorentz_forces(mesh, jdensity, b_mesh)

    fmesh = np.vstack(
        (
            compute_total_coil_forces(mesh, mask_upper, forces),
            compute_total_coil_forces(mesh, mask_lower, forces),
        )
    )

    fcoils = coilset.forces([current, current])

    err = np.abs((fmesh - fcoils) / fcoils).max()

    # Error is limited by mesh sizes that are expensive in CI
    # At GL=8, the CoilSet converges to the answer immediately
    assert err < 1e-2


if __name__ == "__main__":
    test_solenoid_axis()
    test_solenoid_vs_mesh()
    test_forces()
