import oersted
import numpy as np

gl_order = 8


def test_solenoid_axis():
    """Test solenoid fields on the axis"""

    # Solenoid dimensionss, from previous tests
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

    bz_analytical = np.zeros((n,))
    # Analytic solution
    for i, z in enumerate(z_vals):
        bz_analytical[i] = oersted.testing.bz_finite_length_solenoid(
            jmag, height, r_center, width, z
        )

    bz_coil = oersted.Coil(
        r_center, z_center, width, height, gl_order=gl_order
    ).b_field(current, targets)[:, 2]

    # plt.plot(z_vals, bz_analytical, label="Analytic")
    # plt.plot(z_vals, bz_coil, label="Coil")
    # plt.legend()
    # plt.show()

    assert np.max(np.abs(bz_coil - bz_analytical)) < 2e-4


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
    unit = np.random.rand(n)
    angle = np.random.rand(n)
    targets = np.zeros((n, 3))
    targets[:, 0] = (r_inner - buffer) * unit * np.cos(2 * np.pi * angle)
    targets[:, 1] = (r_inner - buffer) * unit * np.sin(2 * np.pi * angle)
    targets[:, 2] = height * unit - height / 2

    mesh, j_density = oersted.testing.make_ring(
        r_center, z_center, width, height, mesh_size, jmag
    )

    b_mesh = oersted.b_field(mesh, targets, jdensity=j_density)
    b_coil = oersted.Coil(r_center, z_center, width, height, gl_order=gl_order).b_field(
        current, targets
    )

    max_err = oersted.testing.max_verr(b_coil, b_mesh)
    assert max_err < 5e-4


if __name__ == "__main__":
    test_solenoid_axis()
    test_solenoid_vs_mesh()
