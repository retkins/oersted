import oersted
import numpy as np

# Solenoid dimensionss, from previous tests
r_center = 0.0375
z_center = 0.0
width = 0.001
height = 0.05
jmag = 1e10
current = jmag * width * height
gl_order = 8
MAX_ERR = 2e-4


def test_solenoid_axis():
    """Test solenoid fields on the axis"""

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

    assert np.max(np.abs(bz_coil - bz_analytical)) < MAX_ERR


if __name__ == "__main__":
    test_solenoid_axis()
