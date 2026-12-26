"""Python bindings for Coils"""

from __future__ import annotations
from collections.abc import Sequence

from .materials import MU0

from numpy import float64, ascontiguousarray
from numpy.typing import NDArray

from ._oersted import coilset_fields, coilset_forces
from ._validation import check_shape, check_shape_nxm


class Coil:
    """An axisymmetric current-carrying coil with rectangular cross-section,
    oriented along the z-axis"""

    def __init__(
        self,
        r_center: float,
        z_center: float,
        width: float,
        height: float,
        gl_order: int = 8,
    ):
        if not (width > 0.0):
            raise ValueError(f"Width must be greater than 0.0, got {width}")
        if not (height > 0.0):
            raise ValueError(f"Height must be greater than 0.0, got {height}")

        if not (gl_order > 1):
            raise ValueError(
                f"GL quadrature order must be greater than 1, got {gl_order}"
            )

        self.r_center: float = r_center
        self.z_center: float = z_center
        self.width: float = width
        self.height: float = height
        self.gl_order: int = gl_order

    def to_coilset(self) -> CoilSet:
        """Promote to a CoilSet"""
        return CoilSet(
            [self.r_center],
            [self.z_center],
            [self.width],
            [self.height],
            gl_order=self.gl_order,
        )

    def a_field(
        self, current: float, targets: NDArray[float64], n_threads: int = 0
    ) -> NDArray[float64]:
        """Compute the magnetic vector potential at a series of target points, given
        the total current (amp-turns) in the coil.

        Returns:
            (T-m) (N,3) array of vector potential (Ax, Ay, Az) at each target point
        """

        return self.to_coilset().a_field([current], targets, n_threads=n_threads)

    def h_field(
        self, current: float, targets: NDArray[float64], n_threads: int = 0
    ) -> NDArray[float64]:
        """Compute the magnetic field strength at a series of target points, given
        the total current (amp-turns) in the coil.

        Returns:
            (A/m) (N,3) array of magnetic field strength (Hx, Hy, Hz) at each target
        """

        return self.to_coilset().h_field([current], targets, n_threads=n_threads)

    def b_field(
        self, current: float, targets: NDArray[float64], n_threads: int = 0
    ) -> NDArray[float64]:
        """Compute the magnetic flux density at a series of target points, given
        the total current (amp-turns) in the coil. This function assumes that the target
        is a non-magnetic material (mu_r = 1).

        Returns:
            (T) (N,3) array of magnetic flux density (Bx, By, Bz) at each target point
        """

        return MU0 * self.h_field(current, targets, n_threads=n_threads)


class CoilSet:
    """A sequence of Coils"""

    def __init__(
        self,
        r_centers: Sequence[float] | NDArray[float64],
        z_centers: Sequence[float] | NDArray[float64],
        widths: Sequence[float] | NDArray[float64],
        heights: Sequence[float] | NDArray[float64],
        gl_order: int = 8,
    ):
        r_centers = ascontiguousarray(r_centers, dtype=float64)
        z_centers = ascontiguousarray(z_centers, dtype=float64)
        widths = ascontiguousarray(widths, dtype=float64)
        heights = ascontiguousarray(heights, dtype=float64)

        shape: tuple[int, ...] = r_centers.shape
        for arr, name in zip(
            [r_centers, z_centers, widths, heights],
            ["r_centers", "z_centers", "widths", "heights"],
            strict=True,
        ):
            check_shape(arr, name, 1, shape)

        # Data validation checks
        for w in widths:
            if not (w > 0.0):
                raise ValueError(f"Width of Coil in CoilSet must be > 0; got: {w}")

        for h in heights:
            if not (h > 0.0):
                raise ValueError(f"Height of Coil in CoilSet must be > 0; got: {h}")

        if not (gl_order > 1):
            raise ValueError(
                f"GL quadrature order must be greater than 1, got {gl_order}"
            )

        self.r_centers: NDArray[float64] = r_centers
        self.z_centers: NDArray[float64] = z_centers
        self.widths: NDArray[float64] = widths
        self.heights: NDArray[float64] = heights
        self.gl_order: int = gl_order

    @classmethod
    def from_coils(cls, coils: list[Coil], gl_order: int = 8) -> CoilSet:
        """Create a `CoilSet` from a sequence of `Coil` objects"""

        return cls(
            [c.r_center for c in coils],
            [c.z_center for c in coils],
            [c.width for c in coils],
            [c.height for c in coils],
            gl_order=gl_order,
        )

    def num_coils(self) -> int:
        """Return the number of coils in the coil set"""
        return len(self.r_centers)

    def a_field(
        self,
        currents: Sequence[float] | NDArray[float64],
        targets: NDArray[float64],
        n_threads: int = 0,
    ) -> NDArray[float64]:
        """Compute the magnetic vector potential at a series of target points, given
        the total current (amp-turns) in each coil.

        Returns:
            (T-m) (N,3) array of vector potential (Ax, Ay, Az) at each target point
        """

        currents = ascontiguousarray(currents, dtype=float64)
        n: int = self.num_coils()
        check_shape(currents, "currents", 1, (n,))
        check_shape_nxm(targets, "targets", 3 )

        return coilset_fields(
            self.r_centers,
            self.z_centers,
            self.widths,
            self.heights,
            currents,
            targets,
            "a",
            self.gl_order,
            n_threads,
        )

    def h_field(
        self,
        currents: Sequence[float] | NDArray[float64],
        targets: NDArray[float64],
        n_threads: int = 0,
    ) -> NDArray[float64]:
        """Compute the magnetic field strength at a series of target points, given
        the total current (amp-turns) in each coil.

        Returns:
            (A/m) (N,3) array of magnetic field strength (Hx, Hy, Hz) at each target
        """

        currents = ascontiguousarray(currents, dtype=float64)
        n: int = self.num_coils()
        check_shape(currents, "currents", 1, (n,))
        check_shape_nxm(targets, "targets", 3 )

        return coilset_fields(
            self.r_centers,
            self.z_centers,
            self.widths,
            self.heights,
            currents,
            targets,
            "h",
            self.gl_order,
            n_threads,
        )

    def b_field(
        self,
        currents: Sequence[float] | NDArray[float64],
        targets: NDArray[float64],
        n_threads: int = 0,
    ) -> NDArray[float64]:
        """Compute the magnetic flux density at a series of target points, given
        the total current (amp-turns) in each coil. This function assumes that
        the target is a non-magnetic material (mu_r = 1).

        Returns:
            (T) (N,3) array of magnetic flux density (Bx, By, Bz) at each target point
        """

        check_shape_nxm(targets, "targets", 3 )
        return MU0 * self.h_field(currents, targets, n_threads=n_threads)

    def forces(self, currents: Sequence[float] | NDArray[float64]) -> NDArray[float64]:
        """Compute the R,Z total forces acting on each coil in the set.

        Returns:
            (N) (num_coils, 2) Total integrated radial and vertical force (Fr, Fz)
            acting on each coil
        """

        currents = ascontiguousarray(currents, dtype=float64)
        n: int = self.num_coils()
        check_shape(currents, "currents", 1, (n,))
        

        return coilset_forces(
            self.r_centers,
            self.z_centers,
            self.widths,
            self.heights,
            currents,
            self.gl_order,
        )
