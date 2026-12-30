//! Transient (time-domain) eddy-current solver for oersted
//!
//! This solver assumes the following:
//! 1. The problem is discretized into a mesh consisting of 4-node tetrahedral elements.
//! 2. The DOF are phi (defined piecewise linear (P1 basis) on the nodes, and
//!    current density (J, A/m^2) defined piecewise constant (P0 basis) on the elements.
//! 3. phi is a lagrange multiplier that enforced div J = 0 (eliminates the cohomology problem).

mod bh;
mod common;
mod dense;

use crate::{OerstedError, mesh::Mesh};
pub use common::{CyclicOptions, TransientOptions, TransientSolver};
use ndarray::{Array1, Array3, ArrayView3};

pub fn solve(
    mesh: &Mesh,
    (rho_values, rho_indices): (&[f64], &[usize]),
    nt: usize,
    tmax: f64,
    a_ext: &ArrayView3<f64>,
    b_ext: &ArrayView3<f64>,
    options: TransientOptions,
) -> Result<(Array1<f64>, Array3<f64>, Array3<f64>, Array3<f64>), OerstedError> {
    // Validate input data
    if nt < 2 {
        return Err(OerstedError::invalid_input(format!(
            "more than 1 timepoint must be specified. Got: {}",
            nt
        )));
    }

    if tmax <= 0.0 {
        return Err(OerstedError::invalid_input(format!(
            "maximum time was not greater than 0. Got: {}",
            tmax
        )));
    }
    let mesh_shape = (nt, mesh.n_elems(), 3usize);
    for (&arr, name) in [a_ext, b_ext].iter().zip(["a_ext", "b_ext"]) {
        if arr.dim() != mesh_shape {
            return Err(OerstedError::invalid_input(format!(
                "shape mismatch for `{}`. expected: {:?}, got: {:?}",
                name,
                mesh_shape,
                arr.dim()
            )));
        }
    }

    match options.solver {
        TransientSolver::DenseDirect => dense::solve(
            mesh,
            (rho_values, rho_indices),
            nt,
            tmax,
            a_ext,
            b_ext,
            options,
        ),
        TransientSolver::DenseIterative => dense::solve(
            mesh,
            (rho_values, rho_indices),
            nt,
            tmax,
            a_ext,
            b_ext,
            options,
        ),
        TransientSolver::BH => bh::solve(
            mesh,
            (rho_values, rho_indices),
            nt,
            tmax,
            a_ext,
            b_ext,
            options,
        ),
    }
}
