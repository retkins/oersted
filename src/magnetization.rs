//! Magnetization calculations for oersted
//!
//! These differ from the standard direct/octree calculations in that they:
//! * Require a material defined for the targets
//! * In the present form, require a gradient calculation at the targets, which is simplified
//!   by only considering meshes as the targets
//! * Require iteration and therefore benefit from non-trivial solver techniques

use crate::{
    OerstedError,
    biotsavart::{IntegrationMethod, RequestedField, SourceVectors, calculate_fields},
    mesh::Mesh,
    octree::{Octree, OctreeSettings, Source},
    types::{split3, split3_mut, vec3_to_3vec},
};

/// Compute the magnetization of a finite element mesh, using a background field generated
/// by sources that are assumed to be independent of the magnetized mesh.
///
/// Currently, this function is only defined for linear magnetic materials
///
/// # Arguments
/// * `nodes`: (m) x,y,z coordinates of each node in the mesh
/// * `connectivity`: indices into `nodes` representing each node in the element
/// * `centroids`: (m) x,y,z coordinates of the centroid of each element in the mesh
/// * `chi`: magnetic susceptibility of the material
/// * `hext`: (A/m) external magnetic field acting on the mesh
/// * `solver`: select point/tet4 direct/octree integration
/// * `tol`: (A/m) convergence criteria
/// * `max_iterations`: number of iterations before exiting
/// * `alpha`: under-relaxation factor (smaller for more stability, larger for faster convergence)
///
/// # Returns
/// (H_total, M): total H and M fields acting on each element
///     H_total = H_external - H_demag
///     B = mu0 * (H_total + M)
pub fn magnetization_solve(
    mesh: &Mesh,
    chi: f64,
    h_ext: &[f64],
    m_out: &mut [f64],
    h_total_out: &mut [f64],
    method: IntegrationMethod,
    n_threads_requested: u32,
    atol: f64,
    max_iterations: u32,
    under_relaxation_factor: f64,
    octree_settings: Option<OctreeSettings>,
    verbose: bool,
) -> Result<(), OerstedError> {
    let n_el = mesh.n_elems();
    let (cx, cy, cz) = vec3_to_3vec(mesh.centroids());

    let mut octree: Option<Octree> = match octree_settings {
        Some(s) => Some(Octree::new(
            &mesh.nodes,
            &mesh.connectivity,
            None,
            Some(m_out),
            s,
        )?),
        None => None,
    };

    assert_eq!(m_out.len(), h_total_out.len());

    // initial guess: note that starting an initial guess of zeros causes the
    // octree solver to calculate extremely slowly
    for i in 0..m_out.len() {
        m_out[i] = h_ext[i] * chi;
    }

    let (hx, hy, hz) = split3_mut(h_total_out);
    let (hx_ext, hy_ext, hz_ext) = split3(h_ext);

    for it in 0..max_iterations {
        // Dispatch over solver method to compute the current iteration of the demag field
        if let Some(oc) = &mut octree {
            oc.update_magnetization(m_out, true);
            oc.compute_fields(
                (&cx, &cy, &cz),
                (hx, hy, hz),
                RequestedField::HField,
                Source::Magnetization,
            );
        } else {
            calculate_fields(
                &mesh.nodes,
                &mesh.connectivity,
                SourceVectors::Magnetization(m_out),
                RequestedField::HField,
                (&cx, &cy, &cz),
                (hx, hy, hz),
                method,
                n_threads_requested,
            );
        }

        let mut max_change: f64 = 0.0;
        let (mx, my, mz) = split3_mut(m_out);

        for i in 0..n_el {
            let mx_new: f64 = chi * (hx[i] + hx_ext[i]);
            let my_new: f64 = chi * (hy[i] + hy_ext[i]);
            let mz_new: f64 = chi * (hz[i] + hz_ext[i]);

            if !mx_new.is_finite() || !my_new.is_finite() || !mz_new.is_finite() {
                return Err(OerstedError::solver_failure(
                    "magnetization solver breakdown: value of m was not finite",
                ));
            }

            let mx_change: f64 = (mx[i] - mx_new).abs();
            let my_change: f64 = (my[i] - my_new).abs();
            let mz_change: f64 = (mz[i] - mz_new).abs();

            max_change = max_change.max(mx_change).max(my_change).max(mz_change);

            // Use under-relaxation to improve convergence for higher mu_r materials
            let alpha: f64 = under_relaxation_factor;
            let (mxi, myi, mzi) = (mx[i], my[i], mz[i]);
            mx[i] = alpha * mx_new + (1.0 - alpha) * mxi;
            my[i] = alpha * my_new + (1.0 - alpha) * myi;
            mz[i] = alpha * mz_new + (1.0 - alpha) * mzi;
        }

        if verbose {
            println!("Iteration: {}; max change: {:.3e}", it, max_change);
        }

        if max_change <= atol {
            break;
        } else if it < max_iterations - 1 {
            // zero the results vector between calls
            // Do not zero on the last iteration
            hx.fill(0.0);
            hy.fill(0.0);
            hz.fill(0.0);
        } else {
            return Err(OerstedError::solver_failure(format!(
                "magnetization solver failed to converge. residual: {:.6e}, iterations: {}",
                max_change, it
            )));
        }
    }

    // Return h = h_demag + h_ext
    for i in 0..n_el {
        hx[i] += hx_ext[i];
        hy[i] += hy_ext[i];
        hz[i] += hz_ext[i];
    }

    Ok(())
}
