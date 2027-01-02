//! Magnetic field calculations

use crate::{
    MU0,
    biotsavart::SourceVectors::{CurrentDensity, Magnetization},
    check_lengths, get_nthreads,
    math::elliptic::{cel, cel_dual},
    par_chunks,
    sources::{
        a_current_point, a_current_tet4, a_mag_point, a_mag_tet4, h_current_point, h_current_tet4,
        h_mag_point, h_mag_tet4,
    },
    types::{Vec3, index3},
};
use std::{f64::consts::PI, thread};

#[derive(Clone, Copy, Debug)]
pub enum IntegrationMethod {
    Element,
    Point,
}

pub enum SourceVectors<'a> {
    CurrentDensity(&'a [f64]),
    Magnetization(&'a [f64]),
}

#[derive(Clone, Copy)]
pub enum RequestedField {
    AField,
    HField,
}

// An evaluation kernel, which is the same over all combinations of requested output
// field, source vector type, and integration method
pub type Kernel =
    fn(&[Vec3; 4], &Vec3, (&[f64], &[f64], &[f64]), (&mut [f64], &mut [f64], &mut [f64]));

pub fn select_kernel(
    requested_field: RequestedField,
    src_vectors: &SourceVectors,
    method: IntegrationMethod,
) -> Kernel {
    match (requested_field, src_vectors, method) {
        (RequestedField::AField, SourceVectors::CurrentDensity(_), IntegrationMethod::Element) => {
            a_current_tet4
        }
        (RequestedField::AField, SourceVectors::CurrentDensity(_), IntegrationMethod::Point) => {
            a_current_point
        }
        (RequestedField::AField, SourceVectors::Magnetization(_), IntegrationMethod::Element) => {
            a_mag_tet4
        }
        (RequestedField::AField, SourceVectors::Magnetization(_), IntegrationMethod::Point) => {
            a_mag_point
        }
        (RequestedField::HField, SourceVectors::CurrentDensity(_), IntegrationMethod::Element) => {
            h_current_tet4
        }
        (RequestedField::HField, SourceVectors::CurrentDensity(_), IntegrationMethod::Point) => {
            h_current_point
        }
        (RequestedField::HField, SourceVectors::Magnetization(_), IntegrationMethod::Element) => {
            h_mag_tet4
        }
        (RequestedField::HField, SourceVectors::Magnetization(_), IntegrationMethod::Point) => {
            h_mag_point
        }
    }
}

/// Compute the requested output field at target points, using a 4-node tetrahedral
/// mesh as the source and the provided solution settings
///
/// This function is parallelized over target points. Responsibility for zeroing the
/// `out` arrays is on the caller.
pub fn calculate_fields(
    src_nodes: &[Vec3],
    src_connectivity: &[[u32; 4]],
    src_vectors: SourceVectors,
    requested_field: RequestedField,
    targets: (&[f64], &[f64], &[f64]),
    out: (&mut [f64], &mut [f64], &mut [f64]),
    method: IntegrationMethod,
    n_threads_requested: u32,
) {
    let kernel: Kernel = select_kernel(requested_field, &src_vectors, method);

    let vectors = match src_vectors {
        CurrentDensity(j) => j,
        Magnetization(m) => m,
    };

    let n_threads: usize = get_nthreads(n_threads_requested);
    let n_targets: usize = targets.0.len();
    let chunk_size: usize = n_targets.div_ceil(n_threads);

    let (x, y, z) = targets;
    let (fx, fy, fz) = out;

    let chunks = par_chunks(x, y, z, fx, fy, fz, chunk_size);

    thread::scope(|s| {
        for (xc, yc, zc, fxc, fyc, fzc) in chunks {
            s.spawn(move || {
                for (i, elem) in src_connectivity.iter().enumerate() {
                    let elem_nodes: [Vec3; 4] = [
                        src_nodes[elem[0] as usize],
                        src_nodes[elem[1] as usize],
                        src_nodes[elem[2] as usize],
                        src_nodes[elem[3] as usize],
                    ];

                    // Compute the effect of an individual element on all targets
                    kernel(
                        &elem_nodes,
                        &index3(vectors, i),
                        (xc, yc, zc),
                        (fxc, fyc, fzc),
                    );
                }
            });
        }
    });
}

/// Compute the magnetic vector potential at a collection of target points
///
/// # Args
/// * `src_nodes`: (m) x,y,z coordinates of all nodes in the source mesh
/// * `src_connectivity`: indices into `src_nodes` defining the nodes associated with
///   each element
/// * `src_vectors`: source vector, corresponding to the excitation at each element
/// * `targets`: (m) x,y,z coordinates of target points
/// * `out`: (T*m) magnetic vector potential at each target point
/// * `method`: choose either full element integration or point approximation
/// * `n_threads_requested`: set equal to 0 to use all available parallelism, or specify
///   a number of cpu cores to use
///
/// # Solver
/// This performs a "direct" O(N^2) integration of the effect of every source at every
/// target point. This function is parallelized over target points
///
/// # Note
/// This function accumulates into `out`. Responsibility for properly zeroing this
/// parameter is the caller's.
pub fn a_field(
    src_nodes: &[Vec3],
    src_connectivity: &[[u32; 4]],
    src_vectors: SourceVectors,
    targets: (&[f64], &[f64], &[f64]),
    out: (&mut [f64], &mut [f64], &mut [f64]),
    method: IntegrationMethod,
    n_threads_requested: u32,
) {
    calculate_fields(
        src_nodes,
        src_connectivity,
        src_vectors,
        RequestedField::AField,
        targets,
        out,
        method,
        n_threads_requested,
    );
}

/// Compute the magnetic field strength at a collection of target points
///
/// # Args
/// * `src_nodes`: (m) x,y,z coordinates of all nodes in the source mesh
/// * `src_connectivity`: indices into `src_nodes` defining the nodes associated with
///   each element
/// * `src_vectors`: source vector, corresponding to the excitation at each element
/// * `targets`: (m) x,y,z coordinates of target points
/// * `out`: (T/m) magnetic field strength at each target point
/// * `method`: choose either full element integration or point approximation
/// * `n_threads_requested`: set equal to 0 to use all available parallelism, or specify
///   a number of cpu cores to use
///
/// # Solver
/// This performs a "direct" O(N^2) integration of the effect of every source at every
/// target point. This function is parallelized over target points
///
/// # Note
/// This function accumulates into `out`. Responsibility for properly zeroing this
/// parameter is the caller's.
pub fn h_field(
    src_nodes: &[Vec3],
    src_connectivity: &[[u32; 4]],
    src_vectors: SourceVectors,
    targets: (&[f64], &[f64], &[f64]),
    out: (&mut [f64], &mut [f64], &mut [f64]),
    method: IntegrationMethod,
    n_threads_requested: u32,
) {
    calculate_fields(
        src_nodes,
        src_connectivity,
        src_vectors,
        RequestedField::HField,
        targets,
        out,
        method,
        n_threads_requested,
    );
}

// Compute the `alpha` parameter in Derby, Olbert (2010)
#[inline]
fn alpha(a: f64, rho: f64, z: f64) -> f64 {
    a / (z.powi(2) + (rho + a).powi(2)).sqrt()
}

// Compute the `beta` parameter in Derby, Olbert (2010)
#[inline]
fn beta(a: f64, rho: f64, z: f64) -> f64 {
    z / (z.powi(2) + (rho + a).powi(2)).sqrt()
}

// Modulus of the elliptic integral, `k` for Derby, Olbert (2010)
#[inline]
fn modulus(a: f64, rho: f64, z: f64) -> f64 {
    let z2 = z.powi(2);
    ((z2 + (a - rho).powi(2)) / (z2 + (a + rho).powi(2))).sqrt()
}

// Compute the Derby/Olbert terms that are common across both current sheet functions
// fn do_terms()

/// Compute the magnetic flux density generated by a current sheet at a series of
/// target points, using cylindrical coordinates
pub fn b_field_sheet(
    radius: f64,
    z_center: f64,
    height: f64,
    current: f64,
    targets: (&[f64], &[f64]),
    out: (&mut [f64], &mut [f64]),
) {
    let (r, z) = targets;
    let (br, bz) = out;
    let n = check_lengths!(r, z, br, bz);
    let agm_iters = 8;

    let a = radius;
    let b = 0.5 * height;

    // User supplies the total current in the sheet
    let unit_current = current / (2.0 * b);

    let b0 = (1.0 / PI) * MU0 * unit_current;

    for i in 0..n {
        let (rho, zi) = (r[i], z[i] - z_center);
        let (z_p, z_m) = (zi + b, zi - b);
        let (alpha_p, alpha_m) = (alpha(a, rho, z_p), alpha(a, rho, z_m));
        let (beta_p, beta_m) = (beta(a, rho, z_p), beta(a, rho, z_m));
        let gamma = (a - rho) / (a + rho);
        let (k_p, k_m) = (modulus(a, rho, z_p), modulus(a, rho, z_m));

        let (c_r_p, c_z_p) = cel_dual(k_p, gamma, agm_iters);
        let (c_r_m, c_z_m) = cel_dual(k_m, gamma, agm_iters);

        br[i] += b0 * (alpha_p * c_r_p - alpha_m * c_r_m);
        bz[i] += b0 * (a / (a + rho)) * (beta_p * c_z_p - beta_m * c_z_m);
    }
}

/// Compute the magnetic flux density generated by a current sheet at a series of
/// target points, using cylindrical coordinates
pub fn a_field_sheet(
    radius: f64,
    z_center: f64,
    height: f64,
    current: f64,
    targets: (&[f64], &[f64]),
    out: &mut [f64],
) {
    let (r, z) = targets;
    let a_phi = out;
    let n = check_lengths!(r, z, a_phi);

    let a = radius;
    let b = 0.5 * height;

    // User supplies the total current in the sheet
    let unit_current = current / (2.0 * b);

    let b0 = (1.0 / PI) * MU0 * unit_current;

    for i in 0..n {
        let (rho, zi) = (r[i], z[i] - z_center);
        let (z_p, z_m) = (zi + b, zi - b);
        let (beta_p, beta_m) = (beta(a, rho, z_p), beta(a, rho, z_m));
        let gamma = (a - rho) / (a + rho);
        let gamma2 = gamma.powi(2);
        let (k_p, k_m) = (modulus(a, rho, z_p), modulus(a, rho, z_m));

        let f_k_p = cel(k_p, 1.0, 0.0, 1.0, 1e-10, 100).0
            - gamma2 * cel(k_p, gamma2, 0.0, 1.0, 1e-10, 100).0;

        let f_k_m = cel(k_m, 1.0, 0.0, 1.0, 1e-10, 100).0
            - gamma2 * cel(k_m, gamma2, 0.0, 1.0, 1e-10, 100).0;
        a_phi[i] += b0 * a * (beta_p * f_k_p - beta_m * f_k_m);
    }
}
