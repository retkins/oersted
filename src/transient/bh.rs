//! Transient solver using Barnes-Hut for inductance matrix acceleration
//!
//! This solver uses the preconditioned conjugate gradient method (PCG) on the
//! projected null space of G^T, a standard technique for solving saddle point
//! problems such as this. In essence, what this enables is:
//! 1. A SPD system, making PCG valid
//! 2. The usage of the most efficient solver (PCG)
//! 3. A smaller system (3*n_elems instead of 3*n_elems + n_nodes)
//!
//! While costing:
//! 1. A sparse Cholesky solve
//! 2. Significantly more complex setup and preconditioning

use crate::{
    MU0, OerstedError,
    biotsavart::RequestedField,
    check_lengths, get_nthreads,
    krylov::{KrylovResult, KrylovSolver, LinearOperator, PcgSolver, Workspace},
    mesh::Mesh,
    octree::{Octree, OctreeSettings, Source},
    sources::a_current_tet4,
    transient::common::{
        ProjectedOperator, ProjectedPreconditioner, Projector, TransientOptions, assemble_g,
        assemble_l, assemble_r, find_cyclic_nodes, find_pin_nodes,
    },
    types::{Vec3, split3, split3_mut, vec3_to_3vec},
};
use faer::diag::Diag;
use ndarray::{Array1, Array3, ArrayView3};
use std::{cell::RefCell, f64::consts::PI, thread};

/// Rotate a position vector around the z-axis by a specified angle
fn rotate(v: &Vec3, angle: f64) -> Vec3 {
    let r = v[0].hypot(v[1]);
    let phi = v[1].atan2(v[0]);
    Vec3([r * (phi + angle).cos(), r * (phi + angle).sin(), v[2]])
}

/// Increment an element's node counts by a specified value
fn increment_element(elem: &[u32; 4], n: usize) -> [u32; 4] {
    [
        elem[0] + n as u32,
        elem[1] + n as u32,
        elem[2] + n as u32,
        elem[3] + n as u32,
    ]
}

/// A Barnes-Hut (octree) operator for calculating portions of the dynamic system,
/// including the self-inductance diagonal (D) and the momentum block (A)
struct BhOperator<'a> {
    octree: RefCell<Octree>,
    n_sectors: usize,
    sector_angle: f64,
    sector_mesh: &'a Mesh,
    n_elems_in_sector: usize,
    jdensity: RefCell<Vec<f64>>,

    update_centers: RefCell<bool>,
    r: Diag<f64>,
    diag_a: Vec<f64>,
    dt: f64,
    targets: (Vec<f64>, Vec<f64>, Vec<f64>),
}

impl<'a> BhOperator<'a> {
    pub fn new(
        mesh: &'a Mesh,
        n_sectors: usize,
        settings: &OctreeSettings,
        r: &Diag<f64>,
        dt: f64,
    ) -> Result<Self, OerstedError> {
        let n_elems_in_sector = mesh.n_elems();
        let n_nodes_in_sector = mesh.n_nodes();
        let sector_angle = 2.0 * PI / n_sectors as f64;

        // Unit x-direction jdensity
        let mut jdensity: Vec<f64> = vec![0.0; 3 * n_sectors * mesh.n_elems()];
        for i in 0..jdensity.len() / 3 {
            jdensity[i] = 1.0;
        }

        let (nodes, connectivity) = if n_sectors > 1 {
            let mut nodes = vec![Vec3::default(); n_sectors * mesh.n_nodes()];
            let mut connectivity = vec![[0u32; 4]; n_sectors * mesh.n_elems()];

            // Copy target sector
            nodes[0..n_nodes_in_sector].copy_from_slice(&mesh.nodes);
            connectivity[0..n_elems_in_sector].copy_from_slice(&mesh.connectivity);

            // All other sectors require a rotation and a node renumbering
            for s in 1..n_sectors {
                for i in 0..n_nodes_in_sector {
                    nodes[s * n_nodes_in_sector + i] = rotate(&nodes[i], sector_angle * s as f64);
                }
                for j in 0..n_elems_in_sector {
                    connectivity[s * n_elems_in_sector + j] =
                        increment_element(&connectivity[j], s * n_nodes_in_sector);
                }
            }

            (nodes, connectivity)
        } else {
            (mesh.nodes.clone(), mesh.connectivity.clone())
        };

        // Targets in the explicitly modelled sector
        let targets = vec3_to_3vec(&mesh.centroids);

        Ok(Self {
            octree: RefCell::new(Octree::new(
                &nodes,
                &connectivity,
                Some(&jdensity),
                None,
                *settings,
            )?),
            n_sectors,
            sector_angle,
            sector_mesh: mesh,
            n_elems_in_sector,
            jdensity: RefCell::new(jdensity),
            update_centers: RefCell::new(false),
            r: r.clone(),
            diag_a: Self::build_diagonal(mesh, r, dt, n_sectors),
            dt,
            targets,
        })
    }

    // Update current density values by receiving jdensity for the sector under
    // consideration and then rotating it to all sectors
    fn load_j_density(&self, j_new: &[f64]) {
        assert_eq!(j_new.len(), 3 * self.n_elems_in_sector);
        let (jx, jy, jz) = split3(j_new);
        let n = self.n_elems_in_sector;

        let mut self_jdensity = self.jdensity.borrow_mut();
        let (self_jx, self_jy, self_jz) = split3_mut(self_jdensity.as_mut_slice());

        // Rotate current density vectors to image sectors
        for i in 0..n {
            self_jx[i] = jx[i];
            self_jy[i] = jy[i];
            self_jz[i] = jz[i];
            for s in 1..self.n_sectors {
                let k = s * self.n_elems_in_sector + i;
                let j_rotated = rotate(&Vec3([jx[i], jy[i], jz[i]]), self.sector_angle * s as f64);
                self_jx[k] = j_rotated[0];
                self_jy[k] = j_rotated[1];
                self_jz[k] = j_rotated[2];
            }
        }
        drop(self_jdensity);

        self.octree
            .borrow_mut()
            .update_jdensity(&self.jdensity.borrow(), self.update_centers.take());
    }

    // Compute self-coupling terms of the momentum diagonal and store in `sxy` and `sz`
    //
    // Note: this function uses all available parallelism
    fn self_coupling(mesh: &Mesh, n_sectors: usize, sxy: &mut [f64], sz: &mut [f64]) {
        let n_el: usize = check_lengths!(mesh.centroids, sxy, sz);
        let n_threads: usize = get_nthreads(0);

        // Angle enclosed by the sector
        let angle_sector = 2.0 * PI / n_sectors as f64;

        // Angle transformations for each sector (cos, sin)
        let (cs, sn): (Vec<f64>, Vec<f64>) = (0..n_sectors)
            .map(|s| {
                let a = s as f64 * angle_sector;
                (a.cos(), a.sin())
            })
            .unzip();

        // Chunk for parallel solve
        let chunk_size: usize = n_el.div_ceil(n_threads);
        let chunks = sxy.chunks_mut(chunk_size).zip(sz.chunks_mut(chunk_size));

        let (cs, sn) = (&cs, &sn);
        thread::scope(|sc| {
            for (ci, (sxy_c, sz_c)) in chunks.enumerate() {
                sc.spawn(move || {
                    // Per-thread buffers for targets and their fields
                    let (mut tx, mut ty, mut tz, mut ax, mut ay, mut az): (
                        Vec<f64>,
                        Vec<f64>,
                        Vec<f64>,
                        Vec<f64>,
                        Vec<f64>,
                        Vec<f64>,
                    ) = (
                        vec![0.0; n_sectors],
                        vec![0.0; n_sectors],
                        vec![0.0; n_sectors],
                        vec![0.0; n_sectors],
                        vec![0.0; n_sectors],
                        vec![0.0; n_sectors],
                    );

                    // Process each element in the chunk
                    // `k` is the index within the chunk, `e` is the index within the mesh
                    for (k, e) in (ci * chunk_size..).take(sxy_c.len()).enumerate() {
                        let c: Vec3 = mesh.centroids[e];

                        // Rotate the element through each sector and store
                        for s in 0..n_sectors {
                            tx[s] = cs[s] * c[0] + sn[s] * c[1];
                            ty[s] = -sn[s] * c[0] + cs[s] * c[1];
                            tz[s] = c[2];
                        }

                        ax.fill(0.0);
                        ay.fill(0.0);
                        az.fill(0.0);

                        // Compute the coupling of a given element against its rotated images
                        // by evaluating a unit source vector in the x-direction only
                        a_current_tet4(
                            &mesh.elem_nodes(e),
                            &Vec3([1.0, 0.0, 0.0]),
                            (&tx, &ty, &tz),
                            (&mut ax, &mut ay, &mut az),
                        );

                        // Coupling at the target element is the sum of all image sectors
                        sxy_c[k] = (0..n_sectors).map(|s| cs[s] * ax[s]).sum();
                        sz_c[k] = ax.iter().sum();
                    }
                });
            }
        });
    }

    /// Build the momentum diagonal
    /// D = diag(A) -> 3*Ne tall
    /// d[c*Ne+e] = M[e,e]/dt + R[e] (for non cyclic models)
    fn build_diagonal(mesh: &Mesh, r: &Diag<f64>, dt: f64, n_sectors: usize) -> Vec<f64> {
        let n_el: usize = mesh.n_elems();
        let mut d: Vec<f64> = vec![0.0; 3 * n_el];

        let (mut sxy, mut sz): (Vec<f64>, Vec<f64>) = (vec![0.0; n_el], vec![0.0; n_el]);
        Self::self_coupling(mesh, n_sectors, &mut sxy, &mut sz);

        for e in 0..n_el {
            let vol_div_dt = mesh.volumes[e] / dt;
            let dxy_e = r[e] + sxy[e] * vol_div_dt;
            d[e] = dxy_e;
            d[e + n_el] = dxy_e;
            d[e + 2 * n_el] = r[e] + sz[e] * vol_div_dt;
        }
        d
    }

    // Compute self-fields from current density
    fn self_fields(&self, j_density: &[f64], a_out: &mut [f64], h_out: &mut [f64]) {
        self.load_j_density(j_density);

        a_out.fill(0.0);
        h_out.fill(0.0);
        let (ax, ay, az) = split3_mut(a_out);
        let (hx, hy, hz) = split3_mut(h_out);

        let (tx, ty, tz) = &self.targets;
        self.octree.borrow().compute_fields(
            (tx, ty, tz),
            (ax, ay, az),
            RequestedField::AField,
            Source::CurrentDensity,
        );
        self.octree.borrow().compute_fields(
            (tx, ty, tz),
            (hx, hy, hz),
            RequestedField::HField,
            Source::CurrentDensity,
        );
    }
}

impl LinearOperator for BhOperator<'_> {
    // Compute A*J = (R + M/dt)*J
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        self.load_j_density(x);

        let (out_x, out_y, out_z) = split3_mut(out);

        // Compute M*J
        out_x.fill(0.0);
        out_y.fill(0.0);
        out_z.fill(0.0);
        self.octree.borrow_mut().compute_fields(
            (&self.targets.0, &self.targets.1, &self.targets.2),
            (out_x, out_y, out_z),
            RequestedField::AField,
            Source::CurrentDensity,
        );

        let inv_dt = 1.0 / self.dt;
        for c in 0..3 {
            for e in 0..self.n_elems_in_sector {
                let i = c * self.n_elems_in_sector + e;
                out[i] = out[i] * self.sector_mesh.volumes[e] * inv_dt + self.r[e] * x[i];
            }
        }
    }

    /// Computing the diagonal requires evaluating the self field of one element and all
    /// of its images around all of the sectors
    fn diagonal(&self, out: &mut [f64]) {
        out.copy_from_slice(&self.diag_a);
    }

    fn len(&self) -> usize {
        // Operator applies to dof = 3x n_elems in one sector
        3 * self.n_elems_in_sector
    }
}

pub fn solve(
    mesh: &Mesh,
    (rho_values, rho_indices): (&[f64], &[usize]),
    nt: usize,
    tmax: f64,
    a_ext: &ArrayView3<f64>,
    b_ext: &ArrayView3<f64>,
    options: TransientOptions,
) -> Result<(Array1<f64>, Array3<f64>, Array3<f64>, Array3<f64>), OerstedError> {
    let n_elem: usize = mesh.n_elems();

    // Treat a noncyclic model as one sector
    let n_sectors = match &options.cyclic {
        Some(c) => c.n_sectors,
        None => 1usize,
    };

    let dt: f64 = tmax / (nt - 1) as f64;

    // Allocate memory for the time steps and the results data
    // a and b are the TOTAL value at element centroids, including the external
    // sources. Overwriting the external source arrays would save memory, but it
    // may not be what the caller wants to do.
    let mut time: Array1<f64> = Array1::zeros(nt);
    let mut j: Array3<f64> = Array3::zeros((nt, n_elem, 3));
    let mut a: Array3<f64> = Array3::zeros((nt, n_elem, 3));
    let mut b: Array3<f64> = Array3::zeros((nt, n_elem, 3));

    // Compute cyclic ties if requested
    // If cyclic boundary conditions were requested, compute the matching node sets and
    // the reduced node DOF count. If not, just use the total number of nodes and the
    // original node indices for the map.
    let (node_map, n_reduced) = match &options.cyclic {
        Some(c) => find_cyclic_nodes(
            mesh,
            c.n_sectors,
            (c.low_angle, c.high_angle),
            (c.atol_distance, c.atol_angle),
            options.verbose,
        )?,
        None => ((0..mesh.n_nodes()).collect(), mesh.n_nodes()),
    };

    // Gauge pinning on the reduced node set
    let grounded: Vec<usize> = if options.cyclic.is_some() {
        let tied: Vec<[u32; 4]> = mesh
            .connectivity
            .iter()
            .map(|e| {
                [
                    node_map[e[0] as usize] as u32,
                    node_map[e[1] as usize] as u32,
                    node_map[e[2] as usize] as u32,
                    node_map[e[3] as usize] as u32,
                ]
            })
            .collect();
        find_pin_nodes(&tied, n_reduced, options.verbose)
    } else {
        // No reduced node set, just gauge pin on the original node set
        find_pin_nodes(&mesh.connectivity, mesh.n_nodes(), options.verbose)
    };

    // Setup

    let g: Vec<(usize, usize, f64)> = assemble_g(mesh, &node_map, n_reduced, &grounded);
    let r = assemble_r(mesh, rho_values, rho_indices)?;
    let m = BhOperator::new(mesh, n_sectors, &options.octree_settings, &r, dt)?;
    let mut d = vec![0.0; 3 * n_elem];
    m.diagonal(&mut d);
    let d_inv: Vec<f64> = d.iter().map(|x| 1.0 / x).collect();
    let l = assemble_l(&g, &d, n_elem, n_reduced, &grounded)?;
    let projector = Projector::new(&l, &g, &d_inv, n_elem, n_reduced)?;
    let n = 3 * n_elem;
    let operator = ProjectedOperator::new(&m, &projector, RefCell::new(vec![0.0; n]));
    let preconditioner = ProjectedPreconditioner::new(&projector, &d_inv);
    let pcg = PcgSolver {
        max_iterations: 1000,
        rtol: options.rtol,
        stagnation_window: 100,
    };

    // Allocate memory for the solve
    let mut ws = Workspace::new(n);
    let (mut f, mut j0, mut j_new, mut j_prev): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);

    let (mut a_self, mut h_self): (Vec<f64>, Vec<f64>) = (vec![0.0; n], vec![0.0; n]);

    // At time t = 0, eddy currents are zero and the fields are just the external fields
    for e in 0..n_elem {
        for c in 0..3 {
            a[[0, e, c]] = a_ext[[0, e, c]];
            b[[0, e, c]] = b_ext[[0, e, c]];
        }
    }

    // Time march
    for t in 1..nt {
        time[t] = t as f64 * dt;

        // f = A * J^k
        m.apply(&j_prev, &mut f);

        // f = M/dt * J^k - V * da/dt
        for c in 0..3 {
            for e in 0..n_elem {
                let i = c * n_elem + e;
                let dadt = (a_ext[[t, e, c]] - a_ext[[t - 1, e, c]]) / dt;
                f[i] -= r[e] * j_prev[i] + mesh.volumes[e] * dadt;
            }
        }

        projector.project_transpose(&mut f);
        j0.copy_from_slice(&j_prev);
        projector.project(&mut j0);

        match pcg.solve(&mut ws, &operator, &preconditioner, &j0, &f, &mut j_new) {
            KrylovResult::Converged(it, res) => {
                if options.verbose {
                    println!(
                        "solver converged at timestep: {}; residual: {:.6e}, iterations: {}",
                        t, res, it
                    );
                }
            }

            other => {
                if let Some(e) = other.as_err(t) {
                    return Err(e);
                }
            }
        }

        for c in 0..3 {
            for e in 0..n_elem {
                j[[t, e, c]] = j_new[c * n_elem + e];
            }
        }

        // Compute self fields and add to the total
        m.self_fields(&j_new, &mut a_self, &mut h_self);
        for c in 0..3 {
            for e in 0..n_elem {
                a[[t, e, c]] = a_ext[[t, e, c]] + a_self[e + c * n_elem];
                b[[t, e, c]] = b_ext[[t, e, c]] + MU0 * h_self[e + c * n_elem];
            }
        }

        std::mem::swap(&mut j_prev, &mut j_new);
    }

    Ok((time, j, a, b))
}
