//! Basic dense transient solver
//!
//! This solve forms a fully dense interaction matrix and therefore should only be used
//! for relatively small systems (<10k elements)

use faer::{
    Col, MatRef, Scale,
    diag::Diag,
    linalg::solvers::{PartialPivLu, Solve},
    mat::Mat,
};
use ndarray::{Array1, Array3};

use crate::{
    MU0, OerstedError,
    biotsavart::{IntegrationMethod, SourceVectors, a_field, h_field},
    krylov::{GmresSolver, KrylovResult, KrylovSolver, MatrixOperator, Preconditioner, Workspace},
    mesh::Mesh,
    transient::common::{
        TransientOptions, TransientSolver, Triplets, assemble_g, assemble_r, find_pin_nodes,
    },
    types::{Vec3, split3_mut, vec3_to_3vec},
};

struct KktJacobiPreconditioner<'a> {
    k: MatRef<'a, f64>,
    n_el: usize,
}

impl Preconditioner for KktJacobiPreconditioner<'_> {
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        for i in 0..(3 * self.n_el) {
            out[i] = x[i] / self.k[(i, i)];
        }
        // The lower block has 0's in it, so the traditional Jacobi preconditioner
        // would produce NaN's, so just put ones in these indices
        out[3 * self.n_el..self.len()].copy_from_slice(&x[3 * self.n_el..self.len()]);
    }
    fn len(&self) -> usize {
        self.k.nrows()
    }
}

/// Solve a transient problem
pub fn solve(
    mesh: &Mesh,
    (rho_values, rho_indices): (&[f64], &[usize]),
    nt: usize,
    tmax: f64,
    a_ext: &Array3<f64>,
    b_ext: &Array3<f64>,
    options: TransientOptions,
) -> Result<(Array1<f64>, Array3<f64>, Array3<f64>, Array3<f64>), OerstedError> {
    let ctx_err: &'static str = "dense transient solver";
    if options.cyclic.is_some() {
        return Err(OerstedError::InvalidInput {
            name: ctx_err,
            issue: "cyclic solves are not supported".to_string(),
        });
    }

    let n_elem: usize = mesh.n_elems();
    let size = 3 * n_elem + mesh.n_nodes();
    let vols = mesh.volumes();

    let dt: f64 = tmax / (nt - 1) as f64;

    // Allocate memory for the time steps and the results data
    // a and b are the TOTAL value at element centroids, including the external
    // sources. Overwriting the external source arrays would save memory, but it
    // may not be what the caller wants to do.
    let mut time: Array1<f64> = Array1::zeros(nt);
    let mut j: Array3<f64> = Array3::zeros((nt, n_elem, 3));
    let mut a: Array3<f64> = Array3::zeros((nt, n_elem, 3));
    let mut b: Array3<f64> = Array3::zeros((nt, n_elem, 3));

    // Assembly
    if options.verbose {
        println!("Assembling matrices");
    }

    let r = assemble_r(mesh, rho_values, rho_indices);
    let grounded: Vec<usize> = find_pin_nodes(&mesh.connectivity, mesh.n_nodes(), options.verbose);
    let node_map: Vec<usize> = (0..mesh.n_nodes()).collect();
    let g: Triplets = assemble_g(mesh, &node_map, mesh.n_nodes(), &grounded);
    let (m, _) = assemble_m(mesh);

    let k = assemble_kkt(mesh, &m, &g, &r, dt, &grounded);

    // Solution
    let mut lu: Option<PartialPivLu<f64>> = None;
    let n: usize = k.nrows();
    let gmres = GmresSolver {
        max_iterations: 1000,
        rtol: 1e-8,
        restarts: 100,
    };
    let mut ws: Workspace = Workspace::new(0);

    #[allow(non_snake_case)]
    let A: MatrixOperator = MatrixOperator { a: k.as_ref() };
    #[allow(non_snake_case)]
    let M = KktJacobiPreconditioner {
        k: k.as_ref(),
        n_el: n_elem,
    };

    match options.solver {
        TransientSolver::DenseDirect => {
            if options.verbose {
                println!("Factorizing KKT system");
            }
            lu = Some(k.partial_piv_lu());
        }
        TransientSolver::DenseIterative => {
            ws.reset(n, gmres.max_iterations);
        }
        _ => {
            return Err(OerstedError::InvalidInput {
                name: ctx_err,
                issue: "another solver was selected instead".to_string(),
            });
        }
    };

    // Buffers reused at every step: rhs, J^k, (M/dt)*J^k
    // These are stored component-major: i.e. all x's, all y's, then all z's
    let mut rhs = Col::<f64>::zeros(size);
    let mut j_prev = Mat::<f64>::zeros(n_elem, 3);
    let mut xprev = Col::<f64>::zeros(n);
    let (mut a_self, mut h_self): (Vec<f64>, Vec<f64>) =
        (vec![0.0; 3 * n_elem], vec![0.0; 3 * n_elem]);
    let (tx, ty, tz) = vec3_to_3vec(mesh.centroids());

    // TODO: refactor such that storing a separate vector here is unecessary (new
    // memory layout)
    let mut j_step: Vec<Vec3> = vec![Vec3::default(); n_elem];

    // Initial conditions at time = 0.0
    for e in 0..n_elem {
        for c in 0..3 {
            a[[0, e, c]] = a_ext[[0, e, c]];
            b[[0, e, c]] = b_ext[[0, e, c]];
        }
    }

    for t in 1..nt {
        time[t] = t as f64 * dt;
        if options.verbose {
            println!("Solving timestep {} of {}", t, nt);
        }

        // Compute the rhs of the system
        // Momentum block: (M/dt)*J^k - V_e * da_ext/dt
        let mj = m.as_ref() * j_prev.as_ref();

        for c in 0..3 {
            for e in 0..n_elem {
                let dadt = (a_ext[[t, e, c]] - a_ext[[t - 1, e, c]]) / dt;
                rhs[c * n_elem + e] = mj[(e, c)] / dt - vols[e] * dadt;
            }
        }

        // Solve the system
        let x = match options.solver {
            TransientSolver::DenseDirect => lu.as_ref().unwrap().solve(&rhs),
            TransientSolver::DenseIterative => {
                let mut x = vec![0.0; n];
                // TODO: change to projected PCG just like the barnes-hut solver
                let gmres_result: KrylovResult = gmres.solve(
                    &mut ws,
                    &A,
                    &M,
                    xprev.try_as_col_major().unwrap().as_slice(),
                    rhs.try_as_col_major().unwrap().as_slice(),
                    &mut x,
                );

                match gmres_result {
                    KrylovResult::Converged(..) | KrylovResult::ZeroRhs => {}
                    KrylovResult::DidNotConverge(it, residual) => {
                        return Err(OerstedError::ConvergenceFailure {
                            ctx: ctx_err,
                            it,
                            residual,
                        });
                    }
                    other => {
                        return Err(OerstedError::SolverError {
                            ctx: ctx_err,
                            message: format!("{}", other),
                        });
                    }
                }
                Col::from_fn(n, |i| x[i])
            }
            // TODO: handled above; return error
            _ => panic!("Error! Wrong solver selected."),
        };

        xprev.copy_from(&x);

        // Store J from this time step
        for c in 0..3 {
            for e in 0..n_elem {
                let j_kp1 = x[c * n_elem + e];
                j[[t, e, c]] = j_kp1;
                j_step[e][c] = j_kp1;
                j_prev[(e, c)] = j_kp1;
            }
        }

        // Compute self fields
        a_field(
            &mesh.nodes,
            &mesh.connectivity,
            SourceVectors::CurrentDensity(&j_step),
            (&tx, &ty, &tz),
            split3_mut(&mut a_self),
            IntegrationMethod::Element,
            options.octree_settings.n_threads_requested,
        );

        h_field(
            &mesh.nodes,
            &mesh.connectivity,
            SourceVectors::CurrentDensity(&j_step),
            (&tx, &ty, &tz),
            split3_mut(&mut h_self),
            IntegrationMethod::Element,
            options.octree_settings.n_threads_requested,
        );

        for c in 0..3 {
            for e in 0..n_elem {
                a[[t, e, c]] = a_self[c * n_elem + e] + a_ext[[t, e, c]];
                b[[t, e, c]] = MU0 * h_self[c * n_elem + e] + b_ext[[t, e, c]];
            }
        }

        a_self.fill(0.0);
        h_self.fill(0.0);
    }

    Ok((time, j, a, b))
}

// Assemble the inductance matrix M
//
// This matrix is fully dense, as each element couples to every other element
// Returns the symmetrized matrix M and the asymmetry value of the unsymmetrized M
fn assemble_m(mesh: &Mesh) -> (Mat<f64>, f64) {
    let n_el: usize = mesh.n_elems();
    let mut m = Mat::<f64>::zeros(n_el, n_el);

    // Allocate memory for the a-field vectors (unfortunately only ax is used), and
    // the target positions
    let (mut ax, mut ay, mut az) = (vec![0.0; n_el], vec![0.0; n_el], vec![0.0; n_el]);
    let (tx, ty, tz) = vec3_to_3vec(mesh.centroids());

    // For every element, compute the effect of that element at every other element,
    // using unity current density in x-direction. Only the value of ax is then used
    // in the matrix M
    for e in 0..mesh.n_elems() {
        let elem_nodes = mesh.elem_nodes(e);

        a_field(
            &elem_nodes,
            &[[0u32, 1u32, 2u32, 3u32]],
            SourceVectors::CurrentDensity(&[Vec3([1.0, 0.0, 0.0])]),
            (&tx, &ty, &tz),
            (&mut ax, &mut ay, &mut az),
            IntegrationMethod::Element,
            0,
        );
        for r in 0..n_el {
            m[(r, e)] = ax[r] * mesh.volumes()[r];
        }

        // Zero buffer to prevent accumulation between `a_field` calls
        ax.fill(0.0);
        ay.fill(0.0);
        az.fill(0.0);
    }

    // Compute asymmetry properties of M
    let asym: f64 = (&m - m.transpose()).norm_l2() / m.norm_l2();

    (0.5 * (&m + m.transpose()), asym)
}

// Assemble the KKT system as a dense square matrix
fn assemble_kkt(
    mesh: &Mesh,
    m: &Mat<f64>,
    g: &Triplets,
    r: &Diag<f64>,
    dt: f64,
    grounded: &[usize],
) -> Mat<f64> {
    let n_el: usize = mesh.n_elems();
    let size: usize = 3 * n_el + mesh.n_nodes();
    let mut k = Mat::<f64>::zeros(size, size);

    // Upper left: R + M/dt, but in 3x blocks since R and M are scalar
    let mut a = Scale(1.0 / dt) * m.as_ref();
    for e in 0..n_el {
        a[(e, e)] += r[e];
    }

    // Insert R + M/dt
    for comp in 0..3 {
        let start = comp * mesh.n_elems();
        let stride = mesh.n_elems();
        k.submatrix_mut(start, start, stride, stride).copy_from(&a);
    }

    // Insert G and G^T
    for &(row, col, val) in g.iter() {
        k[(row, col + 3 * n_el)] = val;
        k[(col + 3 * n_el, row)] = val;
    }

    // Pin grounded nodes
    for &p in grounded {
        let i = p + 3 * n_el;
        for j in 0..size {
            k[(i, j)] = 0.0;
            k[(j, i)] = 0.0;
        }
        k[(i, i)] = 1.0;
    }

    k
}
