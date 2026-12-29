//! Internals used by multiple transient solvers

use faer::{
    MatMut, Side,
    diag::Diag,
    linalg::solvers::Solve,
    sparse::{SparseColMat, Triplet, linalg::solvers::Llt},
};

use crate::{
    OerstedError, check_lengths,
    krylov::{LinearOperator, Preconditioner},
    math::min_and_max,
    mesh::Mesh,
    octree::OctreeSettings,
    types::Vec3,
};
use std::{assert_eq, cell::RefCell};
use std::{f64::consts::PI, unimplemented};

/// Defines (i,j) and value for sequentially building a COO sparse matrix
pub type Triplets = Vec<(usize, usize, f64)>;

/// Defines all available transient solvers
pub enum TransientSolver {
    DenseDirect,
    DenseIterative,
    BH,
}

/// Defines options for running a transient eddy current calculation with cyclic
/// boundary conditions
pub struct CyclicOptions {
    pub n_sectors: usize,
    pub low_angle: f64,
    pub high_angle: f64,
    pub atol_distance: f64,
    pub atol_angle: f64,
}

impl CyclicOptions {
    pub fn new(
        n_sectors: usize,
        low_angle_rad: f64,
        high_angle_rad: f64,
        atol_distance: f64,
        atol_angle: f64,
    ) -> Result<Self, OerstedError> {
        if n_sectors == 0 {
            return Err(OerstedError::invalid_input(
                "Number of cyclic sectors must be > 0",
            ));
        }

        Ok(Self {
            n_sectors,
            low_angle: low_angle_rad,
            high_angle: high_angle_rad,
            atol_distance,
            atol_angle,
        })
    }
}

pub struct TransientOptions {
    pub solver: TransientSolver,
    pub verbose: bool,
    pub rtol: f64,
    pub cyclic: Option<CyclicOptions>,
    pub octree_settings: OctreeSettings,
}

/// Assemble the resistance diagonal matrix R (length = Ne)
///
/// `r[e] = rho[e] * V[e]`
///
/// The entries in `rho_indices` refer to the first element in the mesh that has the
/// corresponding resistivity value.  
/// Values of `rho_indices` must be increasing and must be less than the number of elements
pub fn assemble_r(
    mesh: &Mesh,
    rho_values: &[f64],
    rho_indices: &[usize],
) -> Result<Diag<f64>, OerstedError> {
    let n_rho = check_lengths!(rho_indices, rho_values);
    let n_el = mesh.n_elems();

    // Validity checks on material data input:
    // 1. At least one resistivity value must be provided
    // 2. The first element index must start at the beginning of the mesh
    // 3. No resistance index can be greater than the largest index of the elements
    // 4. The index values must be increasing
    // 5. Resistivity values must be positive
    if n_rho < 1 {
        return Err(OerstedError::invalid_input(
            "no resistivity values provided",
        ));
    }
    if rho_indices[0] != 0 {
        return Err(OerstedError::invalid_input(
            "in `rho_indices`: first resistivity index was nonzero",
        ));
    }
    if rho_indices[n_rho - 1] >= n_el {
        return Err(OerstedError::invalid_input(
            "in `rho_indices`: last value will not index the mesh",
        ));
    }
    if !rho_indices.windows(2).all(|w| w[0] < w[1]) {
        return Err(OerstedError::invalid_input(
            "in `rho_indices`: the index values are not strictly increasing",
        ));
    }
    if !rho_values.iter().all(|&r| r > 0.0) {
        return Err(OerstedError::invalid_input(
            "in `rho_values`: a provided resistivity value was not greater than 0",
        ));
    }

    let mut r = Diag::zeros(n_el);
    let mut j = 0usize; // Material region counter 

    for i in 0..n_el {
        if j < n_rho - 1 && i >= rho_indices[j + 1] {
            j += 1;
        }

        r[i] = rho_values[j] * mesh.volumes[i];
    }

    Ok(r)
}

/// Find nodes to pin using a union-find over all of the nodes:
/// https://en.wikipedia.org/wiki/Disjoint-set_data_structure#Finding_set_representatives
/// This finds the lowest numbered node in each 'island' body, which is the
/// node that is chosen to have the gauge reduced (equal to zero, "set to ground")
///
/// Returns: indices in the global mesh that should be guage-pinned
pub fn find_pin_nodes(connectivity: &[[u32; 4]], n_nodes: usize, verbose: bool) -> Vec<usize> {
    let mut pinned: Vec<usize> = Vec::new();

    // Tarjan and Van Leeuwen path-halving algorithm:
    // https://en.wikipedia.org/wiki/Disjoint-set_data_structure#Finding_set_representatives
    fn find(mut i: usize, parent: &mut [usize]) -> usize {
        while i != parent[i] {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }

    let mut parent: Vec<usize> = (0..n_nodes).collect();
    for elem in connectivity {
        let root0 = find(elem[0] as usize, &mut parent);
        for &n in &elem[1..] {
            let root = find(n as usize, &mut parent);
            if root != root0 {
                parent[root] = root0;
            }
        }
    }

    // Return only the nodes that are the parent of other nodes on that island
    for i in 0..n_nodes {
        if find(i, &mut parent) == i {
            pinned.push(i);
        }
    }

    if verbose {
        println!(
            "Number of nodes chosen for gauge pinning on island bodies: {}",
            pinned.len()
        );
        println!(
            "If this does not match the number of individual disconnected bodies in your model, check the input data carefully."
        );
    }

    pinned
}

/// Find all nodes on cyclic cut boundary faces to be included in tie constraints
/// Returns: node renumbering to use when forming the G matrix,
/// and the count of reduced nodes (number of phi DOF).
///
/// Warning: The sector must not cross the -x axis (theta = +/- pi).
///
/// To use: node_map[original index] -> reduced index
///
pub fn find_cyclic_nodes(
    mesh: &Mesh,
    n_sectors: usize,
    (theta_low, theta_high): (f64, f64),
    (tol_distance, tol_angle): (f64, f64),
    verbose: bool,
) -> Result<(Vec<usize>, usize), OerstedError> {
    let theta_total: f64 = theta_high - theta_low;
    let expected_angle: f64 = 2.0 * PI / n_sectors as f64;
    if (theta_total - expected_angle).abs() > tol_angle {
        return Err(OerstedError::invalid_input(format!(
            "cyclic angle mismatch: expected {} sectors each of {:.6} radians; found: {:.6} radians",
            n_sectors, expected_angle, theta_total
        )));
    }

    // Theta coordinate (r-theta-z space) of each node location; check that
    // the node coordinates fall within the angular extent specified
    let r: Vec<f64> = mesh.nodes.iter().map(|p| p[1].hypot(p[0])).collect();
    let theta: Vec<f64> = mesh.nodes.iter().map(|p| p[1].atan2(p[0])).collect();
    let (min_theta, max_theta) = min_and_max(&theta).unwrap();
    if min_theta < theta_low - tol_angle {
        return Err(OerstedError::invalid_input(format!(
            "found node outside cyclic boundary; low angle: {:.6} rad, node location: {:.6} rad",
            theta_low, min_theta
        )));
    }
    if max_theta > theta_high + tol_angle {
        return Err(OerstedError::invalid_input(format!(
            "found node outside cyclic boundary; high angle: {:.6} rad, node location: {:.6} rad",
            theta_high, max_theta
        )));
    }

    // Compute the nodes on each cut boundary face. Nodes must be some distance away
    // from the cyclic axis to be included in the cut boundary set
    let low: Vec<usize> = (0..mesh.nodes.len())
        .filter(|&i| (theta[i] - theta_low).abs() < tol_angle && r[i] > tol_distance)
        .collect();
    let high: Vec<usize> = (0..mesh.nodes.len())
        .filter(|&i| (theta[i] - theta_high).abs() < tol_angle && r[i] > tol_distance)
        .collect();

    if low.len() != high.len() {
        return Err(OerstedError::invalid_input(format!(
            "cyclic node mismatch; found {} high nodes and {} low nodes",
            high.len(),
            low.len()
        )));
    }

    let n_pairs: usize = low.len();

    // Compute matching pairs by comparing nodes on the high face with those on the low face
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n_pairs);
    let mut used = vec![false; n_pairs];

    for &h in &high {
        let (hr, hz) = rz(&mesh.nodes[h]);
        let mut found: Option<usize> = None;
        for (k, &l) in low.iter().enumerate() {
            let (lr, lz) = rz(&mesh.nodes[l]);
            if (hr - lr).abs() < tol_distance && (hz - lz).abs() < tol_distance {
                if found.is_some() {
                    return Err(OerstedError::invalid_input(format!(
                        "high node {} matches more than one low node",
                        h
                    )));
                }
                found = Some(k);
            }
        }

        let k = match found {
            Some(v) => v,
            None => {
                return Err(OerstedError::invalid_input(format!(
                    "high node {} has no low-face match",
                    h
                )));
            }
        };

        if used[k] {
            return Err(OerstedError::invalid_input(format!(
                "low node {} was matched twice",
                low[k]
            )));
        }

        used[k] = true;
        pairs.push((low[k], h));
    }

    // Determine which nodes are 'folded' into the other
    let mut folded = vec![false; mesh.n_nodes()];
    for (_, h) in &pairs {
        folded[*h] = true;
    }

    // Nodes now need to be renumbered
    let mut node_map = vec![usize::MAX; mesh.n_nodes()];
    let mut n_reduced = 0usize;
    for i in 0..mesh.n_nodes() {
        if !folded[i] {
            node_map[i] = n_reduced;
            n_reduced += 1;
        }
    }
    for (l, h) in pairs {
        node_map[h] = node_map[l];
    }
    if verbose {
        println!(
            "Computed an angular extent of {:.3} degrees each for {} total sectors.",
            theta_total * 180.0 / PI,
            n_sectors
        );
        println!("{} matching cyclic node pairs found.", n_pairs);
    }

    Ok((node_map, n_reduced))
}

// Compute rz coordinates on a point
fn rz(p: &Vec3) -> (f64, f64) {
    (p[0].hypot(p[1]), p[2])
}

// Assemble the constraint-gradient matrix G
//
// This matrix is 3*num_elems x num_nodes. The first num_elems rows are for the
// x-dof, second num_elems (second third) rows are for y-dof, etc.
//
// To save on memory, G is saved as COO triplets (sparse) and never formed into its own
// array. Instead, it is scattered into the KKT system directly.
pub fn assemble_g(
    mesh: &Mesh,
    node_map: &[usize],
    n_reduced: usize,
    grounded: &[usize],
) -> Triplets {
    let mut triplets: Triplets = Vec::with_capacity(12 * mesh.n_elems());
    let mut pinned = vec![false; n_reduced];
    for &g in grounded {
        pinned[g] = true;
    }

    for e in 0..mesh.n_elems() {
        let vg_e: [Vec3; 4] = mesh.hat_gradients(e);

        for ni in 0..4usize {
            let n: usize = mesh.connectivity[e][ni] as usize;
            let col = node_map[n];
            if pinned[col] {
                // Skip pinned columns
                continue;
            }
            for k in 0..3usize {
                triplets.push((mesh.n_elems() * k + e, col, vg_e[ni][k]));
            }
        }
    }
    triplets
}

/// Assemble the nodal graph Laplacian, `L = G^T D^-1 G`
/// `G` has already been gauge-pinned (including with cyclic constraints added), if
/// applicable
///
/// Returns: `L`, which is sparse and size `N_reduced x N_reduced`
pub fn assemble_l(
    g_coo: &Triplets,
    d: &[f64],
    n_el: usize,
    n_reduced: usize,
    grounded: &[usize],
) -> Result<SparseColMat<usize, f64>, OerstedError> {
    // G is size `3*n_el x n_reduced`, sparse
    // L is square and size `n_reduced`, sparse

    // Reorganize `G` such that all row components are collected
    // g_by_row[row_idx][i] = (col, val)
    // G has 4 non-zeros per row (block sparse, each element contains information about
    // its own nodes)
    let mut g_by_row: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(4); 3 * n_el];
    for &(row, col, val) in g_coo {
        g_by_row[row].push((col, val));
    }

    let mut diag: Vec<f64> = vec![0.0; n_reduced];

    // Form triplets of L to assemble as a CSC.
    let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(48 * n_el);
    for row in 0..3 * n_el {
        let d_inv = 1.0 / d[row];

        // Compute the entries of L as a sum of outer products
        for &(p, vp) in &g_by_row[row] {
            diag[p] += d_inv * vp * vp; // G^T * D^-1 * G
            for &(q, vq) in &g_by_row[row] {
                triplets.push(Triplet {
                    row: p,
                    col: q,
                    val: d_inv * vp * vq,
                });
            }
        }
    }

    // Where L has been gauge-pinned, the entries are zero and therefore this matrix is
    // now singular. Later it must be inverted, so artificial values need to be added to
    // its diagonal to make it invertible.

    let mut is_pin = vec![false; n_reduced];
    for &g in grounded {
        is_pin[g] = true;
    }

    let (sum, n) = (0..n_reduced)
        .filter(|&i| !is_pin[i])
        .fold((0.0, 0usize), |(s, n), i| (s + diag[i], n + 1));
    let pin_val = if n > 0 { sum / n as f64 } else { 1.0 };

    if pin_val <= 0.0 || !pin_val.is_finite() {
        return Err(OerstedError::solver_failure(
            "failed to pin nodes during boundary condition application",
        ));
    }

    for &g in grounded {
        triplets.push(Triplet {
            row: g,
            col: g,
            val: pin_val,
        });
    }

    SparseColMat::try_new_from_triplets(n_reduced, n_reduced, &triplets)
        .map_err(|_| OerstedError::solver_failure("failed to create nodal graph laplacian"))
}

/// Operator for the Projected Preconditioned Conjugate Gradient method
/// See: chp6 of https://page.math.tu-berlin.de/~liesen/Publicat/BenGolLie05.pdf
/// and https://www.hsl.rl.ac.uk/catalogue/hsl_mi27.html
///
/// Note: this is constructed after G has already been gauge-pinned
pub struct Projector {
    l_chol: Llt<usize, f64>,
    g: Triplets,
    d_inv: Vec<f64>,
    y_el: RefCell<Vec<f64>>,
    y_n: RefCell<Vec<f64>>,
    n_el: usize,
    n_reduced: usize,
}

impl Projector {
    pub fn new(
        l: &SparseColMat<usize, f64>,
        g: &Triplets,
        d_inv: &[f64],
        n_el: usize,
        n_reduced: usize,
    ) -> Result<Self, OerstedError> {
        // Compute L^-1 by perform a sparse Cholesky solve
        let l_chol: Llt<usize, f64> = l
            .sp_cholesky(Side::Lower)
            .map_err(|_| OerstedError::solver_failure("L not SPD after gauge pinning"))?;

        // Create temporary workspaces for apply() functions
        let y_el = vec![0.0; 3 * n_el];
        let y_n = vec![0.0; n_reduced];

        Ok(Self {
            l_chol,
            g: g.to_vec(),
            d_inv: d_inv.to_vec(),
            y_el: RefCell::new(y_el),
            y_n: RefCell::new(y_n),
            n_el,
            n_reduced,
        })
    }

    /// Project onto a vector `v`:
    /// `Pi v = v - (D^-1 G L^-1 G^T) v`
    pub fn project(&self, v: &mut [f64]) {
        // Clear workspace
        let mut y_el = self.y_el.borrow_mut();
        let mut y_n = self.y_n.borrow_mut();
        y_el.fill(0.0);
        y_n.fill(0.0);

        // G is (3Ne x Nr), so G^T is (Nr x 3Ne); v must be (3Ne)
        assert_eq!(v.len(), 3 * self.n_el);

        // y_n = G^T * v
        for &(r, c, val) in self.g.iter() {
            // Max value of r is 3Ne-1; max value of c is Nr-1
            y_n[c] += val * v[r];
        }

        // y_n = L^-1 * y_n
        self.l_chol
            .solve_in_place(MatMut::from_column_major_slice_mut(
                &mut y_n,
                self.n_reduced,
                1,
            ));

        // y_e = G * y_n
        for &(r, c, val) in self.g.iter() {
            y_el[r] += val * y_n[c];
        }

        // Pi * v = v - D^-1 * y_e
        for i in 0..v.len() {
            v[i] -= y_el[i] * self.d_inv[i];
        }
    }

    /// Project the transpose of `Pi` onto `v`
    /// `Pi^T * v = v - (G * L^-1 * G^T * D^-1) * v`
    pub fn project_transpose(&self, v: &mut [f64]) {
        // Clear workspace
        let mut y_el = self.y_el.borrow_mut();
        let mut y_n = self.y_n.borrow_mut();
        y_el.fill(0.0);
        y_n.fill(0.0);

        // G is (3Ne x Nr), so G^T is (Nr x 3Ne); v must be (3Ne)
        assert_eq!(v.len(), 3 * self.n_el);

        // y_el = D^-1 * v
        for i in 0..y_el.len() {
            y_el[i] = self.d_inv[i] * v[i];
        }

        // y_n = G^T * y_e
        for &(r, c, val) in self.g.iter() {
            y_n[c] += val * y_el[r];
        }

        // y_n = L^-1 * y_n
        self.l_chol
            .solve_in_place(MatMut::from_column_major_slice_mut(
                &mut y_n,
                self.n_reduced,
                1,
            ));

        // y_el = G * y_n
        y_el.fill(0.0);
        for &(r, c, val) in self.g.iter() {
            y_el[r] += val * y_n[c];
        }

        // Pi * v = v - y_el
        for i in 0..v.len() {
            v[i] -= y_el[i];
        }
    }
}

/// A~ = Pi^T * A Pi
pub struct ProjectedOperator<'a, Op: LinearOperator> {
    a: &'a Op,
    projector: &'a Projector,
    xp: RefCell<Vec<f64>>, // Caller-allocated scratch buffer of size 3*Ne
}

impl<'a, Op: LinearOperator> ProjectedOperator<'a, Op> {
    pub fn new(a: &'a Op, projector: &'a Projector, xp: RefCell<Vec<f64>>) -> Self {
        Self { a, projector, xp }
    }
}

impl<Op: LinearOperator> LinearOperator for ProjectedOperator<'_, Op> {
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        let mut xp = self.xp.borrow_mut();
        xp.copy_from_slice(x);
        self.projector.project(&mut xp);
        self.a.apply(&xp, out);
        self.projector.project_transpose(out);
    }

    fn diagonal(&self, _out: &mut [f64]) {
        unimplemented!("Precondition with ProjectedPreconditioner");
    }

    fn len(&self) -> usize {
        self.a.len()
    }
}

/// P = Pi * D^-1 * Pi^T
pub struct ProjectedPreconditioner<'a> {
    projector: &'a Projector,
    d_inv: &'a [f64],
}

impl<'a> ProjectedPreconditioner<'a> {
    pub fn new(projector: &'a Projector, d_inv: &'a [f64]) -> Self {
        Self { projector, d_inv }
    }
}

impl Preconditioner for ProjectedPreconditioner<'_> {
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        out.copy_from_slice(x);
        self.projector.project_transpose(out);
        for i in 0..out.len() {
            out[i] *= self.d_inv[i];
        }
        self.projector.project(out);
    }
    fn len(&self) -> usize {
        self.d_inv.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::assert_eq;

    // Simple test of the pinned-node finding algorithm. Two 2d meshes of
    // triangles, one with 3 elements and the other with two. The pinned nodes
    // should be 0 (lowest on first body) and 5 (the lowest on the second body).
    // Nodes are numbered from 0, so these are indices of the nodes themselves.
    #[test]
    fn test_node_pinning() {
        let connectivity = [[0, 1, 2], [1, 3, 2], [3, 4, 2], [5, 7, 6], [5, 8, 7]];
        let n_nodes = 9usize;

        fn find(mut i: usize, parent: &mut [usize]) -> usize {
            println!("Finding {} in {:?}", i, parent);
            while i != parent[i] {
                println!("i = {} was not equal to parent[i] = {}", i, parent[i]);
                parent[i] = parent[parent[i]];
                println!(
                    "parent[parent[i]] = {}, now in parent[i]",
                    parent[parent[i]]
                );
                i = parent[i];
                println!("i = parent[i] = {}", i);
            }
            i
        }

        let mut parent: Vec<usize> = (0..n_nodes).collect();
        for elem in &connectivity {
            let root0 = find(elem[0] as usize, &mut parent);
            for &n in &elem[1..] {
                let root = find(n as usize, &mut parent);
                if root != root0 {
                    parent[root] = root0;
                }
            }
        }

        println!("{:?}", parent);

        for (i, &p) in parent.iter().enumerate() {
            if i < 5 {
                assert_eq!(p, 0usize);
            } else {
                assert_eq!(p, 5usize);
            }
        }
    }

    // Tests for assembling resistance diagonal

    #[test]
    fn test_resistance_diagonal() {
        // Simple two-element mesh
        let nodes = [
            Vec3([0.0, 0.0, 0.0]),
            Vec3([1.0, 0.0, 0.0]),
            Vec3([0.0, 1.0, 0.0]),
            Vec3([0.0, 0.0, 1.0]),
            Vec3([0.0, 1.0, 2.0]),
        ];
        let elems: [[u32; 4]; 2] = [[0, 1, 2, 3], [0, 1, 2, 4]];
        let rho_values = [1.0e-6, 2.0e-7];
        let rho_indices = [0, 1];
        let mesh = Mesh::new(&nodes, &elems).unwrap();
        let r = assemble_r(&mesh, &rho_values, &rho_indices).unwrap();
        for i in 0..r.dim() {
            assert_eq!(r[i], mesh.volumes[i] * rho_values[i]);
        }
    }
}
