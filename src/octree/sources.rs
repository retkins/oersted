use crate::{
    OerstedError,
    biotsavart::SourceVectors,
    math::{sort_by_indices, sphere_radius},
    mesh,
    octree::{bbox::BoundingBox, node::encode},
    types::{Vec3, split3, split3_mut},
};

// Gather and sort 3 column vectors, storing in `out` as flat (3,N) order
fn gather_and_sort(src: &[f64], order: &[usize], out: &mut [f64]) {
    let (sx, sy, sz) = split3(src);
    let (ox, oy, oz) = split3_mut(out);
    for (i, &k) in order.iter().enumerate() {
        ox[i] = sx[k];
        oy[i] = sy[k];
        oz[i] = sz[k];
    }
}

/// Information about the individual sources the octree represents
///
/// All of the data must be owned by this object to allow for in-place sorting
#[derive(Debug)]
pub struct Sources {
    // Mesh data that is morton sorted
    pub elem_connectivity: Vec<[u32; 4]>,
    pub elem_centroids: Vec<Vec3>,
    pub elem_volumes: Vec<f64>,
    pub elem_extents: Vec<f64>,

    // Mesh nodes are not morton sorted, as connectivity stores indices into this array
    pub elem_nodes: Vec<Vec3>,

    // Physics data, also morton sorted. Stored as component-major (3,N)
    // e.g. all x's, all y's, all z's
    pub jdensity: Option<Vec<f64>>,
    pub mvectors: Option<Vec<f64>>,
    pub sorted_to_unsorted: Vec<usize>,
}

impl Sources {
    pub fn len(&self) -> usize {
        self.elem_connectivity.len()
    }

    // Return the node coordinates associated with a source element
    pub fn elem_node_coords(&self, idx: usize) -> [Vec3; 4] {
        let elem: [u32; 4] = self.elem_connectivity[idx];
        [
            self.elem_nodes[elem[0] as usize],
            self.elem_nodes[elem[1] as usize],
            self.elem_nodes[elem[2] as usize],
            self.elem_nodes[elem[3] as usize],
        ]
    }

    /// Update the source vectors in the tree with new vectors provided externally
    /// (e.g. from a transient eddy current calculation or magnetization solve)
    pub fn update_vectors(&mut self, vectors: &SourceVectors) {
        let (v, dest) = match vectors {
            SourceVectors::CurrentDensity(j) => (j, &mut self.jdensity),
            SourceVectors::Magnetization(m) => (m, &mut self.mvectors),
        };

        // On the first call the buffer is empty. Otherwise, just get the existing buffer
        let out = dest.get_or_insert_with(|| vec![0.0; v.len()]);

        gather_and_sort(v, &self.sorted_to_unsorted, out);
    }
}

// Sort and organize the tree source data
pub fn sort_sources(
    nodes: &[Vec3],
    connectivity: &[[u32; 4]],
    max_depth: u8,
) -> Result<(Vec<u64>, BoundingBox, Sources), OerstedError> {
    let n_sources: usize = connectivity.len();

    // Compute bounding box and morton codes
    let mut centroids: Vec<Vec3> = vec![Vec3::default(); n_sources];
    mesh::centroids(nodes, connectivity, &mut centroids)?;
    let bbox: BoundingBox = BoundingBox::from_centroids_vec(&centroids);
    let mut codes: Vec<u64> = encode(&centroids, &bbox, max_depth);

    // Sort the morton codes and the source data
    let mut sorted_to_unsorted: Vec<usize> = (0..n_sources).collect();
    sorted_to_unsorted.sort_by(|&i, &j| codes[i].cmp(&codes[j]));

    let mut scratch_vec3: Vec<Vec3> = vec![Vec3::default(); n_sources];

    let mut scratch_connectivity: Vec<[u32; 4]> = vec![[0; 4]; n_sources];
    let mut connectivity_sorted: Vec<[u32; 4]> = connectivity.to_vec();
    sort_by_indices(
        &mut connectivity_sorted,
        &mut scratch_connectivity,
        &sorted_to_unsorted,
    );

    // Sort centroids and compute effective radii and volumes of the source elements
    // Volumes are naturally already sorted at this stage
    sort_by_indices(&mut centroids, &mut scratch_vec3, &sorted_to_unsorted);
    let mut volumes: Vec<f64> = vec![0.0; n_sources];
    mesh::volumes(nodes, &connectivity_sorted, &mut volumes)?;
    for &v in &volumes {
        assert!(v > 0.0);
    }
    let mut radii: Vec<f64> = vec![0.0; n_sources];
    for (i, v) in volumes.iter().enumerate() {
        radii[i] = sphere_radius(*v);
    }
    let mut elem_extents: Vec<f64> = vec![0.0; n_sources];
    for i in 0..n_sources {
        let c = centroids[i];
        let elem_nodes = connectivity_sorted[i];
        for n in elem_nodes {
            let d = (nodes[n as usize] - c).mag();
            elem_extents[i] = elem_extents[i].max(d);
        }
    }
    // Finally, sort the morton codes
    let mut scratch_codes: Vec<u64> = vec![0; n_sources];
    sort_by_indices(&mut codes, &mut scratch_codes, &sorted_to_unsorted);

    let sources = Sources {
        elem_connectivity: connectivity_sorted,
        elem_centroids: centroids,
        elem_volumes: volumes,
        elem_extents,
        elem_nodes: nodes.to_vec(), // Perhaps we can avoid a copy and just keep a reference?
        jdensity: None,
        mvectors: None,
        sorted_to_unsorted,
    };

    Ok((codes, bbox, sources))
}
