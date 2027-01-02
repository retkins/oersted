# Changelog

## 0.1.0 
* Added changelog 
* Ran `rustfmt` and `clippy` and fixed all issues 
* Using `std::f64::consts::{LN_2, PI}` instead of approximate values (2 places fixed)
* Python project version is now dynamic to match rust project
* Added placeholder for `tests/fig/` to avoid errors in running tests
* Added `_thor.pyi` for typing functions in Rust dll
* Added `.git-blame-ignore-revs` file
* Added github actions workflows for testing python and rust, updated deploy_docs to use uv
* Converted project to src-layout per <https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/>
* Fix `ruff` and `ty` suggestions; set `ruff` line-length to 150 for now
* Update test file path read/write to use pathlib
* Remove interactive test plots, add py.typed marker, use x86-64-v3 reference cpu
* Open python version, rename `test_utils` so it doesn't get picked up by pytest
* Set magnetized sphere test to expected fail, fix clippy/ty lints
* Fix ruff format checks
* Changed png to svg output for plots 
* Moved examples to `/examples` and added a `test_examples.py`
* Reduced some of the test mesh parameters to run tests faster 
* Derive PartialEq for Vec3 and Mat3, bump numpy and pyo3 crate versions, set abi3-py310 for bindings
* Added magnetization calc for tetrahedral elements and linear magnetic materials + test
* Updated magnetization test with more robust analytical solution
* Updated step mesh function to output node coordinates and element connectivity matrix
* Renamed project to `oersted`
* Add github actions workflows for python and rust releases
* Updated docs to use .svg, updated figures
* Updated benchmarks to use different parameters if run by pytest vs by the user
* Update docs homepage and readme

## v0.2.0
### [#19](https://github.com/retkins/oersted/pull/19)
* Added ellipsoid test (flat disc)
* Updated mesh handling interface to have its own class
* Updated octree methods to operate on magnetized tet4's
* Added Mesh object, methods for calculating volume and centroid of tet4 elements
* Update magnetization functions and related tests to use Mesh object
* Reduce default error tolerance of demag calc to 1.0 without loss of Bfield precision to 6 decimal places
* Add function for computing which are surface faces on a tetrahedral mesh
* Add Solver and CentroidMesh classes
* Move Solver into its own file
* Add function for calculating surface face areas and normals
* Add Maxwell stress tensor and surface force calculation functions
* Add function for creating tetradhedrons at surface faces for magnetization calc
* Added surface force test
* rustdoc now refers to the katex header file
* Updated interface to direct tet4 integration method to use nodes+connectivity
* Small updates to function docstrings (Rust), fixed cargo doc warnings
* Fixed bug in `surface_face_properties` causing incorrect face centroid/normal calculations (bad return order)
* Added test for lorentz force calculations using maxwell stress tensor (passes)
* Added test for mesh-related functionality
* Remove maxwell force calculation on magnetized meshes (not currently working)

### [#20](https://github.com/retkins/oersted/pull/20)
* Added helper functions in `python.rs` for transposing memory at the boundary
* Updated the interfaces for calling the flux density (B field) calculation for point sources using direct summation
* Fixed bug in parallel direct point solver and multiple bugs in solenoid test
* Updated interface for B field calculation on point sources with octree
* Removed bindings for dual-tree point and hexahedron source evaluations
* Updates to cargo.toml: bump version to 0.2.0, make python feature depend on parallel feature
* Updated bindings for direct tet4 solver
* Updated internal interfaces for Rust functions: now using Vec3 in centroids/volumes/octree functions
* Added `h_field()` function
* Mesh is now stateless: does not store jdensity or field results
* Updated and simplified helmholtz coil and solenoid tests; added analytical comparisons
* Cleanup duplicated functions
* Move `Vec3` and Mat3 into `types`
* Updated magnetized tetrahedral calcs to use analytical gradient and significantly cleaned up related functions
* Added `SurfaceMesh` class
* Moved magnetization calculation completely to Rust
* Updated magnetization calculation to use octree methods

### [#21](https://github.com/retkins/oersted/pull/21)
* Added a "getting started" tutorial and set docs theme to `material`
* Added 3d plotting capabilities
* Updated `Solver` classes to handle iterative solver parameters
* Updated fixed point solver to use under-relaxation for better convergence
* Added cube and updated sphere geometries for testing
* Added benchmarks
* Added back point dipole sources (direct and octree)
* Added Kelvin force calculation (more stable than Maxwell forces currently)
* Added two magnetized spheres example
* Added Lorentz force calculations
* Added docs: theory manual, references, math/latex support
* Added example: magnetized sphere on axis of current-carrying ring
* Added writeup of the example

## v0.3.0
* Add a benchmark to call directly from Rust for profiling
* Cleaned up docstrings
* Fixed Rust code to provide `h_current_point_direct_parallel` instead of `bfield_direct`, 
bringing it in-line with the tetrahedron functions
* Organized and updated docs
* Added two spheres example writeup
* Fixed the point source singularity handling; now uses the volume & equivalent
radius of a sphere
* Point source current kernel now uses explicit `fma` instructions for minor perf
and correctness wins
* Applied a trig identity for `atan(x) - atan(y)` in edge integral to improve
current source speed by 10-15% (on M1/MacOS)
* Added a version of `h_field_tet4` that reuses edge data for all targets; however,
does not auto-vectorize and is therefore 30-40% slower
* Added solid angle formulations for `h_mag_tet4()` and `h_current_tet4()`. The version
for magnetization is about 2-2.5x faster than the edge based formulation, which puts it
near parity in throughput to the current source function. The new formulation for 
current source is not measurably faster than the edge-integral version, but it is 
more consise and shares a lot of the same machinery with the magnetization source.
* Updated solid angle formulations to Fabbri (2008) terminology; moved edge-based (Bottura) 
integrals to their own module

## v0.4.0
* Add macros for length checking on vectors
* Add distance method for comparing positions of two `Vec3`
* Added interaction list octree functionality: tree build, moment updates, and traversal
* Added test for interaction list octree vs direct and old octree
* Updated interfaces to use both interaction list and 2-zone octrees
* Added magnetic vector potential calculations for direct solvers
* Fixed a correctness bug in atan2(), causing significant field errors near element surfaces

### [#25](https://github.com/retkins/oersted/pull/25)
* Added dipole-order multipole expansion for a and h field (from J) calculations in octree
* Complete octree refactor; removed 3-zone octree
* Overhauled the python interface and ffi, dramatically reducing the number of functions 
and complexity of interfacing between rust and python
* Overhauled the solver process (a vs h field, j vs m sources, point vs element integration)
for direct solves, and unified the function signatures
* Combined all solver settings into a `SolverSettings` class 
* Unified all Python bindings for field calcs to `a_field()`, `h_field()`, and `b_field()`

### [#33](https://github.com/retkins/oersted/pull/33)
* Added comprehensive octree benchmarks
* Replaced 'batch' octree traversal with interaction lists using a sparse storage
method (3x faster than simple batch traversal)
* Enable monopole/dipole expansions to be selected by the user
* Various bugfixes and corrections of minor errors

## v0.5.0

### [#34](https://github.com/retkins/oersted/pull/34)
* Added a time-domain eddy current solver using a dense inductance matrix and direct solver
* Added an example of the eddy current solver on a thin-walled torus

### [#37](https://github.com/retkins/oersted/pull/37)
* Added `Coil` and `CoilSet` to the Rust library, for calculating fields from 
axisymmetric coils with rectangular cross sections, and vertical/radial forces
acting on `Coil` objects within a `CoilSet`

### [#38](https://github.com/retkins/oersted/pull/38)
* Added a preconditioned conjugate gradient solver as a stepping stone for GMRES
* Added a preconditioned GMRES solver, but without a good preconditioner this is much
less effective than the dense direct solver (for small) problems; iteration counts nearly 500
per step. 
* Added transient solver settings to `SolverSettings`
* Added a function that pins (grounds) nodes based on the union-find over the mesh 
(now handles 'islands' properly)
* Added a function that finds matching nodes on the cyclic faces to generate tie 
constaints
* Updated Python meshing functions to properly handle STEP file units in gmsh
* Completed the projected preconditioned conjugate gradient solver for Barnes-Hut
accelerated transient eddy current solves on cyclic and full symmetry models
* Added ability to specify multiple materials in a mesh and to append meshes to each 
other while keeping track of the materials in each element region
* Added a function to compute net torque acting on a mesh 

### [#40](https://github.com/retkins/oersted/pull/40)
* Added Python bindings for `Coil` and `CoilSet`
* Added docstrings for Rust implementations of their associated functions
* Added `Coil` tests against mesh-based solver
* Updated `check.sh` to run tests using old and new versions of Python
* Improved input validation and array shape checking at Rust/Python boundary
* Miscellaneous bug fixes in Krylov solvers, magnetization, and dense transient 
solver

## v0.6.0

### [#42](https://github.com/retkins/oersted/pull/42)
Added error handling throughout the Rust codebase. Errors are returned as exceptions 
when using the Python API.

### [#43](https://github.com/retkins/oersted/pull/43)
Speed up Python testing in CI
* Remove 'middle' Python versions
* Add cargo environment variables to speed up compile times
* Remove macos (aarch64) from runners (all tests on ubuntu)
* Coarsen transient mesh density

### [#44](https://github.com/retkins/oersted/pull/44)
* Remove mkdocs and add sphinx to dependencies
* Update theory docs
* Add dev note on error handling
* Add transient solver benchmark
* Prevent examples from updating figures during Python tests

### [#45](https://github.com/retkins/oersted/pull/45)
* Flat arrays (3*N) or tuple of arrays (x,y,z) now used uniformly for 
J, M, H, A, and B data
* `Vec<Vec3>` still used for node coordinates, element centroids, and BH moments
* Eliminated many data copies at the Python/Rust boundary

### [#46](https://github.com/retkins/oersted/pull/46)
Clean up mesher:
* Update docstrings
* Make printing to terminal and writing .msh files optional
* Move node numbering and indexing to numpy slicing
* Update `make_torus()` and `make_ring()` to match

### [#47](https://github.com/retkins/oersted/pull/47)
* Remove `src/archive`