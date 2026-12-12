# Force Calculation

Forces on magnetic materials and current-carrying conductors are calculated according 
to the following equations:

### Lorentz Force

$$ \vec{F} = \vec{J} \times \vec{B} $$

Notes:  

- Lorentz forces are volumetric and therefore calculated on a per-element basis within 
the mesh  

### Maxwell Force

The Maxwell stress tensor is defined as:

$$ S = \frac{1}{\mu_0} \begin{bmatrix} B_x^2 - B^2/2 & B_x B_y & B_x B_z \\ B_y B_x & B_y^2 - B^2/2 & B_y B_z \\ B_z B_x & B_z B_y & B_z^2 - B^2/2 \end{bmatrix} $$

$$B = \sqrt{B_x^2 + B_y^2 + B_z^2} $$

and can be integrated over a surface to find the total force acting on a body:
$$ F = \int\int{S\cdot \hat{n} \space dA }$$

Notes:  

- `oersted`'s implementation of the Maxwell stress tensor is mesh-sensitive and 
requires a refinement study. Be careful with the results.  
- The Maxwell stress tensor is the most general-purpose of the force outputs and 
can be used for both magnetized material and current-carrying conductors  

### Kelvin Force

The Kelvin force is defined as:

$$ F = (m \cdot \nabla)B $$

Where:  

- $m = M \cdot V$ is the magnetic moment  
- $B$ is the magnetic flux density from all background sources, *excluding the body itself*   
- $\nabla$ is the gradient operator  

Notes:  

- The Kelvin force is much less mesh-sensitive than the Maxwell stress tensor  
- Fields should be computed on the body as if the body itself was not magnetized  
- The Kelvin force cannot compute forces on current-carrying conductors with unity magnetic permeability. 
