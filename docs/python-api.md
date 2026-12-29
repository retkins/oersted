# Python API

## Solution Settings 

```{eval-rst}
.. currentmodule:: oersted 
.. autoclass:: SolverSettings
    :members:
```

## Materials 

```{eval-rst}
.. currentmodule:: oersted
.. autoclass:: FreeSpace
    :members: 
.. autoclass:: LinearMaterial
    :members:
.. autoclass:: BHCurve
    :members:
```

## Meshing 

```{eval-rst}
.. currentmodule:: oersted
.. autoclass:: Mesh 
    :members:
```

## Magnetostatics

```{eval-rst}
.. currentmodule:: oersted 

.. autofunction:: a_field 
.. autofunction:: h_field
.. autofunction:: b_field 
.. autofunction:: demag_solve

```

## Transient Solver

```{eval-rst}
.. currentmodule:: oersted 

.. autoclass:: CyclicSymmetry 
    :members:
.. autoclass:: TransientResults 
    :members:
.. autofunction:: transient_solve
```