from numpy.typing import NDArray
from numpy import float64


def check_shape(arr: NDArray[float64], name: str, ndim: int, shape: tuple[int, ...]):
    """Raises `ValueError` if the shape of `arr` does not match known values"""

    if arr.ndim != ndim:
        raise ValueError(f"Number of dims of `{name}` must be {ndim}. Got: {arr.ndim}")

    if arr.shape != shape:
        raise ValueError(f"Shape of `{name}` must be {shape}. Got: {arr.shape}")


def check_shape_nxm(arr: NDArray, name: str, m: int):
    """Raises `ValueError` if the shape of `arr` is not (N,M)"""

    if arr.ndim != 2:
        raise ValueError(f"Number of dims of `{name}` must be 2. Got: {arr.ndim}")

    if arr.shape[1] != m:
        raise ValueError(f"Shape of `{name}` must be (N,{m}). Got: (N,{arr.shape[1]})")
