from numpy.typing import NDArray
from numpy import float64


def check_shape(arr: NDArray[float64], name: str, ndim: int, shape: tuple[int, ...]):

    if arr.ndim != ndim:
        raise ValueError(f"Number of dims of `{name}` must be {ndim}; was: {arr.ndim}")

    if arr.shape != shape:
        raise ValueError(f"Shape of `{name}` must be {shape}; was: {arr.shape}")
