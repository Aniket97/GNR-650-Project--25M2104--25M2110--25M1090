"""Select the array backend used by the ViT implementation.

The code uses CuPy when a working GPU/CUDA setup is available, and falls back to NumPy otherwise. 
CuPy follows almost the same array API as NumPy, so the model code can use the same `xp` interface 
for both CPU and GPU execution.

CuPy is only being used as the numerical array backend. It does not provide any neural-network 
layers or automatic differentiation here. All forward and backward computations in `src/vit/*.py` 
are still derived and implemented manually. The only difference is whether those numerical operations are 
executed by NumPy on the CPU or CuPy on the GPU.

Simply importing CuPy is not enough to guarantee that it will actually work. For example, the import may 
succeed even if there is a CUDA driver mismatch, missing CUDA components, or no usable GPU. Because of this, 
the code performs a small GPU operation first and only selects CuPy if that test succeeds.

Set `VIT_DISABLE_CUPY=1` to force the program to use NumPy even when CuPy is available. 
This is useful for debugging or when running on a machine without a GPU.

"""
import os
import warnings

import numpy as np

_DISABLE_CUPY = os.environ.get("VIT_DISABLE_CUPY", "0") == "1"

_HAS_CUPY = False
_cupy_error = None
xp = np

if not _DISABLE_CUPY:
    try:
        with warnings.catch_warnings():
            # e.g. cupy warns "CUDA path could not be detected" on import
            # even in cases the probe below then correctly rejects.
            warnings.simplefilter("ignore")
            import cupy as _cupy

            _probe = _cupy.asarray([1.0, 2.0]) + 1.0
            if float(_probe.sum()) != 5.0:
                raise RuntimeError("CuPy probe computation returned an unexpected result")

        xp = _cupy
        _HAS_CUPY = True
    except Exception as e:  # noqa: BLE001 - deliberately broad, see docstring
        xp = np
        _HAS_CUPY = False
        _cupy_error = e


def using_gpu():
    return _HAS_CUPY


def backend_name():
    if _HAS_CUPY:
        return f"cupy ({xp.__version__}, GPU)"
    return f"numpy ({np.__version__}, CPU)"


def cupy_disabled_reason():
    """Why CuPy isn't active, for diagnostics; None if it is active."""
    if _HAS_CUPY:
        return None
    if _DISABLE_CUPY:
        return "VIT_DISABLE_CUPY=1"
    if _cupy_error is not None:
        return f"{type(_cupy_error).__name__}: {_cupy_error}"
    return "cupy not installed"


def to_device(arr, dtype=None):
    """Move a host array (or list) onto the active backend. No-op copy-free
    path when already on the right backend and dtype."""
    if arr is None:
        return None
    return xp.asarray(arr, dtype=dtype)


def to_host(arr):
    """Bring an array back to host NumPy (no-op when already NumPy)."""
    if arr is None:
        return None
    if _HAS_CUPY and isinstance(arr, xp.ndarray):
        return xp.asnumpy(arr)
    return np.asarray(arr)
