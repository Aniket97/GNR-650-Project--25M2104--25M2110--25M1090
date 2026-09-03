"""Array backend selection: CuPy (GPU) when it is actually usable, NumPy
(CPU) otherwise. This is a plain drop-in array library swap -- CuPy mirrors
the NumPy ndarray API and provides no neural-network layers or automatic
differentiation of its own, so it stays within the assignment's "NumPy and
other general-purpose numerical libraries" allowance (the assignment brief
explicitly permits CUDA "for numerical computation and performance
optimization"). All layer math (src/vit/*.py) is written against `xp`
below; every forward()/backward() is still hand-derived and hand-coded --
only the array engine executing those formulas changes.

Importing `cupy` can succeed even when the CUDA toolkit backing it isn't
actually usable on this machine (driver/toolkit version mismatch, missing
nvrtc, no GPU, etc.) -- failures then only show up once a kernel actually
runs. So we don't just try/except the import; we run one tiny real
operation on the GPU and only commit to the CuPy backend if that succeeds.

Set VIT_DISABLE_CUPY=1 to force the NumPy backend regardless (useful for
debugging or for machines without a GPU).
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
