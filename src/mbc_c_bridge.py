import ctypes
import os
import subprocess
import tempfile
import numpy as np

_LIB_CACHE = None
_COMPILE_TRIED = False


def get_mbc_c_core():
    """Compile et charge libmbc_core.so si GCC est disponible, sinon retourne None."""
    global _LIB_CACHE, _COMPILE_TRIED
    if _COMPILE_TRIED:
        return _LIB_CACHE
    _COMPILE_TRIED = True

    here = os.path.dirname(os.path.abspath(__file__))
    c_file = os.path.join(here, "mbc_core.c")
    if not os.path.exists(c_file):
        return None

    so_path = os.path.join(tempfile.gettempdir(), "libmbc_core_hpc.so")
    try:
        if not os.path.exists(so_path):
            subprocess.run(
                ["gcc", "-O3", "-fPIC", "-shared", "-fopenmp", c_file, "-o", so_path, "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        lib = ctypes.CDLL(so_path)
        lib.mbc_compute_all_deltas_omp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ]
        lib.mbc_compute_all_deltas_omp.restype = None
        _LIB_CACHE = lib
    except Exception:
        _LIB_CACHE = None

    return _LIB_CACHE


def compute_deltas_c99(
    lib,
    active: np.ndarray,
    E: np.ndarray,
    all_Qj: list[np.ndarray],
    alpha: float,
    eps_r: float,
    mu_t: float,
    rel_err: float,
) -> np.ndarray:
    m_act = len(active)
    blocks_c = np.ascontiguousarray(active, dtype=np.float64)
    E_c = np.ascontiguousarray(E, dtype=np.float64)
    Qj_mat = np.ascontiguousarray(np.vstack(all_Qj), dtype=np.float64)
    deltas = np.zeros((m_act, 2), dtype=np.float64)

    lib.mbc_compute_all_deltas_omp(
        blocks_c,
        m_act,
        E_c,
        len(E_c),
        Qj_mat,
        Qj_mat.shape[1],
        alpha,
        eps_r,
        mu_t,
        rel_err,
        deltas,
    )
    return deltas
