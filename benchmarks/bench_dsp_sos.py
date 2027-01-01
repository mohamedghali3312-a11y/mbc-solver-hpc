import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from mbc_solver import mbc_solve_hpc, poly_mul_all_direct


def backward_error_from_roots(poly: np.ndarray, roots: np.ndarray) -> float:
    p_norm = poly / poly[0]
    rec = np.poly(roots).real
    return float(np.linalg.norm(p_norm - rec) / np.linalg.norm(p_norm))


def run_benchmarks():
    cases = [
        ("Multiple root (x - 1)^6", np.poly([1.0] * 6)),
        ("Multiple root (x - 1)^8", np.poly([1.0] * 8)),
        ("Wilkinson W_14(x)", np.poly(np.arange(1, 15, dtype=float))),
        ("Clustered circle (n=24)", np.poly(np.exp(1j * np.linspace(0, 2 * np.pi, 24, endpoint=False))).real),
    ]

    print(f"{'Benchmark Case':<26} | {'numpy.roots Err':<16} | {'MBC-HPC Err':<16} | {'Iters':<6} | {'Time (ms)':<10} | {'Backend'}")
    print("-" * 96)

    for name, poly in cases:
        np_roots = np.roots(poly)
        np_err = backward_error_from_roots(poly, np_roots)

        t0 = time.perf_counter()
        blocks, mbc_err, iters, _, backend = mbc_solve_hpc(poly, tol=1e-13)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"{name:<26} | {np_err:<16.2e} | {mbc_err:<16.2e} | {iters:<6} | {dt_ms:<10.2f} | {backend}"
        )


if __name__ == "__main__":
    run_benchmarks()
