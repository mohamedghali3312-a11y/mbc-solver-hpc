import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from mbc_solver import (
    poly_mod_quad_fast,
    poly_mod_quad_eft,
    compute_optimal_scale,
    newton_polygon_initial_blocks,
    mbc_solve_hpc,
)


def test_primitives_and_eft():
    # (x^2 - 2x + 1) divise exactement (x - 1)^4
    poly = np.poly([1.0, 1.0, 1.0, 1.0])
    rem_fast = poly_mod_quad_fast(poly, -2.0, 1.0)
    rem_eft = poly_mod_quad_eft(poly, -2.0, 1.0)
    assert np.linalg.norm(rem_fast) < 1e-14
    assert np.linalg.norm(rem_eft) < 1e-15


def test_bini_scaling_and_newton_polygon():
    poly = np.poly([1.0, 2.0, 3.0, 4.0])
    rho = compute_optimal_scale(poly)
    assert rho > 0
    blocks = newton_polygon_initial_blocks(poly)
    assert blocks.shape == (2, 2)


def test_quadruple_root_and_complex_conjugate():
    # P(x) = (x - 1)^4 * (x^2 + 1)
    poly = np.convolve(np.poly([1.0, 1.0, 1.0, 1.0]), [1.0, 0.0, 1.0])
    blocks, back_err, iters, is_odd, backend = mbc_solve_hpc(poly, tol=1e-13)
    assert not is_odd
    assert blocks.shape == (3, 2)
    assert back_err < 1e-12
    assert iters < 1500


def test_triple_complex_roots():
    # (x^2 + 1)^3
    poly = np.poly([1j, -1j] * 3).real
    blocks, back_err, iters, is_odd, _ = mbc_solve_hpc(poly, tol=1e-12)
    assert not is_odd
    assert blocks.shape == (3, 2)
    assert back_err < 1e-11


def test_odd_degree_polynomial():
    # P(x) = (x - 2)(x - 3)(x - 4) -> degré 3 (impair)
    poly = np.poly([2.0, 3.0, 4.0])
    blocks, back_err, _, is_odd, _ = mbc_solve_hpc(poly, tol=1e-13)
    assert is_odd
    assert blocks.shape == (2, 2)
    assert back_err < 1e-13


def test_high_degree_c99_openmp_path():
    # Polynôme de degré 24 (déclenche le chemin FFT + C99-OpenMP)
    rng = np.random.default_rng(123)
    roots = rng.uniform(-1.5, 1.5, size=24)
    poly = np.poly(roots)
    blocks, back_err, _, is_odd, backend = mbc_solve_hpc(poly, tol=1e-12)
    assert not is_odd
    assert blocks.shape == (12, 2)
    assert back_err < 1e-11
    assert backend in ("C99-OpenMP", "NumPy-EFT")


def test_zero_leading_coeff_raises():
    with pytest.raises(ValueError):
        mbc_solve_hpc([0.0, 1.0, -1.0])
