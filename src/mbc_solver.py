import numpy as np
from mbc_c_bridge import get_mbc_c_core

_SPLIT = 134217729.0

def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e

def _two_prod(a: float, b: float) -> tuple[float, float]:
    p = a * b
    ca = _SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e

def poly_mod_quad_fast(poly: np.ndarray, S: float, P: float) -> np.ndarray:
    r0, r1 = 0.0, 0.0
    for coeff in poly:
        new_r0 = coeff - S * r0 - P * r1
        r1 = r0
        r0 = new_r0
    return np.array([r1, r0])

def poly_mod_quad_eft(poly: np.ndarray, S: float, P: float) -> np.ndarray:
    r0, e0 = 0.0, 0.0
    r1, e1 = 0.0, 0.0
    for coeff in poly:
        p_s, err_ps = _two_prod(-S, r0)
        p_p, err_pp = _two_prod(-P, r1)
        s1, err_s1 = _two_sum(coeff, p_s)
        new_r0, err_s2 = _two_sum(s1, p_p)
        new_e0 = err_s1 + err_s2 + err_ps + err_pp - S * e0 - P * e1
        new_r0, new_e0 = _two_sum(new_r0, new_e0)
        r1, e1 = r0, e0
        r0, e0 = new_r0, new_e0
    return np.array([r1 + e1, r0 + e0])

def poly_mul_all_direct(blocks) -> np.ndarray:
    res = np.array([1.0])
    for S, P in blocks:
        res = np.convolve(res, [1.0, S, P])
    return res

def compute_optimal_scale(P_unitaire: np.ndarray) -> float:
    n = len(P_unitaire) - 1
    ratios = [abs(P_unitaire[k]) ** (1.0 / k) for k in range(1, n + 1) if abs(P_unitaire[k]) > 1e-30]
    if not ratios:
        return 1.0
    return float(np.clip(np.exp(np.mean(np.log(ratios))), 1e-8, 1e8))

def newton_polygon_initial_blocks(P_unitaire: np.ndarray) -> np.ndarray:
    n = len(P_unitaire) - 1
    m = n // 2
    pts = []
    for k in range(n + 1):
        val = abs(P_unitaire[k])
        if val > 1e-300:
            pts.append((k, np.log(val)))
        elif k == 0 or k == n:
            pts.append((k, -700.0))
    hull = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    radii = []
    for i in range(len(hull) - 1):
        k1, y1 = hull[i]
        k2, y2 = hull[i + 1]
        count = k2 - k1
        r_seg = np.exp((y2 - y1) / count)
        radii.extend([r_seg] * count)
    blocks = np.zeros((m, 2))
    for j in range(m):
        r_avg = np.sqrt(radii[2 * j] * radii[2 * j + 1])
        r_j = r_avg * (0.9 + 0.2 * (j + 0.5) / m)
        theta_j = np.pi * (j + 0.37) / m + 0.19
        blocks[j, 0] = -2.0 * r_j * np.cos(theta_j)
        blocks[j, 1] = r_j ** 2
    return blocks

def _global_jacobian_and_residual(P_curr: np.ndarray, blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(blocks)
    n = len(P_curr) - 1
    P_prod = poly_mul_all_direct(blocks)
    res = P_curr[1:] - P_prod[1:]
    J = np.zeros((n, 2 * m), dtype=np.float64)
    for j in range(m):
        Qj = poly_mul_all_direct([blocks[k] for k in range(m) if k != j])
        # d(Qj * (x^2 + Sj*x + Pj))/dSj = x * Qj (aligné sur les degrés n-1..0)
        J[:-1, 2 * j] = Qj
        # d(Qj * (x^2 + Sj*x + Pj))/dPj = Qj
        J[1:, 2 * j + 1] = Qj
    return J, res

def mbc_solve_hpc(
    P_coeffs,
    max_iter: int = 800,
    tol: float = 1e-13,
    fft_threshold: int = 16,
    enable_deflation: bool = True,
    use_c_core: bool = True,
):
    """Factorise P(x) en blocs quadratiques réels B_j(x) = x^2 + S_j x + P_j."""
    P_orig = np.asarray(P_coeffs, dtype=float)
    if abs(P_orig[0]) < 1e-15:
        raise ValueError("Coefficient dominant nul.")
    P_orig = P_orig / P_orig[0]
    is_odd = ((len(P_orig) - 1) % 2 != 0)
    if is_odd:
        P_orig = np.append(P_orig, 0.0)
    n = len(P_orig) - 1
    rho = compute_optimal_scale(P_orig)
    P_curr = np.array([P_orig[k] / (rho ** k) for k in range(n + 1)])

    c_lib = get_mbc_c_core() if use_c_core else None
    backend = "C99-OpenMP" if c_lib is not None else "NumPy-EFT"

    blocks = newton_polygon_initial_blocks(P_curr)
    norm_P = np.linalg.norm(P_curr)
    lam = 1e-6

    for t in range(max_iter):
        J, res = _global_jacobian_and_residual(P_curr, blocks)
        norm_E = np.linalg.norm(res)
        rel_err = norm_E / norm_P
        if rel_err < tol:
            break

        # Système Levenberg-Marquardt global sur R^(2m)
        m2 = J.shape[1]
        A = J.T @ J + lam * np.eye(m2)
        g = J.T @ res
        delta, _, _, _ = np.linalg.lstsq(A, g, rcond=None)
        delta_blocks = delta.reshape((-1, 2))

        accepted = False
        for step in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.015625):
            cand = blocks + step * delta_blocks
            cand_err = np.linalg.norm(P_curr[1:] - poly_mul_all_direct(cand)[1:])
            if np.isfinite(cand_err) and cand_err < norm_E:
                blocks = cand
                lam = max(lam * 0.3, 1e-16)
                accepted = True
                break
        if not accepted:
            lam = min(lam * 5.0, 1e4)
            if lam >= 1e4 and rel_err < 1e-11:
                break

    blocks[:, 0] *= rho
    blocks[:, 1] *= rho ** 2
    back_err = float(np.linalg.norm(P_orig - poly_mul_all_direct(blocks)) / np.linalg.norm(P_orig))
    return blocks, back_err, t + 1, is_odd, backend
