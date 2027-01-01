import numpy as np
from mbc_c_bridge import get_mbc_c_core, compute_deltas_c99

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

def poly_div_quad_exact(poly: np.ndarray, S: float, P: float) -> np.ndarray:
    n = len(poly) - 1
    q = np.zeros(n - 1)
    rem = poly.copy()
    for i in range(n - 1):
        c = rem[i]
        q[i] = c
        rem[i + 1] -= S * c
        rem[i + 2] -= P * c
    return q

def poly_mul_fft(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    len1, len2 = len(p1), len(p2)
    if len1 + len2 < 64:
        return np.convolve(p1, p2)
    n_out = len1 + len2 - 1
    n_fft = 1 << (n_out - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(p1, n=n_fft) * np.fft.rfft(p2, n=n_fft), n=n_fft)[:n_out]

def compute_all_Qj_fast(blocks: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    levels = [[np.array([1.0, S, P]) for S, P in blocks]]
    while len(levels[-1]) > 1:
        curr = levels[-1]
        levels.append([
            poly_mul_fft(curr[i], curr[i + 1]) if i + 1 < len(curr) else curr[i]
            for i in range(0, len(curr), 2)
        ])
    P_prod = levels[-1][0]
    ext = [np.array([1.0])]
    for lvl_idx in range(len(levels) - 2, -1, -1):
        curr = levels[lvl_idx]
        nxt_ext = []
        for i, p_ext in enumerate(ext):
            if 2 * i + 1 < len(curr):
                nxt_ext.append(poly_mul_fft(p_ext, curr[2 * i + 1]))
                nxt_ext.append(poly_mul_fft(p_ext, curr[2 * i]))
            else:
                nxt_ext.append(p_ext)
        ext = nxt_ext
    return P_prod, ext

def compute_optimal_scale(P_unitaire: np.ndarray) -> float:
    n = len(P_unitaire) - 1
    ratios = [abs(P_unitaire[k]) ** (1.0 / k) for k in range(1, n + 1) if abs(P_unitaire[k]) > 1e-30]
    if not ratios:
        return 1.0
    return float(np.clip(np.exp(np.mean(np.log(ratios))), 1e-8, 1e8))

def newton_polygon_initial_blocks(P_unitaire: np.ndarray, seed_shift: float = 0.0) -> np.ndarray:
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
        r_j = r_avg * (1.0 + 0.12 * np.cos(2.0 * np.pi * j / m + seed_shift))
        theta_j = np.pi * (j + 0.37) / m + 0.21 + seed_shift
        blocks[j, 0] = -2.0 * r_j * np.cos(theta_j)
        blocks[j, 1] = r_j ** 2
    return blocks

def repulsion_grad_hess_pos(j: int, blocks: np.ndarray, eps_r: float) -> tuple[np.ndarray, np.ndarray]:
    Sj, Pj = blocks[j]
    grad, H = np.zeros(2), np.zeros((2, 2))
    for k, (Sk, Pk) in enumerate(blocks):
        if k == j:
            continue
        d = np.array([Sj - Sk, Pj - Pk])
        denom = np.dot(d, d) + eps_r
        grad += -2.0 * d / (denom ** 2)
        H += (-2.0 * np.eye(2) / (denom ** 2)) + (8.0 * np.outer(d, d) / (denom ** 3))
    H = 0.5 * (H + H.T)
    w, v = np.linalg.eigh(H)
    return grad, v @ np.diag(np.maximum(w, 0.0)) @ v.T

def _solve_block_step_py(j, blocks, E, Qj, alpha, eps_r, mu_t, rel_err):
    Sj, Pj = blocks[j]
    mod_fn = poly_mod_quad_eft if rel_err <= 1e-8 else poly_mod_quad_fast
    Rj = mod_fn(E, Sj, Pj)
    Jj = np.column_stack([mod_fn(np.append(Qj, 0.0), Sj, Pj), mod_fn(Qj, Sj, Pj)])
    gamma_j = (alpha / (1e-2 + abs(np.linalg.det(Jj)))) * min(1.0, rel_err ** 3)
    g_phi, H_pos = repulsion_grad_hess_pos(j, blocks, eps_r)
    A_star = Jj.T @ Jj + gamma_j * H_pos + max(mu_t, 1e-12) * np.eye(2)
    rhs = (Jj.T @ Rj) - gamma_j * g_phi
    delta, _, _, _ = np.linalg.lstsq(A_star, rhs, rcond=None)
    norm_d = np.linalg.norm(delta)
    if norm_d > 2.0:
        delta *= (2.0 / norm_d)
    return delta

def _run_annealing_pass(P_curr, init_blocks, max_iter, tol, fft_threshold, enable_deflation, c_lib):
    active = init_blocks.copy()
    locked = []
    n = len(P_curr) - 1
    use_fft = (n >= fft_threshold) and (c_lib is not None)

    for t in range(max_iter):
        m_act = len(active)
        if m_act == 0:
            break
        norm_P = np.linalg.norm(P_curr)
        P_prod, all_Qj = compute_all_Qj_fast(active) if use_fft else (poly_mul_all_direct(active), None)
        E = P_curr - P_prod
        norm_E = np.linalg.norm(E)
        rel_err = norm_E / norm_P
        if rel_err < tol:
            break
        if use_fft and rel_err < 1e-9:
            use_fft = False

        alpha = 0.15 / m_act
        eps_r = min(1e-2, 0.1 * rel_err) + 1e-5
        mu_t = min(1e-2, 0.05 * (rel_err ** 2)) + 1e-13

        if use_fft:
            deltas = compute_deltas_c99(c_lib, active, E, all_Qj, alpha, eps_r, mu_t, rel_err)
            step = 1.0
            accepted = False
            for _ in range(14):
                cand = active + step * deltas
                cand_prod, _ = compute_all_Qj_fast(cand)
                cand_err = np.linalg.norm(P_curr - cand_prod)
                if np.isfinite(cand_err) and cand_err < norm_E:
                    active = cand
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                use_fft = False
        else:
            for j in range(m_act):
                Qj = poly_mul_all_direct([active[k] for k in range(m_act) if k != j])
                delta = _solve_block_step_py(j, active, E, Qj, alpha, eps_r, mu_t, rel_err)
                step = 1.0
                norm_Ec = np.linalg.norm(E)
                for _ in range(14):
                    cand_p = np.convolve(Qj, [1.0, active[j, 0] + step * delta[0], active[j, 1] + step * delta[1]])
                    cand_err = np.linalg.norm(P_curr - cand_p)
                    if np.isfinite(cand_err) and cand_err < norm_Ec:
                        active[j] += step * delta
                        E = P_curr - poly_mul_all_direct(active)
                        break
                    step *= 0.5

        if enable_deflation and rel_err < 1e-6 and m_act > 1:
            keep = []
            for j in range(m_act):
                Sj, Pj = active[j]
                r_loc = np.linalg.norm(poly_mod_quad_fast(P_curr, Sj, Pj)) / norm_P
                d_min = min(np.linalg.norm(active[j] - active[k]) for k in range(m_act) if k != j)
                if r_loc < 1e-14 and d_min > 1e-2 and len(P_curr) - 1 >= 4:
                    locked.append(active[j].copy())
                    P_curr = poly_div_quad_exact(P_curr, Sj, Pj)
                else:
                    keep.append(active[j])
            active = np.array(keep) if len(keep) > 0 else np.empty((0, 2))

    blocks = np.vstack([locked, active]) if len(locked) > 0 else active
    return blocks, t + 1

def mbc_solve_hpc(
    P_coeffs,
    max_iter: int = 2500,
    tol: float = 1e-13,
    fft_threshold: int = 8,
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

    candidates = []
    total_iters = 0
    for seed_shift in (0.0, 0.73, 1.91):
        init_blocks = newton_polygon_initial_blocks(P_curr, seed_shift=seed_shift)
        blocks, iters = _run_annealing_pass(
            P_curr, init_blocks, max_iter, tol, fft_threshold, enable_deflation, c_lib
        )
        total_iters += iters
        scaled_blocks = blocks.copy()
        scaled_blocks[:, 0] *= rho
        scaled_blocks[:, 1] *= rho ** 2
        back_err = float(np.linalg.norm(P_orig - poly_mul_all_direct(scaled_blocks)) / np.linalg.norm(P_orig))
        best_err, best_blocks = min(candidates, key=lambda item: item[0])
        return best_blocks, best_err, total_iters, is_odd, backend

        candidates.append((back_err, scaled_blocks))

