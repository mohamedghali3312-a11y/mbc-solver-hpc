def mbc_solve_hpc(
    P_coeffs,
    max_iter: int = 2500,
    tol: float = 1e-13,
    fft_threshold: int = 64,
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
    active = newton_polygon_initial_blocks(P_curr)
    if is_odd and len(active) > 0:
        active[-1, 1] = 0.0  # Initialise le bloc final avec P = 0 pour la racine nulle ajoutée

    locked = []
    c_lib = get_mbc_c_core() if use_c_core else None
    backend = "C99-OpenMP" if c_lib is not None else "NumPy-EFT"
    use_fft = (n >= fft_threshold)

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
        if use_fft and rel_err < 1e-10:
            use_fft = False

        alpha = 0.25 / m_act
        eps_r = min(1e-2, 0.1 * rel_err) + 1e-6
        mu_t = min(1e-2, 0.05 * (rel_err ** 2)) + 1e-13

        if use_fft:
            if c_lib is not None:
                deltas = compute_deltas_c99(c_lib, active, E, all_Qj, alpha, eps_r, mu_t, rel_err)
            else:
                deltas = np.array([
                    _solve_block_step_py(j, active, E, all_Qj[j], alpha, eps_r, mu_t, rel_err)
                    for j in range(m_act)
                ])
            step = 1.0
            for _ in range(12):
                cand = active + step * deltas
                cand_prod, _ = compute_all_Qj_fast(cand)
                cand_err = np.linalg.norm(P_curr - cand_prod)
                if np.isfinite(cand_err) and cand_err < norm_E:
                    break
                step *= 0.5
            active += step * deltas
        else:
            for j in range(m_act):
                Qj = poly_mul_all_direct([active[k] for k in range(m_act) if k != j])
                delta = _solve_block_step_py(j, active, E, Qj, alpha, eps_r, mu_t, rel_err)
                step = 1.0
                norm_Ec = np.linalg.norm(E)
                for _ in range(12):
                    cand_p = np.convolve(Qj, [1.0, active[j, 0] + step * delta[0], active[j, 1] + step * delta[1]])
                    cand_err = np.linalg.norm(P_curr - cand_p)
                    if np.isfinite(cand_err) and cand_err < norm_Ec:
                        break
                    step *= 0.5
                active[j] += step * delta
                E = P_curr - poly_mul_all_direct(active)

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
    blocks[:, 0] *= rho
    blocks[:, 1] *= rho ** 2
    back_err = np.linalg.norm(P_orig - poly_mul_all_direct(blocks)) / np.linalg.norm(P_orig)
    return blocks, back_err, t + 1, is_odd, backend
