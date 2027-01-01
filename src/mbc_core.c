#include <math.h>
#include <stddef.h>
#include <omp.h>

#if defined(_MSC_VER)
  #define MBC_EXPORT __declspec(dllexport)
#else
  #define MBC_EXPORT __attribute__((visibility("default")))
#endif

#define SPLIT_CONST 134217729.0

static inline void two_sum(double a, double b, double *s, double *e) {
    double sum = a + b;
    double v = sum - a;
    *e = (a - (sum - v)) + (b - v);
    *s = sum;
}

static inline void two_prod(double a, double b, double *p, double *e) {
    double prod = a * b;
    double ca = SPLIT_CONST * a;
    double ah = ca - (ca - a);
    double al = a - ah;
    double cb = SPLIT_CONST * b;
    double bh = cb - (cb - b);
    double bl = b - bh;
    *e = ((ah * bh - prod) + ah * bl + al * bh) + al * bl;
    *p = prod;
}

MBC_EXPORT void mbc_poly_mod_quad_fast(
    const double *poly, int len_poly,
    double S, double P,
    double *out_r1, double *out_r0
) {
    double r0 = 0.0, r1 = 0.0;
    for (int i = 0; i < len_poly; ++i) {
        double new_r0 = poly[i] - S * r0 - P * r1;
        r1 = r0;
        r0 = new_r0;
    }
    *out_r1 = r1;
    *out_r0 = r0;
}

MBC_EXPORT void mbc_poly_mod_quad_eft(
    const double *poly, int len_poly,
    double S, double P,
    double *out_r1, double *out_r0
) {
    double r0 = 0.0, e0 = 0.0;
    double r1 = 0.0, e1 = 0.0;
    for (int i = 0; i < len_poly; ++i) {
        double p_s, err_ps, p_p, err_pp, s1, err_s1, new_r0, err_s2;
        two_prod(-S, r0, &p_s, &err_ps);
        two_prod(-P, r1, &p_p, &err_pp);
        two_sum(poly[i], p_s, &s1, &err_s1);
        two_sum(s1, p_p, &new_r0, &err_s2);

        double new_e0 = err_s1 + err_s2 + err_ps + err_pp - S * e0 - P * e1;
        two_sum(new_r0, new_e0, &new_r0, &new_e0);

        r1 = r0; e1 = e0;
        r0 = new_r0; e0 = new_e0;
    }
    *out_r1 = r1 + e1;
    *out_r0 = r0 + e0;
}

MBC_EXPORT void mbc_compute_all_deltas_omp(
    const double *blocks,
    int m_act,
    const double *E,
    int len_E,
    const double *all_Qj,
    int len_Q,
    double alpha,
    double eps_r,
    double mu_t,
    double rel_err,
    double *out_deltas
) {
    int use_eft = (rel_err <= 1e-8) ? 1 : 0;

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < m_act; ++j) {
        double Sj = blocks[2 * j];
        double Pj = blocks[2 * j + 1];
        const double *Qj = all_Qj + (size_t)j * (size_t)len_Q;

        double rj_1 = 0.0, rj_0 = 0.0;
        if (use_eft) mbc_poly_mod_quad_eft(E, len_E, Sj, Pj, &rj_1, &rj_0);
        else         mbc_poly_mod_quad_fast(E, len_E, Sj, Pj, &rj_1, &rj_0);

        double q_r1 = 0.0, q_r0 = 0.0;
        if (use_eft) mbc_poly_mod_quad_eft(Qj, len_Q, Sj, Pj, &q_r1, &q_r0);
        else         mbc_poly_mod_quad_fast(Qj, len_Q, Sj, Pj, &q_r1, &q_r0);

        double xq_r1 = q_r0 - Sj * q_r1;
        double xq_r0 = -Pj * q_r1;

        double det_J = xq_r1 * q_r0 - q_r1 * xq_r0;
        double gamma_j = (alpha / (1e-2 + fabs(det_J))) * fmin(1.0, rel_err * rel_err);

        double g0 = 0.0, g1 = 0.0;
        double h00 = 0.0, h01 = 0.0, h11 = 0.0;
        for (int k = 0; k < m_act; ++k) {
            if (k == j) continue;
            double d0 = Sj - blocks[2 * k];
            double d1 = Pj - blocks[2 * k + 1];
            double denom = d0 * d0 + d1 * d1 + eps_r;
            double inv_d2 = 1.0 / (denom * denom);
            double inv_d3 = inv_d2 / denom;

            g0 += -2.0 * d0 * inv_d2;
            g1 += -2.0 * d1 * inv_d2;

            h00 += -2.0 * inv_d2 + 8.0 * d0 * d0 * inv_d3;
            h01 += 8.0 * d0 * d1 * inv_d3;
            h11 += -2.0 * inv_d2 + 8.0 * d1 * d1 * inv_d3;
        }

        double tr = h00 + h11;
        double disc = hypot(h00 - h11, 2.0 * h01);
        double l1 = 0.5 * (tr + disc);
        double l2 = 0.5 * (tr - disc);
        double hp00 = 0.0, hp01 = 0.0, hp11 = 0.0;
        if (l1 > 0.0 || l2 > 0.0) {
            double p1 = (l1 > 0.0) ? l1 : 0.0;
            double p2 = (l2 > 0.0) ? l2 : 0.0;
            if (disc > 1e-18) {
                double c = 0.5 * (1.0 + (h00 - h11) / disc);
                double s2 = 1.0 - c;
                double cs = h01 / disc;
                hp00 = p1 * c + p2 * s2;
                hp11 = p1 * s2 + p2 * c;
                hp01 = (p1 - p2) * cs;
            } else {
                hp00 = p1;
                hp11 = p1;
            }
        }

        double reg = fmax(mu_t, 1e-12);
        double a00 = xq_r1 * xq_r1 + xq_r0 * xq_r0 + gamma_j * hp00 + reg;
        double a01 = xq_r1 * q_r1 + xq_r0 * q_r0 + gamma_j * hp01;
        double a11 = q_r1 * q_r1 + q_r0 * q_r0 + gamma_j * hp11 + reg;

        double rhs0 = (xq_r1 * rj_1 + xq_r0 * rj_0) - gamma_j * g0;
        double rhs1 = (q_r1 * rj_1 + q_r0 * rj_0) - gamma_j * g1;

        double det_A = a00 * a11 - a01 * a01;
        if (!isfinite(det_A) || fabs(det_A) < 1e-28) {
            out_deltas[2 * j] = 0.0;
            out_deltas[2 * j + 1] = 0.0;
        } else {
            double dS = (a11 * rhs0 - a01 * rhs1) / det_A;
            double dP = (a00 * rhs1 - a01 * rhs0) / det_A;
            /* Limitation de pas pour éviter toute explosion numérique */
            double norm_d = hypot(dS, dP);
            if (norm_d > 2.0) {
                dS *= (2.0 / norm_d);
                dP *= (2.0 / norm_d);
            }
            out_deltas[2 * j]     = isfinite(dS) ? dS : 0.0;
            out_deltas[2 * j + 1] = isfinite(dP) ? dP : 0.0;
        }
    }
}
