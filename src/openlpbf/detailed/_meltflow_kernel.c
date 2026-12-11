/* Time loop of the flat-surface melt-pool flow solver (see meltflow.py for the model).
 *
 * Same scheme as the numpy implementation: staggered grid, first-order upwind advection, explicit diffusion,
 * conjugate-gradient pressure projection restricted to the liquid cells, enthalpy energy equation.
 * Arrays are C-ordered: cells (nx, ny, nz), u (nx+1, ny, nz), v (nx, ny+1, nz), w (nx, ny, nz+1).
 * z index 0 is the top surface, y index 0 the symmetry plane, the beam moves toward +x.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int nx, ny, nz, src_i;
    double dx, dt_diff, nu, rho, dg, Tm, q0, sigma, shift_every, H_pre, c_surf, lv_m_r, evap_coeff;
    int evaporation;
    /* uniform lookup tables */
    int nH; double H0, dH; const double *T_of_H;
    int nT; double T0, dT; const double *k_of_T, *psat_of_T, *qev_of_T;
} Params;

static inline double lookup(const double *tab, int n, double x0, double dx, double x) {
    double s = (x - x0) / dx;
    if (s <= 0.0) return tab[0];
    if (s >= n - 1) return tab[n - 1];
    int i = (int)s;
    double f = s - i;
    return tab[i] + f * (tab[i + 1] - tab[i]);
}

#define C(i, j, k) ((((size_t)(i)) * ny + (j)) * nz + (k))
#define U(i, j, k) ((((size_t)(i)) * ny + (j)) * nz + (k))
#define V(i, j, k) ((((size_t)(i)) * (ny + 1) + (j)) * nz + (k))
#define W(i, j, k) ((((size_t)(i)) * ny + (j)) * (nz + 1) + (k))
static inline int clampi(int a, int lo, int hi) { return a < lo ? lo : (a > hi ? hi : a); }

/* state[0]=t, [1]=t_shift, [2]=steps; out[0]=vmax(faces), [1]=evap_power, [2]=p_recoil_max, [3]=cg iterations (total)
 * Advances until t >= t_target. Returns 0, or 1 if the fields became non-finite. */
int meltflow_advance(const Params *p, double *H, double *T, double *u, double *v, double *w, double *phi,
                     double *state, double t_target, double *out)
{
    const int nx = p->nx, ny = p->ny, nz = p->nz;
    const double dx = p->dx, nu = p->nu;
    const size_t nc = (size_t)nx * ny * nz, nu_ = (size_t)(nx + 1) * ny * nz, nv_ = (size_t)nx * (ny + 1) * nz,
                 nw_ = (size_t)nx * ny * (nz + 1);
    double *us = malloc(nu_ * sizeof(double)), *vs = malloc(nv_ * sizeof(double)), *ws = malloc(nw_ * sizeof(double));
    double *kc = malloc(nc * sizeof(double)), *dHc = malloc(nc * sizeof(double));
    int *map = malloc(nc * sizeof(int)), *cells = NULL, *nb = NULL;
    double *cv[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    long cap = 0;
    char *liq = malloc(nc);
    double t = state[0], t_shift = state[1], steps = state[2];
    double evap_power = 0.0, p_recoil_max = 0.0, vmax = 0.0, cg_total = 0.0;
    int bad = 0;

    while (t < t_target && !bad) {
        long n_liq = 0;
        #pragma omp parallel for reduction(+:n_liq)
        for (size_t c = 0; c < nc; c++) {
            T[c] = lookup(p->T_of_H, p->nH, p->H0, p->dH, H[c]);
            liq[c] = T[c] > p->Tm;
            n_liq += liq[c];
        }
        vmax = 0.0;
        #pragma omp parallel for reduction(max:vmax)
        for (size_t a = 0; a < nu_; a++) { double s = fabs(u[a]); if (s > vmax) vmax = s; }
        #pragma omp parallel for reduction(max:vmax)
        for (size_t a = 0; a < nv_; a++) { double s = fabs(v[a]); if (s > vmax) vmax = s; }
        #pragma omp parallel for reduction(max:vmax)
        for (size_t a = 0; a < nw_; a++) { double s = fabs(w[a]); if (s > vmax) vmax = s; }
        if (!(vmax < 1e6)) { bad = 1; break; }
        double dt = p->dt_diff, dt_adv = 0.3 * dx / (vmax > 1e-9 ? vmax : 1e-9);
        if (dt_adv < dt) dt = dt_adv;
        const double frac = t_shift / p->shift_every;

        if (n_liq >= 8 && (p->dg != 0.0 || vmax > 0.0)) {
            const double idx2 = 1.0 / (dx * dx), mar = p->dg / dx / (p->rho * dx);
            /* ---- momentum: provisional velocities on open faces, zero elsewhere ---- */
            #pragma omp parallel for
            for (int i = 0; i <= nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = U(i, j, k);
                        if (i == 0 || i == nx || !(liq[C(i - 1, j, k)] && liq[C(i, j, k)])) { us[a] = 0.0; continue; }
                        int jm = clampi(j - 1, 0, ny - 1), jp = clampi(j + 1, 0, ny - 1);
                        int km = clampi(k - 1, 0, nz - 1), kp = clampi(k + 1, 0, nz - 1);
                        double f = u[a], fxm = u[U(i - 1, j, k)], fxp = u[U(i + 1, j, k)];
                        double fym = u[U(i, jm, k)], fyp = u[U(i, jp, k)], fzm = u[U(i, j, km)], fzp = u[U(i, j, kp)];
                        double va = 0.25 * (v[V(i, j + 1, k)] + v[V(i, j, k)] + v[V(i - 1, j + 1, k)] + v[V(i - 1, j, k)]);
                        double wa = 0.25 * (w[W(i, j, k + 1)] + w[W(i, j, k)] + w[W(i - 1, j, k + 1)] + w[W(i - 1, j, k)]);
                        double du = nu * (fxp + fxm + fyp + fym + fzp + fzm - 6.0 * f) * idx2
                                    - (f > 0 ? f - fxm : fxp - f) / dx * f
                                    - (va > 0 ? f - fym : fyp - f) / dx * va
                                    - (wa > 0 ? f - fzm : fzp - f) / dx * wa;
                        if (k == 0) du += mar * (T[C(i, j, 0)] - T[C(i - 1, j, 0)]);
                        us[a] = f + dt * du;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j <= ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = V(i, j, k);
                        if (j == 0 || j == ny || !(liq[C(i, j - 1, k)] && liq[C(i, j, k)])) { vs[a] = 0.0; continue; }
                        int im = clampi(i - 1, 0, nx - 1), ip = clampi(i + 1, 0, nx - 1);
                        int km = clampi(k - 1, 0, nz - 1), kp = clampi(k + 1, 0, nz - 1);
                        double f = v[a], fxm = v[V(im, j, k)], fxp = v[V(ip, j, k)];
                        double fym = v[V(i, j - 1, k)], fyp = v[V(i, j + 1, k)], fzm = v[V(i, j, km)], fzp = v[V(i, j, kp)];
                        double ua = 0.25 * (u[U(i + 1, j, k)] + u[U(i, j, k)] + u[U(i + 1, j - 1, k)] + u[U(i, j - 1, k)]);
                        double wa = 0.25 * (w[W(i, j, k + 1)] + w[W(i, j, k)] + w[W(i, j - 1, k + 1)] + w[W(i, j - 1, k)]);
                        double dv = nu * (fxp + fxm + fyp + fym + fzp + fzm - 6.0 * f) * idx2
                                    - (ua > 0 ? f - fxm : fxp - f) / dx * ua
                                    - (f > 0 ? f - fym : fyp - f) / dx * f
                                    - (wa > 0 ? f - fzm : fzp - f) / dx * wa;
                        if (k == 0) dv += mar * (T[C(i, j, 0)] - T[C(i, j - 1, 0)]);
                        vs[a] = f + dt * dv;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k <= nz; k++) {
                        size_t a = W(i, j, k);
                        if (k == 0 || k == nz || !(liq[C(i, j, k - 1)] && liq[C(i, j, k)])) { ws[a] = 0.0; continue; }
                        int im = clampi(i - 1, 0, nx - 1), ip = clampi(i + 1, 0, nx - 1);
                        int jm = clampi(j - 1, 0, ny - 1), jp = clampi(j + 1, 0, ny - 1);
                        double f = w[a], fxm = w[W(im, j, k)], fxp = w[W(ip, j, k)];
                        double fym = w[W(i, jm, k)], fyp = w[W(i, jp, k)], fzm = w[W(i, j, k - 1)], fzp = w[W(i, j, k + 1)];
                        double ua = 0.25 * (u[U(i + 1, j, k)] + u[U(i, j, k)] + u[U(i + 1, j, k - 1)] + u[U(i, j, k - 1)]);
                        double va = 0.25 * (v[V(i, j + 1, k)] + v[V(i, j, k)] + v[V(i, j + 1, k - 1)] + v[V(i, j, k - 1)]);
                        double dw = nu * (fxp + fxm + fyp + fym + fzp + fzm - 6.0 * f) * idx2
                                    - (ua > 0 ? f - fxm : fxp - f) / dx * ua
                                    - (va > 0 ? f - fym : fyp - f) / dx * va
                                    - (f > 0 ? f - fzm : fzp - f) / dx * f;
                        ws[a] = f + dt * dw;
                    }
            /* ---- projection: (degree - offdiag) phi = -div * dx on the liquid cells, Jacobi-preconditioned CG.
                    Works on a compact list of the liquid cells, so its cost follows the pool, not the domain. ---- */
            {
                const long n = n_liq;
                if (n > cap) {
                    cap = n + n / 4 + 64;
                    cells = realloc(cells, cap * sizeof(int)); nb = realloc(nb, 6 * cap * sizeof(int));
                    for (int a = 0; a < 6; a++) cv[a] = realloc(cv[a], cap * sizeof(double));
                }
                double *x = cv[0], *rr_ = cv[1], *zz = cv[2], *dd = cv[3], *qq = cv[4], *dg_ = cv[5];
                long m = 0;
                for (size_t c = 0; c < nc; c++) if (liq[c]) { map[c] = (int)m; cells[m++] = (int)c; }
                double bb = 0.0, rz = 0.0, rr = 0.0;
                #pragma omp parallel for reduction(+:bb, rz, rr)
                for (long a = 0; a < n; a++) {
                    size_t c = (size_t)cells[a];
                    int k = (int)(c % nz), j = (int)((c / nz) % ny), i = (int)(c / ((size_t)ny * nz));
                    int *e = nb + 6 * a;
                    e[0] = (i > 0 && liq[C(i - 1, j, k)]) ? map[C(i - 1, j, k)] : -1;
                    e[1] = (i < nx - 1 && liq[C(i + 1, j, k)]) ? map[C(i + 1, j, k)] : -1;
                    e[2] = (j > 0 && liq[C(i, j - 1, k)]) ? map[C(i, j - 1, k)] : -1;
                    e[3] = (j < ny - 1 && liq[C(i, j + 1, k)]) ? map[C(i, j + 1, k)] : -1;
                    e[4] = (k > 0 && liq[C(i, j, k - 1)]) ? map[C(i, j, k - 1)] : -1;
                    e[5] = (k < nz - 1 && liq[C(i, j, k + 1)]) ? map[C(i, j, k + 1)] : -1;
                    double b = -((us[U(i + 1, j, k)] - us[U(i, j, k)]) + (vs[V(i, j + 1, k)] - vs[V(i, j, k)])
                                 + (ws[W(i, j, k + 1)] - ws[W(i, j, k)])) * dx;
                    double pc = phi[c], ap = 0.0, dgr = 0.0;
                    if (e[0] >= 0) { ap += pc - phi[C(i - 1, j, k)]; dgr += 1; }
                    if (e[1] >= 0) { ap += pc - phi[C(i + 1, j, k)]; dgr += 1; }
                    if (e[2] >= 0) { ap += pc - phi[C(i, j - 1, k)]; dgr += 1; }
                    if (e[3] >= 0) { ap += pc - phi[C(i, j + 1, k)]; dgr += 1; }
                    if (e[4] >= 0) { ap += pc - phi[C(i, j, k - 1)]; dgr += 1; }
                    if (e[5] >= 0) { ap += pc - phi[C(i, j, k + 1)]; dgr += 1; }
                    dg_[a] = dgr > 1.0 ? dgr : 1.0;
                    x[a] = pc; rr_[a] = b - ap; zz[a] = rr_[a] / dg_[a]; dd[a] = zz[a];
                    bb += b * b; rz += rr_[a] * zz[a]; rr += rr_[a] * rr_[a];
                }
                const double tol2 = 1e-10 * bb;                  /* rtol 1e-5 on |r| / |b| */
                for (int it = 0; it < 400 && rr > tol2 && bb > 0.0; it++) {
                    double dq = 0.0;
                    #pragma omp parallel for reduction(+:dq)
                    for (long a = 0; a < n; a++) {
                        const int *e = nb + 6 * a;
                        double pc = dd[a], ap = 0.0;
                        for (int f = 0; f < 6; f++) if (e[f] >= 0) ap += pc - dd[e[f]];
                        qq[a] = ap; dq += pc * ap;
                    }
                    if (!(dq > 0.0)) break;
                    double alpha = rz / dq, rz_new = 0.0; rr = 0.0;
                    #pragma omp parallel for reduction(+:rz_new, rr)
                    for (long a = 0; a < n; a++) {
                        x[a] += alpha * dd[a]; rr_[a] -= alpha * qq[a]; zz[a] = rr_[a] / dg_[a];
                        rz_new += rr_[a] * zz[a]; rr += rr_[a] * rr_[a];
                    }
                    double beta = rz_new / rz; rz = rz_new;
                    #pragma omp parallel for
                    for (long a = 0; a < n; a++) dd[a] = zz[a] + beta * dd[a];
                    cg_total += 1.0;
                }
                double mean = 0.0;
                for (long a = 0; a < n; a++) mean += x[a];
                mean /= (double)n;
                memset(phi, 0, nc * sizeof(double));
                for (long a = 0; a < n; a++) phi[cells[a]] = x[a] - mean;
            }
            #pragma omp parallel for
            for (int i = 0; i <= nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = U(i, j, k);
                        u[a] = (i > 0 && i < nx && liq[C(i - 1, j, k)] && liq[C(i, j, k)])
                                   ? us[a] - (phi[C(i, j, k)] - phi[C(i - 1, j, k)]) / dx : 0.0;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j <= ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = V(i, j, k);
                        v[a] = (j > 0 && j < ny && liq[C(i, j - 1, k)] && liq[C(i, j, k)])
                                   ? vs[a] - (phi[C(i, j, k)] - phi[C(i, j - 1, k)]) / dx : 0.0;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k <= nz; k++) {
                        size_t a = W(i, j, k);
                        w[a] = (k > 0 && k < nz && liq[C(i, j, k - 1)] && liq[C(i, j, k)])
                                   ? ws[a] - (phi[C(i, j, k)] - phi[C(i, j, k - 1)]) / dx : 0.0;
                    }
        } else {
            memset(u, 0, nu_ * sizeof(double)); memset(v, 0, nv_ * sizeof(double)); memset(w, 0, nw_ * sizeof(double));
        }

        /* ---- energy ---- */
        #pragma omp parallel for
        for (size_t c = 0; c < nc; c++) kc[c] = lookup(p->k_of_T, p->nT, p->T0, p->dT, T[c]);
        double ev = 0.0, pr = 0.0;
        #pragma omp parallel for reduction(+:ev) reduction(max:pr)
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    size_t c = C(i, j, k);
                    double Tc = T[c], Hc = H[c], kk = kc[c], s = 0.0, vf, fl;
                    if (i > 0) { size_t n = C(i - 1, j, k); vf = u[U(i, j, k)];
                        fl = 0.5 * (kc[n] + kk) * (Tc - T[n]) / dx - vf * (vf > 0 ? H[n] : Hc); s -= fl; }
                    if (i < nx - 1) { size_t n = C(i + 1, j, k); vf = u[U(i + 1, j, k)];
                        fl = 0.5 * (kk + kc[n]) * (T[n] - Tc) / dx - vf * (vf > 0 ? Hc : H[n]); s += fl; }
                    if (j > 0) { size_t n = C(i, j - 1, k); vf = v[V(i, j, k)];
                        fl = 0.5 * (kc[n] + kk) * (Tc - T[n]) / dx - vf * (vf > 0 ? H[n] : Hc); s -= fl; }
                    if (j < ny - 1) { size_t n = C(i, j + 1, k); vf = v[V(i, j + 1, k)];
                        fl = 0.5 * (kk + kc[n]) * (T[n] - Tc) / dx - vf * (vf > 0 ? Hc : H[n]); s += fl; }
                    if (k > 0) { size_t n = C(i, j, k - 1); vf = w[W(i, j, k)];
                        fl = 0.5 * (kc[n] + kk) * (Tc - T[n]) / dx - vf * (vf > 0 ? H[n] : Hc); s -= fl; }
                    if (k < nz - 1) { size_t n = C(i, j, k + 1); vf = w[W(i, j, k + 1)];
                        fl = 0.5 * (kk + kc[n]) * (T[n] - Tc) / dx - vf * (vf > 0 ? Hc : H[n]); s += fl; }
                    if (k == 0) {
                        double xx = (i - p->src_i) * dx - frac * dx, yy = (j + 0.5) * dx;
                        double qs = p->q0 * exp(-(xx * xx + yy * yy) / (2.0 * p->sigma * p->sigma));
                        if (p->evaporation && Tc > p->Tm) {
                            double qe = p->evap_coeff * lookup(p->qev_of_T, p->nT, p->T0, p->dT, Tc);
                            double Tl = Tc > 300.0 ? Tc : 300.0;
                            qe = qe / (1.0 + qe * p->lv_m_r / (Tl * Tl) * dt / (p->c_surf * dx));
                            qs -= qe; ev += qe;
                            double ps = lookup(p->psat_of_T, p->nT, p->T0, p->dT, Tc);
                            if (ps > pr) pr = ps;
                        }
                        s += qs;
                    }
                    dHc[c] = s / dx;
                }
        evap_power = 2.0 * ev * dx * dx; p_recoil_max = 0.54 * pr;
        #pragma omp parallel for
        for (size_t c = 0; c < nc; c++) H[c] += dt * dHc[c];
        t += dt; t_shift += dt; steps += 1.0;
        if (t_shift >= p->shift_every) {          /* the beam advanced one cell: shift the window */
            const size_t sc = (size_t)ny * nz, sv = (size_t)(ny + 1) * nz, sw = (size_t)ny * (nz + 1);
            memmove(H, H + sc, (nc - sc) * sizeof(double));
            for (size_t a = nc - sc; a < nc; a++) H[a] = p->H_pre;
            memmove(u, u + sc, (nu_ - sc) * sizeof(double));
            for (size_t a = nu_ - sc; a < nu_; a++) u[a] = 0.0;
            for (size_t a = 0; a < sc; a++) u[a] = 0.0;
            memmove(v, v + sv, (nv_ - sv) * sizeof(double));
            for (size_t a = nv_ - sv; a < nv_; a++) v[a] = 0.0;
            memmove(w, w + sw, (nw_ - sw) * sizeof(double));
            for (size_t a = nw_ - sw; a < nw_; a++) w[a] = 0.0;
            memmove(phi, phi + sc, (nc - sc) * sizeof(double));
            for (size_t a = nc - sc; a < nc; a++) phi[a] = 0.0;
            t_shift -= p->shift_every;
        }
    }
    state[0] = t; state[1] = t_shift; state[2] = steps;
    out[0] = vmax; out[1] = evap_power; out[2] = p_recoil_max; out[3] = cg_total;
    free(us); free(vs); free(ws); free(kc); free(dHc); free(map); free(cells); free(nb); for (int a = 0; a < 6; a++) free(cv[a]); free(liq);
    return bad;
}
