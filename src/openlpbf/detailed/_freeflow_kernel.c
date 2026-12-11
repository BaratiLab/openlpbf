/* Time loop of the dynamic free-surface melt-pool solver (see freeflow.py for the model and its limits).
 *
 * Grid: cells (nx, ny, nz), C-ordered; u (nx+1, ny, nz), v (nx, ny+1, nz), w (nx, ny, nz+1).
 * x: scan direction (beam at cell src_i, cell centre i at x = i dx); y: j = 0 touches the symmetry plane, cell centre
 * (j + 0.5) dx; z: positive downward, cell centre (k - na + 0.5) dx, so the first na layers are gas above the plate.
 * The free surface is a height function h(i, j) (depth of the surface below the original plate surface, m).
 * Cell types: 2 gas (centre above the surface), 1 liquid, 0 solid.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int nx, ny, nz, na, src_i;
    double dx, dt_max, nu, rho, dg, gamma, Tm, power, sigma, shift_every, H_pre, c_surf, lv_m_r;
    double evap_coeff, recoil_coeff, a0, fresnel_eps, smooth;
    int evaporation, n_ray, max_bounce, ray_every;
    int nH; double H0, dH; const double *T_of_H;
    int nT; double T0, dT; const double *k_of_T, *psat_of_T, *qev_of_T;
} Params;

static inline double lookup(const double *tab, int n, double x0, double dx, double x) {
    double s = (x - x0) / dx;
    if (s <= 0.0) return tab[0];
    if (s >= n - 1) return tab[n - 1];
    int i = (int)s;
    return tab[i] + (s - i) * (tab[i + 1] - tab[i]);
}

#define C(i, j, k) ((((size_t)(i)) * ny + (j)) * nz + (k))
#define U(i, j, k) ((((size_t)(i)) * ny + (j)) * nz + (k))
#define V(i, j, k) ((((size_t)(i)) * (ny + 1) + (j)) * nz + (k))
#define W(i, j, k) ((((size_t)(i)) * ny + (j)) * (nz + 1) + (k))
#define HH(i, j) (((size_t)(i)) * ny + (j))
/* neighbour value seen by a stencil: an active face gives its value, a gas face a zero gradient, a solid face zero */
#define NB(arr, typ, a, f) ((typ)[a] == 1 ? (arr)[a] : ((typ)[a] == 2 ? (f) : 0.0))

static inline double hval(const double *h, int nx, int ny, int i, int j) {
    if (i < 0) i = 0; if (i > nx - 1) i = nx - 1;
    if (j < 0) j = -j - 1; if (j > ny - 1) j = ny - 1;      /* mirror across y = 0 */
    return h[(size_t)i * ny + j];
}
/* surface depth at a point, bilinear between column centres, mirrored in y */
static double hsurf(const double *h, int nx, int ny, double dx, double x, double y, double *hx, double *hy) {
    double fx = x / dx, fy = fabs(y) / dx - 0.5;
    int i = (int)floor(fx), j = (int)floor(fy);
    double a = fx - i, b = fy - j;
    double h00 = hval(h, nx, ny, i, j), h10 = hval(h, nx, ny, i + 1, j), h01 = hval(h, nx, ny, i, j + 1),
           h11 = hval(h, nx, ny, i + 1, j + 1);
    if (hx) {
        *hx = ((h10 - h00) * (1 - b) + (h11 - h01) * b) / dx;
        *hy = ((h01 - h00) * (1 - a) + (h11 - h10) * a) / dx * (y < 0 ? -1.0 : 1.0);
    }
    return h00 * (1 - a) * (1 - b) + h10 * a * (1 - b) + h01 * (1 - a) * b + h11 * a * b;
}

static inline double absorb(const Params *p, double c) {
    if (p->fresnel_eps <= 0.0) return p->a0;
    double e = p->fresnel_eps, a = 1.0 + (1.0 - e * c) * (1.0 - e * c), b = 1.0 + (1.0 + e * c) * (1.0 + e * c);
    return 1.0 - 0.5 * (a / b + (e * e - 2 * e * c + 2 * c * c) / (e * e + 2 * e * c + 2 * c * c));
}

/* Ray tracing of the beam on the height field; fills qabs (W per cell, half domain) and returns the absorbed power (half). */
static double trace(const Params *p, const double *h, double xb, double *qabs) {
    const int nx = p->nx, ny = p->ny, nz = p->nz, na = p->na, n = p->n_ray;
    const double dx = p->dx, sg = p->sigma, R = 3.0 * sg, ztop = -na * dx, zbot = (nz - na) * dx;
    memset(qabs, 0, (size_t)nx * ny * nz * sizeof(double));
    double wsum = 0.0, total = 0.0;
    for (int a = 0; a < 2 * n; a++)
        for (int b = 0; b < n; b++) {
            double x = -R + (a + 0.5) * R / n, y = (b + 0.5) * R / n;
            wsum += exp(-(x * x + y * y) / (2 * sg * sg));
        }
    for (int a = 0; a < 2 * n; a++)
        for (int b = 0; b < n; b++) {
            double x0 = -R + (a + 0.5) * R / n, y0 = (b + 0.5) * R / n;
            double E = 0.5 * p->power * exp(-(x0 * x0 + y0 * y0) / (2 * sg * sg)) / wsum;
            double px = xb + x0, py = y0, pz = ztop, dxr = 0, dyr = 0, dzr = 1;
            const double E0 = E, step = 0.5 * dx;
            for (int bounce = 0; bounce <= p->max_bounce && E > 0.01 * E0; bounce++) {
                int hit = 0;
                for (int s = 0; s < 4 * (nx + ny + nz); s++) {
                    double qx = px + dxr * step, qy = py + dyr * step, qz = pz + dzr * step;
                    if (qz < ztop || qz > zbot || qx < 0 || qx > (nx - 1) * dx || fabs(qy) > ny * dx) break;
                    if (qz >= hsurf(h, nx, ny, dx, qx, qy, NULL, NULL)) {
                        double lo = 0.0, hi = step;                     /* bisect the crossing */
                        for (int it = 0; it < 5; it++) {
                            double m = 0.5 * (lo + hi);
                            if (pz + dzr * m >= hsurf(h, nx, ny, dx, px + dxr * m, py + dyr * m, NULL, NULL)) hi = m; else lo = m;
                        }
                        px += dxr * hi; py += dyr * hi; pz += dzr * hi; hit = 1; break;
                    }
                    px = qx; py = qy; pz = qz;
                }
                if (!hit) break;
                double hx, hy; hsurf(h, nx, ny, dx, px, py, &hx, &hy);
                double nn = sqrt(hx * hx + hy * hy + 1.0), ax = hx / nn, ay = hy / nn, az = -1.0 / nn;   /* normal into the gas */
                double c = -(dxr * ax + dyr * ay + dzr * az);
                if (c <= 1e-6) { px += dxr * step; py += dyr * step; pz += dzr * step; continue; }
                double A = absorb(p, c);
                int i = (int)floor(px / dx + 0.5), j = (int)floor(fabs(py) / dx), k = (int)floor(pz / dx) + na;
                if (i < 0) i = 0; if (i > nx - 1) i = nx - 1; if (j > ny - 1) j = ny - 1; if (k < 0) k = 0; if (k > nz - 1) k = nz - 1;
                qabs[C(i, j, k)] += A * E; total += A * E; E *= 1.0 - A;
                dxr += 2 * c * ax; dyr += 2 * c * ay; dzr += 2 * c * az;
                px += ax * 0.05 * dx; py += ay * 0.05 * dx; pz += az * 0.05 * dx;
            }
        }
    return total;
}

/* state: [0] t, [1] t_shift, [2] steps, [3] steps since last ray trace (negative forces one), [4] absorbed power (half)
 * out: [0] vmax, [1] evaporated power (W, both halves), [2] peak recoil pressure, [3] CG iterations, [4] absorbed power (both
 *      halves), [5] peak temperature of the condensed cells, [6] deepest surface point, [7] highest surface point (negative h) */
int freeflow_advance(const Params *p, double *H, double *T, double *u, double *v, double *w, double *phi, double *h,
                     signed char *ct, double *qabs, double *state, double t_target, double *out)
{
    const int nx = p->nx, ny = p->ny, nz = p->nz, na = p->na;
    const double dx = p->dx, nu = p->nu;
    const size_t nc = (size_t)nx * ny * nz, nu_ = (size_t)(nx + 1) * ny * nz, nv_ = (size_t)nx * (ny + 1) * nz,
                 nw_ = (size_t)nx * ny * (nz + 1), nh = (size_t)nx * ny;
    double *us = malloc(nu_ * sizeof(double)), *vs = malloc(nv_ * sizeof(double)), *ws = malloc(nw_ * sizeof(double));
    signed char *tu = malloc(nu_), *tv = malloc(nv_), *tw = malloc(nw_);
    double *kc = malloc(nc * sizeof(double)), *dHc = malloc(nc * sizeof(double));
    double *kap = malloc(nh * sizeof(double)), *slope = malloc(nh * sizeof(double)), *hn = malloc(nh * sizeof(double));
    int *ktop = malloc(nh * sizeof(int)), *ltop = malloc(nh * sizeof(int));
    int *map = malloc(nc * sizeof(int)), *cells = NULL, *nb = NULL;
    double *cv[7] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    long cap = 0;
    double t = state[0], t_shift = state[1], steps = state[2], since = state[3], absorbed = state[4];
    double evap_power = 0.0, p_recoil_max = 0.0, vmax = 0.0, cg_total = 0.0, Tpeak = 0.0;
    int bad = 0;

    while (t < t_target && !bad) {
        /* ---- temperatures and liquid / solid state of the condensed cells; gas cells are kept by the surface update ---- */
        long n_liq = 0; Tpeak = 0.0;
        #pragma omp parallel for reduction(+:n_liq) reduction(max:Tpeak)
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++) {
                int kt = nz - 1;
                for (int k = 0; k < nz; k++) {
                    size_t c = C(i, j, k);
                    if (ct[c] == 2) { T[c] = p->Tm; continue; }
                    if (k < kt) kt = k;
                    T[c] = lookup(p->T_of_H, p->nH, p->H0, p->dH, H[c]);
                    ct[c] = T[c] > p->Tm ? 1 : 0;
                    n_liq += ct[c];
                    if (T[c] > Tpeak) Tpeak = T[c];
                }
                ktop[HH(i, j)] = kt;
                hn[HH(i, j)] = h[HH(i, j)];
            }
        #pragma omp parallel for
        for (int i = 0; i <= nx; i++)
            for (int j = 0; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    signed char a = (i > 0 && i < nx) ? ct[C(i - 1, j, k)] : 0, b = (i > 0 && i < nx) ? ct[C(i, j, k)] : 0;
                    signed char ty = (a == 0 || b == 0) ? 0 : ((a == 2 && b == 2) ? 2 : 1);
                    /* liquid cannot run onto (or be drawn from) a column whose surface is solid: the contact line is pinned */
                    if (ty == 1 && a == 2 && ct[C(i - 1, j, ktop[HH(i - 1, j)])] != 1) ty = 0;
                    if (ty == 1 && b == 2 && ct[C(i, j, ktop[HH(i, j)])] != 1) ty = 0;
                    tu[U(i, j, k)] = ty;
                }
        #pragma omp parallel for
        for (int i = 0; i < nx; i++)
            for (int j = 0; j <= ny; j++)
                for (int k = 0; k < nz; k++) {
                    signed char a = (j > 0 && j < ny) ? ct[C(i, j - 1, k)] : 0, b = (j > 0 && j < ny) ? ct[C(i, j, k)] : 0;
                    signed char ty = (a == 0 || b == 0) ? 0 : ((a == 2 && b == 2) ? 2 : 1);
                    if (ty == 1 && a == 2 && ct[C(i, j - 1, ktop[HH(i, j - 1)])] != 1) ty = 0;
                    if (ty == 1 && b == 2 && ct[C(i, j, ktop[HH(i, j)])] != 1) ty = 0;
                    tv[V(i, j, k)] = ty;
                }
        #pragma omp parallel for
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
                for (int k = 0; k <= nz; k++) {
                    signed char a = (k > 0 && k < nz) ? ct[C(i, j, k - 1)] : 0, b = (k > 0 && k < nz) ? ct[C(i, j, k)] : 0;
                    tw[W(i, j, k)] = (a == 0 || b == 0) ? 0 : ((a == 2 && b == 2) ? 2 : 1);
                }
        /* ---- surface curvature term and slope factor ---- */
        #pragma omp parallel for
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++) {
                double hc = hval(h, nx, ny, i, j), hE = hval(h, nx, ny, i + 1, j), hW = hval(h, nx, ny, i - 1, j),
                       hN = hval(h, nx, ny, i, j + 1), hS = hval(h, nx, ny, i, j - 1);
                double hNE = hval(h, nx, ny, i + 1, j + 1), hNW = hval(h, nx, ny, i - 1, j + 1),
                       hSE = hval(h, nx, ny, i + 1, j - 1), hSW = hval(h, nx, ny, i - 1, j - 1);
                double gxe = (hE - hc) / dx, gye = 0.25 * (hN + hNE - hS - hSE) / dx;
                double gxw = (hc - hW) / dx, gyw = 0.25 * (hN + hNW - hS - hSW) / dx;
                double gyn = (hN - hc) / dx, gxn = 0.25 * (hE + hNE - hW - hNW) / dx;
                double gys = (hc - hS) / dx, gxs = 0.25 * (hE + hSE - hW - hSW) / dx;
                kap[HH(i, j)] = (gxe / sqrt(1 + gxe * gxe + gye * gye) - gxw / sqrt(1 + gxw * gxw + gyw * gyw)
                                 + gyn / sqrt(1 + gyn * gyn + gxn * gxn) - gys / sqrt(1 + gys * gys + gxs * gxs)) / dx;
                double sx = 0.5 * (hE - hW) / dx, sy = 0.5 * (hN - hS) / dx;
                slope[HH(i, j)] = sqrt(1 + sx * sx + sy * sy);
            }
        vmax = 0.0;
        #pragma omp parallel for reduction(max:vmax)
        for (size_t a = 0; a < nu_; a++) { double s = fabs(u[a]); if (s > vmax) vmax = s; }
        #pragma omp parallel for reduction(max:vmax)
        for (size_t a = 0; a < nv_; a++) { double s = fabs(v[a]); if (s > vmax) vmax = s; }
        #pragma omp parallel for reduction(max:vmax)
        for (size_t a = 0; a < nw_; a++) { double s = fabs(w[a]); if (s > vmax) vmax = s; }
        if (!(vmax < 2000.0)) { bad = 1; break; }
        double dt = p->dt_max, dt_adv = 0.25 * dx / (vmax > 1e-9 ? vmax : 1e-9);
        if (dt_adv < dt) dt = dt_adv;
        const double frac = t_shift / p->shift_every;

        /* ---- laser: ray tracing on the current surface ---- */
        if (since < 0 || since >= p->ray_every) { absorbed = trace(p, h, (p->src_i + frac) * dx, qabs); since = 0; }
        since += 1;

        if (n_liq >= 8) {
            const double idx2 = 1.0 / (dx * dx), mar = p->dg / dx / (p->rho * dx);
            /* ---- momentum: provisional velocities on active faces ---- */
            #pragma omp parallel for
            for (int i = 0; i <= nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = U(i, j, k);
                        if (tu[a] != 1) { us[a] = 0.0; continue; }
                        double f = u[a];
                        double fxm = NB(u, tu, U(i - 1, j, k), f), fxp = NB(u, tu, U(i + 1, j, k), f);
                        double fym = j > 0 ? NB(u, tu, U(i, j - 1, k), f) : f, fyp = j < ny - 1 ? NB(u, tu, U(i, j + 1, k), f) : f;
                        double fzm = k > 0 ? NB(u, tu, U(i, j, k - 1), f) : f, fzp = k < nz - 1 ? NB(u, tu, U(i, j, k + 1), f) : f;
                        double va = 0.25 * (v[V(i, j + 1, k)] + v[V(i, j, k)] + v[V(i - 1, j + 1, k)] + v[V(i - 1, j, k)]);
                        double wa = 0.25 * (w[W(i, j, k + 1)] + w[W(i, j, k)] + w[W(i - 1, j, k + 1)] + w[W(i - 1, j, k)]);
                        double du = nu * (fxp + fxm + fyp + fym + fzp + fzm - 6.0 * f) * idx2
                                    - (f > 0 ? f - fxm : fxp - f) / dx * f
                                    - (va > 0 ? f - fym : fyp - f) / dx * va
                                    - (wa > 0 ? f - fzm : fzp - f) / dx * wa;
                        signed char ca = ct[C(i - 1, j, k)], cb = ct[C(i, j, k)];
                        if (ca == 1 && cb == 1 && k > 0 && (ct[C(i - 1, j, k - 1)] == 2 || ct[C(i, j, k - 1)] == 2))
                            du += mar * (T[C(i, j, k)] - T[C(i - 1, j, k)]);          /* thermocapillary shear at the surface */
                        us[a] = f + dt * du;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j <= ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = V(i, j, k);
                        if (tv[a] != 1) { vs[a] = 0.0; continue; }
                        double f = v[a];
                        double fxm = i > 0 ? NB(v, tv, V(i - 1, j, k), f) : f, fxp = i < nx - 1 ? NB(v, tv, V(i + 1, j, k), f) : f;
                        double fym = NB(v, tv, V(i, j - 1, k), f), fyp = NB(v, tv, V(i, j + 1, k), f);
                        double fzm = k > 0 ? NB(v, tv, V(i, j, k - 1), f) : f, fzp = k < nz - 1 ? NB(v, tv, V(i, j, k + 1), f) : f;
                        double ua = 0.25 * (u[U(i + 1, j, k)] + u[U(i, j, k)] + u[U(i + 1, j - 1, k)] + u[U(i, j - 1, k)]);
                        double wa = 0.25 * (w[W(i, j, k + 1)] + w[W(i, j, k)] + w[W(i, j - 1, k + 1)] + w[W(i, j - 1, k)]);
                        double dv = nu * (fxp + fxm + fyp + fym + fzp + fzm - 6.0 * f) * idx2
                                    - (ua > 0 ? f - fxm : fxp - f) / dx * ua
                                    - (f > 0 ? f - fym : fyp - f) / dx * f
                                    - (wa > 0 ? f - fzm : fzp - f) / dx * wa;
                        signed char ca = ct[C(i, j - 1, k)], cb = ct[C(i, j, k)];
                        if (ca == 1 && cb == 1 && k > 0 && (ct[C(i, j - 1, k - 1)] == 2 || ct[C(i, j, k - 1)] == 2))
                            dv += mar * (T[C(i, j, k)] - T[C(i, j - 1, k)]);
                        vs[a] = f + dt * dv;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k <= nz; k++) {
                        size_t a = W(i, j, k);
                        if (tw[a] != 1) { ws[a] = 0.0; continue; }
                        double f = w[a];
                        double fxm = i > 0 ? NB(w, tw, W(i - 1, j, k), f) : f, fxp = i < nx - 1 ? NB(w, tw, W(i + 1, j, k), f) : f;
                        double fym = j > 0 ? NB(w, tw, W(i, j - 1, k), f) : f, fyp = j < ny - 1 ? NB(w, tw, W(i, j + 1, k), f) : f;
                        double fzm = NB(w, tw, W(i, j, k - 1), f), fzp = NB(w, tw, W(i, j, k + 1), f);
                        double ua = 0.25 * (u[U(i + 1, j, k)] + u[U(i, j, k)] + u[U(i + 1, j, k - 1)] + u[U(i, j, k - 1)]);
                        double va = 0.25 * (v[V(i, j + 1, k)] + v[V(i, j, k)] + v[V(i, j + 1, k - 1)] + v[V(i, j, k - 1)]);
                        double dw = nu * (fxp + fxm + fyp + fym + fzp + fzm - 6.0 * f) * idx2
                                    - (ua > 0 ? f - fxm : fxp - f) / dx * ua
                                    - (va > 0 ? f - fym : fyp - f) / dx * va
                                    - (f > 0 ? f - fzm : fzp - f) / dx * f;
                        if (ct[C(i, j, k - 1)] == 1 && ct[C(i, j, k)] == 1) {       /* thermocapillary shear on a steep wall */
                            int wall = (i > 0 && (ct[C(i - 1, j, k)] == 2 || ct[C(i - 1, j, k - 1)] == 2))
                                       || (i < nx - 1 && (ct[C(i + 1, j, k)] == 2 || ct[C(i + 1, j, k - 1)] == 2))
                                       || (j > 0 && (ct[C(i, j - 1, k)] == 2 || ct[C(i, j - 1, k - 1)] == 2))
                                       || (j < ny - 1 && (ct[C(i, j + 1, k)] == 2 || ct[C(i, j + 1, k - 1)] == 2));
                            if (wall) dw += mar * (T[C(i, j, k)] - T[C(i, j, k - 1)]);
                        }
                        ws[a] = f + dt * dw;
                    }
            /* ---- pressure: psi = p dt / rho on the liquid cells; psi is prescribed on the free surface ---- */
            {
                const long n = n_liq;
                if (n > cap) {
                    cap = n + n / 4 + 64;
                    cells = realloc(cells, cap * sizeof(int)); nb = realloc(nb, 6 * cap * sizeof(int));
                    for (int a = 0; a < 7; a++) cv[a] = realloc(cv[a], cap * sizeof(double));
                }
                double *x = cv[0], *rr_ = cv[1], *zz = cv[2], *dd = cv[3], *qq = cv[4], *dia = cv[5], *fs = cv[6];
                long m = 0;
                for (size_t c = 0; c < nc; c++) if (ct[c] == 1) { map[c] = (int)m; cells[m++] = (int)c; }
                const double pscale = dt / p->rho;
                double pr = 0.0;
                #pragma omp parallel for reduction(max:pr)
                for (long a = 0; a < n; a++) {
                    size_t c = (size_t)cells[a];
                    int k = (int)(c % nz), j = (int)((c / nz) % ny), i = (int)(c / ((size_t)ny * nz));
                    int *e = nb + 6 * a;
                    double prec = p->recoil_coeff * 0.54 * lookup(p->psat_of_T, p->nT, p->T0, p->dT, T[c]);
                    double psi_s = pscale * (prec + p->gamma * kap[HH(i, j)]);
                    double th = ((k - na + 0.5) * dx - h[HH(i, j)]) / dx;
                    th = th < 0.25 ? 0.25 : (th > 1.0 ? 1.0 : th);
                    double dsum = 0.0, deg = 0.0;
                    int nbr[6][3] = {{i - 1, j, k}, {i + 1, j, k}, {i, j - 1, k}, {i, j + 1, k}, {i, j, k - 1}, {i, j, k + 1}};
                    int exposed = 0;
                    for (int f = 0; f < 6; f++) {
                        int a_ = nbr[f][0], b_ = nbr[f][1], c_ = nbr[f][2];
                        e[f] = -1;
                        if (a_ < 0 || a_ >= nx || b_ < 0 || b_ >= ny || c_ < 0 || c_ >= nz) continue;
                        signed char tt = ct[C(a_, b_, c_)];
                        signed char ft = f == 0 ? tu[U(i, j, k)] : f == 1 ? tu[U(i + 1, j, k)] : f == 2 ? tv[V(i, j, k)]
                                       : f == 3 ? tv[V(i, j + 1, k)] : f == 4 ? tw[W(i, j, k)] : tw[W(i, j, k + 1)];
                        if (ft != 1) continue;
                        if (tt == 1) { e[f] = map[C(a_, b_, c_)]; deg += 1.0; }
                        else if (tt == 2) { dsum += (f == 4) ? 1.0 / th : 1.0; exposed = 1; }
                    }
                    if (exposed && prec > pr) pr = prec;
                    double b = -((us[U(i + 1, j, k)] - us[U(i, j, k)]) + (vs[V(i, j + 1, k)] - vs[V(i, j, k)])
                                 + (ws[W(i, j, k + 1)] - ws[W(i, j, k)])) * dx + dsum * psi_s;
                    dia[a] = deg + dsum; fs[a] = dsum;
                    x[a] = phi[c]; qq[a] = b;
                }
                p_recoil_max = pr;
                double bb = 0.0, rz = 0.0, rr = 0.0;
                #pragma omp parallel for reduction(+:bb, rz, rr)
                for (long a = 0; a < n; a++) {
                    const int *e = nb + 6 * a;
                    double pc = x[a], ap = fs[a] * pc, b = qq[a];
                    for (int f = 0; f < 6; f++) if (e[f] >= 0) ap += pc - x[e[f]];
                    double d_ = dia[a] > 0.5 ? dia[a] : 1.0;
                    rr_[a] = b - ap; zz[a] = rr_[a] / d_; dd[a] = zz[a];
                    bb += b * b; rz += rr_[a] * zz[a]; rr += rr_[a] * rr_[a];
                }
                const double tol2 = 1e-10 * bb;
                for (int it = 0; it < 600 && rr > tol2 && bb > 0.0; it++) {
                    double dq = 0.0;
                    #pragma omp parallel for reduction(+:dq)
                    for (long a = 0; a < n; a++) {
                        const int *e = nb + 6 * a;
                        double pc = dd[a], ap = fs[a] * pc;
                        for (int f = 0; f < 6; f++) if (e[f] >= 0) ap += pc - dd[e[f]];
                        qq[a] = ap; dq += pc * ap;
                    }
                    if (!(dq > 0.0)) break;
                    double alpha = rz / dq, rz_new = 0.0; rr = 0.0;
                    #pragma omp parallel for reduction(+:rz_new, rr)
                    for (long a = 0; a < n; a++) {
                        x[a] += alpha * dd[a]; rr_[a] -= alpha * qq[a]; zz[a] = rr_[a] / (dia[a] > 0.5 ? dia[a] : 1.0);
                        rz_new += rr_[a] * zz[a]; rr += rr_[a] * rr_[a];
                    }
                    double beta = rz_new / rz; rz = rz_new;
                    #pragma omp parallel for
                    for (long a = 0; a < n; a++) dd[a] = zz[a] + beta * dd[a];
                    cg_total += 1.0;
                }
                memset(phi, 0, nc * sizeof(double));
                for (long a = 0; a < n; a++) phi[cells[a]] = x[a];
            }
            /* ---- correct the velocities; a gas neighbour contributes the surface value of psi ---- */
            #define PSIS(c, i, j) ((dt / p->rho) * (p->recoil_coeff * 0.54 * lookup(p->psat_of_T, p->nT, p->T0, p->dT, T[c]) \
                                                     + p->gamma * kap[HH(i, j)]))
            #pragma omp parallel for
            for (int i = 0; i <= nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = U(i, j, k);
                        if (tu[a] != 1) { u[a] = 0.0; continue; }
                        size_t lo = C(i - 1, j, k), hi = C(i, j, k);
                        double plo = ct[lo] == 1 ? phi[lo] : PSIS(hi, i, j), phi_ = ct[hi] == 1 ? phi[hi] : PSIS(lo, i - 1, j);
                        u[a] = us[a] - (phi_ - plo) / dx;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j <= ny; j++)
                    for (int k = 0; k < nz; k++) {
                        size_t a = V(i, j, k);
                        if (tv[a] != 1) { v[a] = 0.0; continue; }
                        size_t lo = C(i, j - 1, k), hi = C(i, j, k);
                        double plo = ct[lo] == 1 ? phi[lo] : PSIS(hi, i, j), phi_ = ct[hi] == 1 ? phi[hi] : PSIS(lo, i, j - 1);
                        v[a] = vs[a] - (phi_ - plo) / dx;
                    }
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++)
                    for (int k = 0; k <= nz; k++) {
                        size_t a = W(i, j, k);
                        if (tw[a] != 1) { w[a] = 0.0; continue; }
                        size_t lo = C(i, j, k - 1), hi = C(i, j, k);
                        if (ct[lo] == 1 && ct[hi] == 1) { w[a] = ws[a] - (phi[hi] - phi[lo]) / dx; continue; }
                        if (ct[hi] == 1) {                                  /* gas above liquid: the surface sits th dx above the centre */
                            double th = ((k - na + 0.5) * dx - h[HH(i, j)]) / dx;
                            th = th < 0.25 ? 0.25 : (th > 1.0 ? 1.0 : th);
                            w[a] = ws[a] - (phi[hi] - PSIS(hi, i, j)) / (th * dx);
                        } else w[a] = ws[a] - (PSIS(lo, i, j) - phi[lo]) / dx;
                    }
            /* ---- the surface moves with the liquid: column volume balance ---- */
            #pragma omp parallel for
            for (int i = 0; i < nx; i++)
                for (int j = 0; j < ny; j++) {
                    double s = 0.0;
                    int klast = -1;
                    for (int k = 0; k < nz; k++) {
                        s += (u[U(i + 1, j, k)] - u[U(i, j, k)]) + (v[V(i, j + 1, k)] - v[V(i, j, k)]);
                        if (ct[C(i, j, k)] == 1) klast = k;
                    }
                    double dh = dt * s;
                    if (dh > 0.5 * dx) dh = 0.5 * dx; else if (dh < -0.5 * dx) dh = -0.5 * dx;
                    double hv = h[HH(i, j)] + dh, lo = -(na - 1.5) * dx;
                    /* the surface cannot pass through the solid: it stops at the bottom of the deepest liquid cell */
                    double hi = klast >= 0 ? (klast - na + 0.999) * dx : h[HH(i, j)];
                    if (hi < h[HH(i, j)]) hi = h[HH(i, j)];
                    hn[HH(i, j)] = hv < lo ? lo : (hv > hi ? hi : hv);
                }
        } else {
            memset(u, 0, nu_ * sizeof(double)); memset(v, 0, nv_ * sizeof(double)); memset(w, 0, nw_ * sizeof(double));
        }

        /* ---- energy on the condensed (liquid and solid) cells ---- */
        #pragma omp parallel for
        for (size_t c = 0; c < nc; c++) { kc[c] = ct[c] == 2 ? 0.0 : lookup(p->k_of_T, p->nT, p->T0, p->dT, T[c]); dHc[c] = 0.0; }
        /* absorbed laser power: a deposit that landed in a gas cell goes to the first condensed cell below it */
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    double qv = qabs[C(i, j, k)];
                    if (qv == 0.0) continue;
                    int kk = k;
                    while (kk < nz - 1 && ct[C(i, j, kk)] == 2) kk++;
                    dHc[C(i, j, kk)] += qv / (dx * dx * dx);
                }
        double ev = 0.0;
        #pragma omp parallel for reduction(+:ev)
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    size_t c = C(i, j, k);
                    if (ct[c] == 2) continue;
                    double Tc = T[c], Hc = H[c], kk = kc[c], s = 0.0, vf, fl;
                    size_t n;
                    #define FLUX_LO(nidx, vel) n = (nidx); if (ct[n] != 2) { vf = (ct[n] == 1 && ct[c] == 1) ? (vel) : 0.0; \
                        fl = 0.5 * (kc[n] + kk) * (Tc - T[n]) / dx - vf * (vf > 0 ? H[n] : Hc); s -= fl; }
                    #define FLUX_HI(nidx, vel) n = (nidx); if (ct[n] != 2) { vf = (ct[n] == 1 && ct[c] == 1) ? (vel) : 0.0; \
                        fl = 0.5 * (kk + kc[n]) * (T[n] - Tc) / dx - vf * (vf > 0 ? Hc : H[n]); s += fl; }
                    if (i > 0) { FLUX_LO(C(i - 1, j, k), u[U(i, j, k)]) }
                    if (i < nx - 1) { FLUX_HI(C(i + 1, j, k), u[U(i + 1, j, k)]) }
                    if (j > 0) { FLUX_LO(C(i, j - 1, k), v[V(i, j, k)]) }
                    if (j < ny - 1) { FLUX_HI(C(i, j + 1, k), v[V(i, j + 1, k)]) }
                    if (k > 0) { FLUX_LO(C(i, j, k - 1), w[W(i, j, k)]) }
                    if (k < nz - 1) { FLUX_HI(C(i, j, k + 1), w[W(i, j, k + 1)]) }
                    if (p->evaporation && Tc > p->Tm) {                 /* evaporation from every face that looks at gas */
                        int ne = (k > 0 && ct[C(i, j, k - 1)] == 2) + (i > 0 && ct[C(i - 1, j, k)] == 2)
                                 + (i < nx - 1 && ct[C(i + 1, j, k)] == 2) + (j > 0 && ct[C(i, j - 1, k)] == 2)
                                 + (j < ny - 1 && ct[C(i, j + 1, k)] == 2);
                        if (ne > 0) {
                            double qe = ne * p->evap_coeff * lookup(p->qev_of_T, p->nT, p->T0, p->dT, Tc);
                            qe = qe / (1.0 + qe * p->lv_m_r / (Tc * Tc) * dt / (p->c_surf * dx));
                            s -= qe; ev += qe;
                        }
                    }
                    dHc[c] += s / dx;
                }
        evap_power = 2.0 * ev * dx * dx;
        /* liquid crossing a face between a liquid cell and a gas cell joins (or leaves) the top cell of the gas cell's column */
        for (int i = 1; i < nx; i++)
            for (int j = 0; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    if (tu[U(i, j, k)] != 1) continue;
                    size_t lo = C(i - 1, j, k), hi = C(i, j, k);
                    if ((ct[lo] == 2) == (ct[hi] == 2)) continue;
                    double vf = u[U(i, j, k)];
                    size_t a = ct[lo] == 2 ? C(i - 1, j, ktop[HH(i - 1, j)]) : lo, b = ct[hi] == 2 ? C(i, j, ktop[HH(i, j)]) : hi;
                    double fl = vf * (vf > 0 ? H[a] : H[b]) / dx;
                    dHc[a] -= fl; dHc[b] += fl;
                }
        for (int i = 0; i < nx; i++)
            for (int j = 1; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    if (tv[V(i, j, k)] != 1) continue;
                    size_t lo = C(i, j - 1, k), hi = C(i, j, k);
                    if ((ct[lo] == 2) == (ct[hi] == 2)) continue;
                    double vf = v[V(i, j, k)];
                    size_t a = ct[lo] == 2 ? C(i, j - 1, ktop[HH(i, j - 1)]) : lo, b = ct[hi] == 2 ? C(i, j, ktop[HH(i, j)]) : hi;
                    double fl = vf * (vf > 0 ? H[a] : H[b]) / dx;
                    dHc[a] -= fl; dHc[b] += fl;
                }
        /* ---- update the enthalpy; the top cell of a column holds the liquid between the surface and its lower face,
                so its energy is (thickness / dx) H, and cells are split or merged when the surface crosses a cell centre ---- */
        const double Hfloor = p->H_pre * 0.5;
        for (size_t a = 0; a < nh; a++) ltop[a] = ct[a * nz + ktop[a]] == 1;
        #pragma omp parallel for
        for (int i = 0; i < nx; i++)
            for (int j = 0; j < ny; j++) {
                const int k0 = ktop[HH(i, j)];
                for (int k = k0 + 1; k < nz; k++) H[C(i, j, k)] += dt * dHc[C(i, j, k)];
                double f0 = (k0 - na + 1.0) - h[HH(i, j)] / dx;
                if (f0 < 0.3) f0 = 0.3; if (f0 > 1.7) f0 = 1.7;
                double E = f0 * H[C(i, j, k0)] + dt * dHc[C(i, j, k0)];
                double hnew = hn[HH(i, j)];
                if (p->smooth > 0.0 && ltop[HH(i, j)]) {      /* grid-scale surface smoothing between liquid columns; conserves volume */
                    double acc = 0.0;
                    if (i > 0 && ltop[HH(i - 1, j)]) acc += hn[HH(i - 1, j)] - hnew;
                    if (i < nx - 1 && ltop[HH(i + 1, j)]) acc += hn[HH(i + 1, j)] - hnew;
                    if (j > 0 && ltop[HH(i, j - 1)]) acc += hn[HH(i, j - 1)] - hnew;
                    if (j < ny - 1 && ltop[HH(i, j + 1)]) acc += hn[HH(i, j + 1)] - hnew;
                    double eps = p->smooth * dt / (dx * dx);
                    hnew += (eps > 0.2 ? 0.2 : eps) * acc;
                    double hmaxc = (nz - na - 1.5) * dx;
                    if (hnew > hmaxc) hnew = hmaxc;
                }
                int k1 = (int)ceil(hnew / dx + na - 0.5);
                if (k1 < 1) k1 = 1; if (k1 > nz - 1) k1 = nz - 1;
                if (k1 > k0) {                                   /* the surface dropped: cells k0 .. k1-1 become gas */
                    for (int k = k0 + 1; k <= k1; k++) E += H[C(i, j, k)];
                    for (int k = k0; k < k1; k++) { ct[C(i, j, k)] = 2; H[C(i, j, k)] = p->H_pre; }
                }
                double F = (k1 > k0 ? (k1 - na + 1.0) : (k0 - na + 1.0)) - hnew / dx;      /* thickness / dx of what E fills */
                if (F < 0.3) F = 0.3;
                double Hn = E / F;
                if (Hn < Hfloor) Hn = Hfloor;
                if (k1 >= k0) H[C(i, j, k1)] = Hn;
                else for (int k = k1; k <= k0; k++) { H[C(i, j, k)] = Hn; if (ct[C(i, j, k)] == 2) ct[C(i, j, k)] = 1; }
                h[HH(i, j)] = hnew;
            }
        t += dt; t_shift += dt; steps += 1.0;
        if (t_shift >= p->shift_every) {          /* the beam advanced one cell: shift the window */
            const size_t sc = (size_t)ny * nz, sv = (size_t)(ny + 1) * nz, sw = (size_t)ny * (nz + 1);
            memmove(H, H + sc, (nc - sc) * sizeof(double));
            memmove(ct, ct + sc, nc - sc);
            memmove(phi, phi + sc, (nc - sc) * sizeof(double));
            for (int j = 0; j < ny; j++)
                for (int k = 0; k < nz; k++) {
                    size_t c = C(nx - 1, j, k);
                    H[c] = p->H_pre; phi[c] = 0.0; ct[c] = k < na ? 2 : 0;
                }
            memmove(u, u + sc, (nu_ - sc) * sizeof(double));
            for (size_t a = nu_ - sc; a < nu_; a++) u[a] = 0.0;
            for (size_t a = 0; a < sc; a++) u[a] = 0.0;
            memmove(v, v + sv, (nv_ - sv) * sizeof(double));
            for (size_t a = nv_ - sv; a < nv_; a++) v[a] = 0.0;
            memmove(w, w + sw, (nw_ - sw) * sizeof(double));
            for (size_t a = nw_ - sw; a < nw_; a++) w[a] = 0.0;
            memmove(h, h + ny, (nh - ny) * sizeof(double));
            for (size_t a = nh - ny; a < nh; a++) h[a] = 0.0;
            t_shift -= p->shift_every;
            since = -1;
        }
    }
    double hmax = -1e9, hmin = 1e9;
    for (size_t a = 0; a < nh; a++) { if (h[a] > hmax) hmax = h[a]; if (h[a] < hmin) hmin = h[a]; }
    state[0] = t; state[1] = t_shift; state[2] = steps; state[3] = since; state[4] = absorbed;
    out[0] = vmax; out[1] = evap_power; out[2] = p_recoil_max; out[3] = cg_total; out[4] = 2.0 * absorbed; out[5] = Tpeak;
    out[6] = hmax; out[7] = hmin;
    free(us); free(vs); free(ws); free(tu); free(tv); free(tw); free(kc); free(dHc); free(kap); free(slope); free(hn); free(ktop); free(ltop);
    free(map); free(cells); free(nb); for (int a = 0; a < 7; a++) free(cv[a]);
    return bad;
}
