/*
 * Matrix-Free 3D Hexahedral Linear Elasticity Geometric Multigrid PCG (MG-CG)
 * + Exact Langelaar (2017) 3D Additive Manufacturing Self-Supporting Overhang Filter
 *   (Forward Pass + Reverse-Mode Adjoint Sensitivity Back-Propagation)
 *
 * Designed for laptop-class (8-16 GB RAM) high-resolution 3D topology optimization.
 * Compiled with Apple clang -O3 -arch arm64 -pthread -shared.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LEVELS 6
#define NTHREADS 4

static inline int idx_n(int i, int j, int k, int ny, int nz) {
    return (i * (ny + 1) + j) * (nz + 1) + k;
}

static inline int idx_e(int i, int j, int k, int ny, int nz) {
    return (i * ny + j) * nz + k;
}

/* 8 local node offsets for element (i, j, k):
 * n0=(0,0,0), n1=(1,0,0), n2=(1,1,0), n3=(0,1,0),
 * n4=(0,0,1), n5=(1,0,1), n6=(1,1,1), n7=(0,1,1)
 */
static const int DX[8] = {0, 1, 1, 0, 0, 1, 1, 0};
static const int DY[8] = {0, 0, 1, 1, 0, 0, 1, 1};
static const int DZ[8] = {0, 0, 0, 0, 1, 1, 1, 1};

/* -------------------------------------------------------------------------
 * Matrix-free SpMV: y = K(E) * x  (with fixed DOF zeroing)
 * Multi-threaded over X-slices with 2-color striping (race-free accumulation!)
 * ------------------------------------------------------------------------- */
typedef struct {
    int nx, ny, nz;
    int i_start, i_end, i_step;
    const double *Ke;    /* 24 x 24 unit-modulus element stiffness */
    const double *E;     /* nx*ny*nz element moduli */
    const double *x;     /* 3*(nx+1)*(ny+1)*(nz+1) */
    double *y;
} MatVecTask;

static void *matvec_worker(void *arg) {
    MatVecTask *t = (MatVecTask *)arg;
    const int nx = t->nx, ny = t->ny, nz = t->nz;
    const double *Ke = t->Ke;
    const double *E = t->E;
    const double *x = t->x;
    double *y = t->y;

    double xe[24], ye[24];
    int nidx[8];

    for (int i = t->i_start; i < t->i_end; i += t->i_step) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                double Ee = E[idx_e(i, j, k, ny, nz)];
                if (Ee <= 0.0) continue;
                for (int a = 0; a < 8; a++) {
                    int ni = idx_n(i + DX[a], j + DY[a], k + DZ[a], ny, nz);
                    nidx[a] = 3 * ni;
                    xe[3 * a + 0] = x[3 * ni + 0];
                    xe[3 * a + 1] = x[3 * ni + 1];
                    xe[3 * a + 2] = x[3 * ni + 2];
                }
                for (int r = 0; r < 24; r++) {
                    const double *Kr = Ke + 24 * r;
                    double s = 0.0;
                    for (int c = 0; c < 24; c++) {
                        s += Kr[c] * xe[c];
                    }
                    ye[r] = Ee * s;
                }
                for (int a = 0; a < 8; a++) {
                    int b = nidx[a];
                    y[b + 0] += ye[3 * a + 0];
                    y[b + 1] += ye[3 * a + 1];
                    y[b + 2] += ye[3 * a + 2];
                }
            }
        }
    }
    return NULL;
}

static void apply_K(
    int nx, int ny, int nz,
    const double *Ke, const double *E,
    const uint8_t *fixed,
    const double *x, double *y
) {
    int ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1);
    memset(y, 0, (size_t)ndof * sizeof(double));

    if (nx < 8) {
        MatVecTask task = {nx, ny, nz, 0, nx, 1, Ke, E, x, y};
        matvec_worker(&task);
    } else {
        /* 2-color stripe in X so threads never write to overlapping X-planes */
        for (int color = 0; color < 2; color++) {
            pthread_t th[NTHREADS];
            MatVecTask tasks[NTHREADS];
            int n_active = 0;
            for (int tid = 0; tid < NTHREADS; tid++) {
                int i0 = color + 2 * tid;
                if (i0 >= nx) continue;
                tasks[n_active].nx = nx;
                tasks[n_active].ny = ny;
                tasks[n_active].nz = nz;
                tasks[n_active].i_start = i0;
                tasks[n_active].i_end = nx;
                tasks[n_active].i_step = 2 * NTHREADS;
                tasks[n_active].Ke = Ke;
                tasks[n_active].E = E;
                tasks[n_active].x = x;
                tasks[n_active].y = y;
                pthread_create(&th[n_active], NULL, matvec_worker, &tasks[n_active]);
                n_active++;
            }
            for (int tid = 0; tid < n_active; tid++) {
                pthread_join(th[tid], NULL);
            }
        }
    }
    for (int d = 0; d < ndof; d++) {
        if (fixed[d]) y[d] = 0.0;
    }
}

/* Compute exact diagonal of K(E), and optionally mark nodes with nonzero support */
static void build_diag(
    int nx, int ny, int nz,
    const double *Ke, const double *E,
    const uint8_t *fixed,
    double *diag,
    uint8_t *has_support
) {
    int ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1);
    memset(diag, 0, (size_t)ndof * sizeof(double));
    if (has_support) memset(has_support, 0, (size_t)ndof * sizeof(uint8_t));
    double kdiag[24];
    for (int r = 0; r < 24; r++) kdiag[r] = Ke[24 * r + r];

    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                double Ee = E[idx_e(i, j, k, ny, nz)];
                if (Ee <= 0.0) continue;
                for (int a = 0; a < 8; a++) {
                    int b = 3 * idx_n(i + DX[a], j + DY[a], k + DZ[a], ny, nz);
                    diag[b + 0] += Ee * kdiag[3 * a + 0];
                    diag[b + 1] += Ee * kdiag[3 * a + 1];
                    diag[b + 2] += Ee * kdiag[3 * a + 2];
                    if (has_support) {
                        has_support[b + 0] = 1;
                        has_support[b + 1] = 1;
                        has_support[b + 2] = 1;
                    }
                }
            }
        }
    }
    for (int d = 0; d < ndof; d++) {
        if (fixed[d] || diag[d] <= 1e-30) diag[d] = 1.0;
    }
}

/* Trilinear Prolongation: u_fine += P * u_coarse (grid factor 2 in each dim) */
static void prolong_add(
    int nxc, int nyc, int nzc,
    const double *uc,
    double *uf,
    const uint8_t *fixed_f
) {
    int nxf = 2 * nxc, nyf = 2 * nyc, nzf = 2 * nzc;
    for (int ic = 0; ic <= nxc; ic++) {
        int i_f = 2 * ic;
        for (int jc = 0; jc <= nyc; jc++) {
            int j_f = 2 * jc;
            for (int kc = 0; kc <= nzc; kc++) {
                int k_f = 2 * kc;
                int nc = 3 * idx_n(ic, jc, kc, nyc, nzc);
                double vx = uc[nc + 0], vy = uc[nc + 1], vz = uc[nc + 2];
                if (vx == 0.0 && vy == 0.0 && vz == 0.0) continue;
                for (int di = -1; di <= 1; di++) {
                    int ii = i_f + di;
                    if (ii < 0 || ii > nxf) continue;
                    double wi = (di == 0) ? 1.0 : 0.5;
                    for (int dj = -1; dj <= 1; dj++) {
                        int jj = j_f + dj;
                        if (jj < 0 || jj > nyf) continue;
                        double wij = wi * ((dj == 0) ? 1.0 : 0.5);
                        for (int dk = -1; dk <= 1; dk++) {
                            int kk = k_f + dk;
                            if (kk < 0 || kk > nzf) continue;
                            double w = wij * ((dk == 0) ? 1.0 : 0.5);
                            int nf = 3 * idx_n(ii, jj, kk, nyf, nzf);
                            if (!fixed_f[nf + 0]) uf[nf + 0] += w * vx;
                            if (!fixed_f[nf + 1]) uf[nf + 1] += w * vy;
                            if (!fixed_f[nf + 2]) uf[nf + 2] += w * vz;
                        }
                    }
                }
            }
        }
    }
}

/* Full-Weighting Restriction: rc = P^T * rf */
static void restrict_vec(
    int nxc, int nyc, int nzc,
    const double *rf,
    double *rc,
    const uint8_t *fixed_c
) {
    int nxf = 2 * nxc, nyf = 2 * nyc, nzf = 2 * nzc;
    int ndof_c = 3 * (nxc + 1) * (nyc + 1) * (nzc + 1);
    memset(rc, 0, (size_t)ndof_c * sizeof(double));

    for (int ic = 0; ic <= nxc; ic++) {
        int i_f = 2 * ic;
        for (int jc = 0; jc <= nyc; jc++) {
            int j_f = 2 * jc;
            for (int kc = 0; kc <= nzc; kc++) {
                int k_f = 2 * kc;
                double sx = 0.0, sy = 0.0, sz = 0.0;
                for (int di = -1; di <= 1; di++) {
                    int ii = i_f + di;
                    if (ii < 0 || ii > nxf) continue;
                    double wi = (di == 0) ? 1.0 : 0.5;
                    for (int dj = -1; dj <= 1; dj++) {
                        int jj = j_f + dj;
                        if (jj < 0 || jj > nyf) continue;
                        double wij = wi * ((dj == 0) ? 1.0 : 0.5);
                        for (int dk = -1; dk <= 1; dk++) {
                            int kk = k_f + dk;
                            if (kk < 0 || kk > nzf) continue;
                            double w = wij * ((dk == 0) ? 1.0 : 0.5);
                            int nf = 3 * idx_n(ii, jj, kk, nyf, nzf);
                            sx += w * rf[nf + 0];
                            sy += w * rf[nf + 1];
                            sz += w * rf[nf + 2];
                        }
                    }
                }
                int nc = 3 * idx_n(ic, jc, kc, nyc, nzc);
                rc[nc + 0] = fixed_c[nc + 0] ? 0.0 : sx;
                rc[nc + 1] = fixed_c[nc + 1] ? 0.0 : sy;
                rc[nc + 2] = fixed_c[nc + 2] ? 0.0 : sz;
            }
        }
    }
}

typedef struct {
    int nx, ny, nz;
    int ndof;
    double scale_Ke;  /* 2^level for geometric element scaling h_c = 2*h_f */
    double *E;
    uint8_t *fixed;
    uint8_t *has_support;
    double *diag;
    double *u, *rhs, *res, *tmp;
} MGLevel;

/* Damped Jacobi smoother (symmetric for pre/post smoothing in CG preconditioner!) */
static void smooth_jacobi(MGLevel *L, const double *Ke_base, int n_iter, double omega) {
    double Ke_l[576];
    for (int i = 0; i < 576; i++) Ke_l[i] = L->scale_Ke * Ke_base[i];

    for (int it = 0; it < n_iter; it++) {
        apply_K(L->nx, L->ny, L->nz, Ke_l, L->E, L->fixed, L->u, L->tmp);
        for (int d = 0; d < L->ndof; d++) {
            if (!L->fixed[d]) {
                L->u[d] += omega * (L->rhs[d] - L->tmp[d]) / L->diag[d];
            }
        }
    }
}

/* Exact in-place symmetric banded Cholesky factorization (lower-band storage:
 * band[col * (bw + 1) + (row - col)] for row >= col, 0 <= row - col <= bw).
 * Zero external dependencies, O(N * bw^2 / 2) flops (~2 ms for N=4212, bw=117!).
 */
typedef struct {
    int n;
    int bw;
    double *L; /* size n * (bw + 1) */
} BandChol;

static void build_coarse_band_chol(MGLevel *L, const double *Ke_base, BandChol *bc) {
    int nx = L->nx, ny = L->ny, nz = L->nz;
    int n = L->ndof;
    /* Wait: node index is (i*(ny+1) + j)*(nz+1) + k.
     * To MINIMIZE bandwidth on a slender beam (nz >> nx, ny!), permute DOF ordering
     * so k is the OUTERMOST index: p_node = (k*(nx+1) + i)*(ny+1) + j!
     * Then max node index diff across one element is (nx+1)*(ny+1) + (ny+1) + 1!
     * For 8x3x38: (9*4 + 4 + 1)*3 = 123 (vs 152*4*3 = 1824 without permutation!!).
     */
    int nxy = (nx + 1) * (ny + 1);
    int bw = 3 * (nxy + (ny + 1) + 1) + 2;
    bc->n = n;
    bc->bw = bw;
    bc->L = (double *)calloc((size_t)n * (size_t)(bw + 1), sizeof(double));

    double Ke_l[576];
    for (int i = 0; i < 576; i++) Ke_l[i] = L->scale_Ke * Ke_base[i];

    /* Assemble lower triangle in k-outermost ordering */
    int edofs[24];
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                double Ee = L->E[idx_e(i, j, k, ny, nz)];
                if (Ee <= 0.0) continue;
                for (int a = 0; a < 8; a++) {
                    int ii = i + DX[a], jj = j + DY[a], kk = k + DZ[a];
                    int orig_n = idx_n(ii, jj, kk, ny, nz);
                    int perm_n = (kk * (nx + 1) + ii) * (ny + 1) + jj;
                    for (int c = 0; c < 3; c++) {
                        edofs[3 * a + c] = L->fixed[3 * orig_n + c] ? -1 : (3 * perm_n + c);
                    }
                }
                for (int r = 0; r < 24; r++) {
                    int gr = edofs[r];
                    if (gr < 0) continue;
                    const double *Kr = Ke_l + 24 * r;
                    for (int c = 0; c < 24; c++) {
                        int gc = edofs[c];
                        if (gc < 0 || gr < gc) continue;
                        bc->L[(size_t)gc * (bw + 1) + (gr - gc)] += Ee * Kr[c];
                    }
                }
            }
        }
    }
    /* Diagonal = 1.0 for fixed DOFs (and tiny ridge 1e-12*max_diag for numerical safety) */
    double max_d = 0.0;
    for (int d = 0; d < n; d++) {
        double v = bc->L[(size_t)d * (bw + 1)];
        if (v > max_d) max_d = v;
    }
    double ridge = (max_d > 0.0) ? (1e-12 * max_d) : 1.0;
    for (int d = 0; d < n; d++) {
        double *col = bc->L + (size_t)d * (bw + 1);
        if (col[0] <= 1e-30) col[0] = 1.0;
        else col[0] += ridge;
    }

    /* In-place banded Cholesky: A = L * L^T */
    for (int j = 0; j < n; j++) {
        double *cj = bc->L + (size_t)j * (bw + 1);
        double diag = cj[0];
        if (diag <= 1e-30) diag = 1e-30;
        double ljj = sqrt(diag);
        cj[0] = ljj;
        double inv_ljj = 1.0 / ljj;
        int imax = (j + bw < n) ? (j + bw) : (n - 1);
        for (int i = j + 1; i <= imax; i++) {
            cj[i - j] *= inv_ljj;
        }
        for (int k = j + 1; k <= imax; k++) {
            double lkj = cj[k - j];
            if (lkj == 0.0) continue;
            double *ck = bc->L + (size_t)k * (bw + 1);
            int k_end = imax;
            for (int i = k; i <= k_end; i++) {
                ck[i - k] -= lkj * cj[i - j];
            }
        }
    }
}

static void solve_coarse_chol(const MGLevel *L, const BandChol *bc, const double *rhs_orig, double *u_orig) {
    int nx = L->nx, ny = L->ny, nz = L->nz;
    int n = bc->n, bw = bc->bw;
    double *y = (double *)calloc((size_t)n, sizeof(double));

    /* Permute rhs into k-outermost order */
    for (int i = 0; i <= nx; i++) {
        for (int j = 0; j <= ny; j++) {
            for (int k = 0; k <= nz; k++) {
                int orig_b = 3 * idx_n(i, j, k, ny, nz);
                int perm_b = 3 * ((k * (nx + 1) + i) * (ny + 1) + j);
                for (int c = 0; c < 3; c++) {
                    y[perm_b + c] = L->fixed[orig_b + c] ? 0.0 : rhs_orig[orig_b + c];
                }
            }
        }
    }

    /* Forward substitution: L * z = y */
    for (int j = 0; j < n; j++) {
        const double *cj = bc->L + (size_t)j * (bw + 1);
        double val = y[j] / cj[0];
        y[j] = val;
        if (val == 0.0) continue;
        int imax = (j + bw < n) ? (j + bw) : (n - 1);
        for (int i = j + 1; i <= imax; i++) {
            y[i] -= cj[i - j] * val;
        }
    }

    /* Backward substitution: L^T * x = z */
    for (int j = n - 1; j >= 0; j--) {
        const double *cj = bc->L + (size_t)j * (bw + 1);
        double s = y[j];
        int imax = (j + bw < n) ? (j + bw) : (n - 1);
        for (int i = j + 1; i <= imax; i++) {
            s -= cj[i - j] * y[i];
        }
        y[j] = s / cj[0];
    }

    /* Unpermute back to original node ordering */
    for (int i = 0; i <= nx; i++) {
        for (int j = 0; j <= ny; j++) {
            for (int k = 0; k <= nz; k++) {
                int orig_b = 3 * idx_n(i, j, k, ny, nz);
                int perm_b = 3 * ((k * (nx + 1) + i) * (ny + 1) + j);
                for (int c = 0; c < 3; c++) {
                    u_orig[orig_b + c] = L->fixed[orig_b + c] ? 0.0 : y[perm_b + c];
                }
            }
        }
    }
    free(y);
}

/* Recursive V-cycle preconditioner with exact banded Cholesky on coarsest grid */
static void v_cycle(MGLevel *levels, int nlevels, int lv, const double *Ke_base, const BandChol *coarse_chol) {
    MGLevel *L = &levels[lv];
    if (lv == nlevels - 1) {
        solve_coarse_chol(L, coarse_chol, L->rhs, L->u);
        return;
    }
    double Ke_l[576];
    for (int i = 0; i < 576; i++) Ke_l[i] = L->scale_Ke * Ke_base[i];

    /* Pre-smoothing: 2 steps damped Jacobi (omega = 0.25 < 2/5.926 guarantees strict SPD contraction!) */
    smooth_jacobi(L, Ke_base, 2, 0.25);

    /* Residual: res = rhs - K * u */
    apply_K(L->nx, L->ny, L->nz, Ke_l, L->E, L->fixed, L->u, L->tmp);
    for (int d = 0; d < L->ndof; d++) {
        L->res[d] = L->fixed[d] ? 0.0 : (L->rhs[d] - L->tmp[d]);
    }

    /* Restrict residual to coarse level */
    MGLevel *C = &levels[lv + 1];
    restrict_vec(C->nx, C->ny, C->nz, L->res, C->rhs, C->fixed);
    memset(C->u, 0, (size_t)C->ndof * sizeof(double));

    v_cycle(levels, nlevels, lv + 1, Ke_base, coarse_chol);

    /* Prolongate coarse correction */
    prolong_add(C->nx, C->ny, C->nz, C->u, L->u, L->fixed);

    /* Post-smoothing: 2 steps damped Jacobi (preserves exact SPD symmetry!) */
    smooth_jacobi(L, Ke_base, 2, 0.25);
}

/*
 * Main exported 3D MG-CG linear elasticity solver.
 * Solves K(E) * u = f with fixed DOF mask `fixed` (1=fixed, 0=free).
 * Warm-starts from initial `u` if provided!
 * Returns iteration count (negative if did not reach tol).
 */
int solve_elasticity_mgcg(
    int nx, int ny, int nz,
    const double *Ke_unit,   /* 24 x 24 unit-modulus element stiffness at fine mesh size h */
    const double *E_elem,    /* nx * ny * nz element moduli */
    const uint8_t *fixed,    /* 3*(nx+1)*(ny+1)*(nz+1) */
    const double *rhs,       /* 3*(nx+1)*(ny+1)*(nz+1) */
    double *u,               /* in/out displacement vector */
    int max_iter,
    double tol,
    double *out_rel_res
) {
    /* Determine multigrid hierarchy depth (require divisibility by 2 and min size >= 4) */
    MGLevel levels[MAX_LEVELS];
    int nlevels = 1;
    levels[0].nx = nx; levels[0].ny = ny; levels[0].nz = nz;
    levels[0].ndof = 3 * (nx + 1) * (ny + 1) * (nz + 1);
    levels[0].scale_Ke = 1.0;

    while (nlevels < MAX_LEVELS) {
        int px = levels[nlevels - 1].nx;
        int py = levels[nlevels - 1].ny;
        int pz = levels[nlevels - 1].nz;
        if ((px % 2 == 0) && (py % 2 == 0) && (pz % 2 == 0) &&
            (px >= 8) && (py >= 4) && (pz >= 8)) {
            levels[nlevels].nx = px / 2;
            levels[nlevels].ny = py / 2;
            levels[nlevels].nz = pz / 2;
            levels[nlevels].ndof = 3 * (px / 2 + 1) * (py / 2 + 1) * (pz / 2 + 1);
            levels[nlevels].scale_Ke = levels[nlevels - 1].scale_Ke * 2.0;
            nlevels++;
        } else {
            break;
        }
    }

    /* Allocate & build hierarchy */
    for (int lv = 0; lv < nlevels; lv++) {
        MGLevel *L = &levels[lv];
        int ne = L->nx * L->ny * L->nz;
        L->E = (double *)calloc((size_t)ne, sizeof(double));
        L->fixed = (uint8_t *)calloc((size_t)L->ndof, sizeof(uint8_t));
        L->has_support = (uint8_t *)calloc((size_t)L->ndof, sizeof(uint8_t));
        L->diag = (double *)calloc((size_t)L->ndof, sizeof(double));
        L->u = (double *)calloc((size_t)L->ndof, sizeof(double));
        L->rhs = (double *)calloc((size_t)L->ndof, sizeof(double));
        L->res = (double *)calloc((size_t)L->ndof, sizeof(double));
        L->tmp = (double *)calloc((size_t)L->ndof, sizeof(double));

        double Ke_l[576];
        for (int i = 0; i < 576; i++) Ke_l[i] = L->scale_Ke * Ke_unit[i];

        if (lv == 0) {
            memcpy(L->E, E_elem, (size_t)ne * sizeof(double));
            memcpy(L->fixed, fixed, (size_t)L->ndof * sizeof(uint8_t));
            build_diag(L->nx, L->ny, L->nz, Ke_l, L->E, L->fixed, L->diag, L->has_support);
            /* Ensure any zero-support fine DOF is marked fixed */
            for (int d = 0; d < L->ndof; d++) {
                if (!L->has_support[d]) L->fixed[d] = 1;
            }
        } else {
            MGLevel *F = &levels[lv - 1];
            /* Coarsen element modulus: arithmetic average over 2x2x2 child block */
            for (int ic = 0; ic < L->nx; ic++) {
                for (int jc = 0; jc < L->ny; jc++) {
                    for (int kc = 0; kc < L->nz; kc++) {
                        double sumE = 0.0;
                        for (int di = 0; di < 2; di++)
                            for (int dj = 0; dj < 2; dj++)
                                for (int dk = 0; dk < 2; dk++)
                                    sumE += F->E[idx_e(2 * ic + di, 2 * jc + dj, 2 * kc + dk, F->ny, F->nz)];
                        L->E[idx_e(ic, jc, kc, L->ny, L->nz)] = 0.125 * sumE;
                    }
                }
            }
            /* First determine which coarse DOFs have nonzero stiffness support */
            build_diag(L->nx, L->ny, L->nz, Ke_l, L->E, L->fixed, L->diag, L->has_support);
            /* Fix coarse DOF if: (a) it has NO element support, OR (b) fine node had REAL BC (fixed && has_support) */
            for (int ic = 0; ic <= L->nx; ic++) {
                for (int jc = 0; jc <= L->ny; jc++) {
                    for (int kc = 0; kc <= L->nz; kc++) {
                        int nc = 3 * idx_n(ic, jc, kc, L->ny, L->nz);
                        int nf = 3 * idx_n(2 * ic, 2 * jc, 2 * kc, F->ny, F->nz);
                        for (int comp = 0; comp < 3; comp++) {
                            if (!L->has_support[nc + comp] || (F->fixed[nf + comp] && F->has_support[nf + comp])) {
                                L->fixed[nc + comp] = 1;
                                L->diag[nc + comp] = 1.0;
                            }
                        }
                    }
                }
            }
        }
    }

    /* Factor coarsest level ONCE via exact k-permuted banded Cholesky (~2 ms) */
    BandChol coarse_chol;
    build_coarse_band_chol(&levels[nlevels - 1], Ke_unit, &coarse_chol);

    int ndof = levels[0].ndof;
    double *r = (double *)calloc((size_t)ndof, sizeof(double));
    double *z = (double *)calloc((size_t)ndof, sizeof(double));
    double *p = (double *)calloc((size_t)ndof, sizeof(double));
    double *Ap = (double *)calloc((size_t)ndof, sizeof(double));

    /* Enforce fixed DOFs on initial guess u */
    double rhs_norm2 = 0.0;
    for (int d = 0; d < ndof; d++) {
        if (fixed[d]) u[d] = 0.0;
        else rhs_norm2 += rhs[d] * rhs[d];
    }
    if (rhs_norm2 < 1e-30) {
        *out_rel_res = 0.0;
        free(coarse_chol.L);
        free(r); free(z); free(p); free(Ap);
        for (int lv = 0; lv < nlevels; lv++) {
            free(levels[lv].E); free(levels[lv].fixed); free(levels[lv].has_support); free(levels[lv].diag);
            free(levels[lv].u); free(levels[lv].rhs); free(levels[lv].res); free(levels[lv].tmp);
        }
        return 0;
    }

    /* r = rhs - K*u */
    apply_K(nx, ny, nz, Ke_unit, E_elem, fixed, u, Ap);
    double r2 = 0.0;
    for (int d = 0; d < ndof; d++) {
        r[d] = fixed[d] ? 0.0 : (rhs[d] - Ap[d]);
        r2 += r[d] * r[d];
    }

    double tol2 = tol * tol * rhs_norm2;
    int it_done = 0;

    if (r2 > tol2) {
        /* Apply V-cycle preconditioner: z = M^{-1} r */
        memcpy(levels[0].rhs, r, (size_t)ndof * sizeof(double));
        memset(levels[0].u, 0, (size_t)ndof * sizeof(double));
        v_cycle(levels, nlevels, 0, Ke_unit, &coarse_chol);
        memcpy(z, levels[0].u, (size_t)ndof * sizeof(double));

        double rz = 0.0;
        for (int d = 0; d < ndof; d++) {
            p[d] = z[d];
            rz += r[d] * z[d];
        }

        for (int it = 1; it <= max_iter; it++) {
            it_done = it;
            apply_K(nx, ny, nz, Ke_unit, E_elem, fixed, p, Ap);
            double pAp = 0.0;
            for (int d = 0; d < ndof; d++) pAp += p[d] * Ap[d];
            if (pAp <= 1e-30) break;

            double alpha = rz / pAp;
            r2 = 0.0;
            for (int d = 0; d < ndof; d++) {
                u[d] += alpha * p[d];
                r[d] -= alpha * Ap[d];
                r2 += r[d] * r[d];
            }
            if (r2 <= tol2) break;

            memcpy(levels[0].rhs, r, (size_t)ndof * sizeof(double));
            memset(levels[0].u, 0, (size_t)ndof * sizeof(double));
            v_cycle(levels, nlevels, 0, Ke_unit, &coarse_chol);
            memcpy(z, levels[0].u, (size_t)ndof * sizeof(double));

            double rz_new = 0.0;
            for (int d = 0; d < ndof; d++) rz_new += r[d] * z[d];
            double beta = rz_new / (rz + 1e-30);
            for (int d = 0; d < ndof; d++) p[d] = z[d] + beta * p[d];
            rz = rz_new;
        }
    }

    *out_rel_res = sqrt(r2 / rhs_norm2);
    int ret = (r2 <= tol2) ? it_done : -it_done;

    free(coarse_chol.L);
    free(r); free(z); free(p); free(Ap);
    for (int lv = 0; lv < nlevels; lv++) {
        free(levels[lv].E); free(levels[lv].fixed); free(levels[lv].has_support); free(levels[lv].diag);
        free(levels[lv].u); free(levels[lv].rhs); free(levels[lv].res); free(levels[lv].tmp);
    }
    return ret;
}

/* Compute element strain energy c_e = u_e^T * Ke_unit * u_e for every element */
void compute_element_ce(
    int nx, int ny, int nz,
    const double *Ke_unit,
    const double *u,
    double *ce_out
) {
    double ue[24];
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < ny; j++) {
            for (int k = 0; k < nz; k++) {
                for (int a = 0; a < 8; a++) {
                    int b = 3 * idx_n(i + DX[a], j + DY[a], k + DZ[a], ny, nz);
                    ue[3 * a + 0] = u[b + 0];
                    ue[3 * a + 1] = u[b + 1];
                    ue[3 * a + 2] = u[b + 2];
                }
                double val = 0.0;
                for (int r = 0; r < 24; r++) {
                    const double *Kr = Ke_unit + 24 * r;
                    double s = 0.0;
                    for (int c = 0; c < 24; c++) s += Kr[c] * ue[c];
                    val += ue[r] * s;
                }
                ce_out[idx_e(i, j, k, ny, nz)] = val;
            }
        }
    }
}

/* =========================================================================
 * Langelaar (2017) 3D Additive Manufacturing Self-Supporting Overhang Filter
 * Build direction: +Z (layer k = 0 .. nz-1)
 * Symmetry boundary: Y = 0 (j = 0 mirrors to j = 0; i.e. j_nb = (j + dj < 0) ? 0 : j + dj)
 *
 * mode_angle:
 *   45: standard 3D 5-point von Neumann cross at k-1 (exact 45 deg orthogonal overhang)
 *   35: 9-point 3x3 Moore footprint at k-1 (diagonal reach sqrt(2) -> 35.3 deg overhang)
 *   55: alternating 2-of-3 layers 5-point cross, 1-of-3 layers direct vertical (1,0,0)
 *       giving effective lateral slope dz/dx = 3/2 -> arctan(1.5) = 56.3 deg overhang!
 *
 * Exact smooth max & smooth min (Langelaar 2017, SMO 55:871-883):
 *   Xi = (sum_{q in S} xi_q^P)^(1/Q),   Q = P + log(ns) / log(xi0)
 *   xi = 0.5 * (x + Xi - sqrt((x - Xi)^2 + eps) + sqrt(eps))
 * ========================================================================= */

static int get_support_offsets(int mode_angle, int k, int *off_i, int *off_j) {
    if (mode_angle == 35) {
        /* 9-point Moore 3x3 neighborhood */
        int idx = 0;
        for (int di = -1; di <= 1; di++) {
            for (int dj = -1; dj <= 1; dj++) {
                off_i[idx] = di;
                off_j[idx] = dj;
                idx++;
            }
        }
        return 9;
    } else if (mode_angle == 55 && (k % 3 == 1)) {
        /* Direct vertical support only on every 3rd layer -> effective angle arctan(3/2) = 56.3 deg */
        off_i[0] = 0;
        off_j[0] = 0;
        return 1;
    } else {
        /* Standard Langelaar (2017) 3D 5-point cross -> exact 45 deg overhang */
        off_i[0] = 0;  off_j[0] = 0;
        off_i[1] = -1; off_j[1] = 0;
        off_i[2] = 1;  off_j[2] = 0;
        off_i[3] = 0;  off_j[3] = -1;
        off_i[4] = 0;  off_j[4] = 1;
        return 5;
    }
}

/* Forward AM filter pass.
 * `base_mask`: uint8 array (nx*ny*nz); voxels with base_mask==1 are treated as directly
 * supported by the build plate (e.g. bottom-most ankle base layer), so xi = x_hat directly.
 */
void langelaar_am_forward(
    int nx, int ny, int nz,
    const double *x_hat,
    const uint8_t *base_mask,
    int mode_angle,
    double P,
    double xi0,
    double eps,
    double *xi_out,
    double *Xi_out
) {
    double sqrt_eps = sqrt(eps);
    int off_i[9], off_j[9];

    for (int k = 0; k < nz; k++) {
        int ns_nom = get_support_offsets(mode_angle, k, off_i, off_j);
        /* Note: keep Q consistent with footprint size ns_nom (with symmetry padding at j=0) */
        double Q = (ns_nom == 1) ? P : (P + log((double)ns_nom) / log(xi0));
        double invQ = 1.0 / Q;

        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                int id = idx_e(i, j, k, ny, nz);
                double x = x_hat[id];
                if (k == 0 || base_mask[id]) {
                    Xi_out[id] = 1.0;
                    xi_out[id] = x;
                } else {
                    double sp = 0.0;
                    for (int m = 0; m < ns_nom; m++) {
                        int ii = i + off_i[m];
                        int jj = j + off_j[m];
                        if (jj < 0) jj = 0; /* Y=0 sagittal symmetry mirror! */
                        double v = 0.0;
                        if (ii >= 0 && ii < nx && jj < ny) {
                            v = xi_out[idx_e(ii, jj, k - 1, ny, nz)];
                        }
                        if (v > 0.0) sp += pow(v, P);
                    }
                    /* Smooth max (Langelaar 2017): smooth everywhere without hard clamping;
                     * smin(x, Xi) automatically bounds xi <= x + 0.5*sqrt(eps). */
                    double Xi = (sp > 1e-300) ? pow(sp, invQ) : 0.0;
                    Xi_out[id] = Xi;
                    double diff = x - Xi;
                    xi_out[id] = 0.5 * (x + Xi - sqrt(diff * diff + eps) + sqrt_eps);
                }
            }
        }
    }
}

/* Exact reverse-mode adjoint back-propagation through Langelaar (2017) 3D AM filter.
 * Given df/d(xi) (`df_dxi`), computes exact df/d(x_hat) (`df_dxhat`).
 */
void langelaar_am_adjoint(
    int nx, int ny, int nz,
    const double *x_hat,
    const double *xi,
    const double *Xi_arr,
    const uint8_t *base_mask,
    int mode_angle,
    double P,
    double xi0,
    double eps,
    const double *df_dxi,
    double *df_dxhat
) {
    int ne = nx * ny * nz;
    double *lam = (double *)malloc((size_t)ne * sizeof(double));
    memcpy(lam, df_dxi, (size_t)ne * sizeof(double));

    int off_i[9], off_j[9];

    for (int k = nz - 1; k >= 0; k--) {
        int ns_nom = get_support_offsets(mode_angle, k, off_i, off_j);
        double Q = (ns_nom == 1) ? P : (P + log((double)ns_nom) / log(xi0));
        double invQ = 1.0 / Q;

        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < ny; j++) {
                int id = idx_e(i, j, k, ny, nz);
                double lval = lam[id];
                if (k == 0 || base_mask[id]) {
                    df_dxhat[id] = lval;
                } else {
                    double x = x_hat[id];
                    double Xi = Xi_arr[id];
                    double diff = x - Xi;
                    double denom = sqrt(diff * diff + eps);
                    double dsmin_dx = 0.5 * (1.0 - diff / denom);
                    double dsmin_dXi = 0.5 * (1.0 + diff / denom);

                    df_dxhat[id] = lval * dsmin_dx;

                    /* Backpropagate through smax into layer k-1 */
                    double coeff_Xi = lval * dsmin_dXi;
                    if (fabs(coeff_Xi) < 1e-300) continue;

                    double sp = 0.0;
                    double vals[9];
                    int nids[9];
                    for (int m = 0; m < ns_nom; m++) {
                        int ii = i + off_i[m];
                        int jj = j + off_j[m];
                        if (jj < 0) jj = 0;
                        if (ii >= 0 && ii < nx && jj < ny) {
                            int nid = idx_e(ii, jj, k - 1, ny, nz);
                            double v = xi[nid];
                            nids[m] = nid;
                            vals[m] = v;
                            if (v > 0.0) sp += pow(v, P);
                        } else {
                            nids[m] = -1;
                            vals[m] = 0.0;
                        }
                    }
                    if (sp > 1e-300) {
                        double factor = coeff_Xi * (P * invQ) * pow(sp, invQ - 1.0);
                        for (int m = 0; m < ns_nom; m++) {
                            if (nids[m] >= 0 && vals[m] > 1e-30) {
                                lam[nids[m]] += factor * pow(vals[m], P - 1.0);
                            }
                        }
                    }
                }
            }
        }
    }
    free(lam);
}
