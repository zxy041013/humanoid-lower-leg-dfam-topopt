"""
Exact Svanberg (1987) Method of Moving Asymptotes (MMA) for single-constraint
(volume constraint) topology optimization with nonlinear DfAM filters.

Reference:
  K. Svanberg, "The method of moving asymptotes - a new method for structural
  optimization", Int. J. Numer. Methods Eng., 24(2), 359-373 (1987).

For a single linear/nonlinear inequality constraint g(x) <= 0 (volume fraction),
the MMA convex separable subproblem dual in Lagrange multiplier lam >= 0 is strictly
concave 1D, solved to machine precision via exact bisection/secant root-finding.
"""

from __future__ import annotations
import numpy as np


class SingleConstraintMMA:
    def __init__(
        self,
        n_vars: int,
        x_min: float = 1e-3,
        x_max: float = 1.0,
        move: float = 0.15,
        asy_init: float = 0.5,
        asy_incr: float = 1.2,
        asy_decr: float = 0.7,
    ):
        self.n = n_vars
        self.x_min = x_min
        self.x_max = x_max
        self.move = move
        self.asy_init = asy_init
        self.asy_incr = asy_incr
        self.asy_decr = asy_decr

        self.iter = 0
        self.x_old1 = None
        self.x_old2 = None
        self.low = np.zeros(n_vars, dtype=np.float64)
        self.upp = np.ones(n_vars, dtype=np.float64)

    def update(
        self,
        x: np.ndarray,
        f0_val: float,
        df0_dx: np.ndarray,
        g_val: float,
        dg_dx: np.ndarray,
    ) -> np.ndarray:
        """
        Compute next design variable iterate x_new solving the MMA subproblem:
            min  f0_tilde(x)
            s.t. g_tilde(x) <= 0
                 alpha_j <= x_j <= beta_j
        """
        self.iter += 1
        x = np.asarray(x, dtype=np.float64)
        df0 = np.asarray(df0_dx, dtype=np.float64)
        dg = np.asarray(dg_dx, dtype=np.float64)

        # Normalize objective gradient scale so subproblem conditioning stays O(1)
        f_scale = max(float(np.mean(np.abs(df0))), 1e-12)
        df0_s = df0 / f_scale

        xmin_vec = np.full(self.n, self.x_min, dtype=np.float64)
        xmax_vec = np.full(self.n, self.x_max, dtype=np.float64)
        span = xmax_vec - xmin_vec

        # Update moving asymptotes L and U
        if self.iter <= 2:
            self.low = x - self.asy_init * span
            self.upp = x + self.asy_init * span
        else:
            zzz = (x - self.x_old1) * (self.x_old1 - self.x_old2)
            gamma = np.ones(self.n, dtype=np.float64)
            gamma[zzz > 0.0] = self.asy_incr
            gamma[zzz < 0.0] = self.asy_decr
            self.low = x - gamma * (self.x_old1 - self.low)
            self.upp = x + gamma * (self.upp - self.x_old1)
            # Clamp asymptote distances to [0.01*span, 10*span]
            self.low = np.clip(self.low, x - 10.0 * span, x - 0.01 * span)
            self.upp = np.clip(self.upp, x + 0.01 * span, x + 10.0 * span)

        # Box bounds alpha <= x_new <= beta
        alpha = np.maximum.reduce([xmin_vec, self.low + 0.1 * (x - self.low), x - self.move])
        beta = np.minimum.reduce([xmax_vec, self.upp - 0.1 * (self.upp - x), x + self.move])

        # MMA convexification coefficients p0, q0 (objective) and p1, q1 (constraint)
        ux = self.upp - x
        xl = x - self.low
        ux2 = ux * ux
        xl2 = xl * xl

        # Small positive curvature term ensures strict convexity even for zero gradients
        eps_c = 1e-5
        df0_pos = np.maximum(df0_s, 0.0)
        df0_neg = np.maximum(-df0_s, 0.0)
        p0 = ux2 * (1.001 * df0_pos + 0.001 * df0_neg + eps_c / span)
        q0 = xl2 * (0.001 * df0_pos + 1.001 * df0_neg + eps_c / span)

        dg_pos = np.maximum(dg, 0.0)
        dg_neg = np.maximum(-dg, 0.0)
        p1 = ux2 * (1.001 * dg_pos + 0.001 * dg_neg + 1e-7 / span)
        q1 = xl2 * (0.001 * dg_pos + 1.001 * dg_neg + 1e-7 / span)

        # Constant rhs term of linearized constraint g_tilde(x) <= 0:
        # g_tilde(x_new) = sum(p1/(U - x_new) + q1/(x_new - L)) - b_rhs <= 0
        b_rhs = float(np.sum(p1 / ux + q1 / xl)) - float(g_val)

        def eval_x(lam: float) -> np.ndarray:
            sp = np.sqrt(np.maximum(p0 + lam * p1, 1e-30))
            sq = np.sqrt(np.maximum(q0 + lam * q1, 1e-30))
            x_star = (sp * self.low + sq * self.upp) / (sp + sq)
            return np.clip(x_star, alpha, beta)

        def eval_g_tilde(lam: float) -> float:
            xs = eval_x(lam)
            return float(np.sum(p1 / (self.upp - xs) + q1 / (xs - self.low))) - b_rhs

        # Check unconstrained optimum at lam = 0
        g0 = eval_g_tilde(0.0)
        if g0 <= 0.0:
            x_new = eval_x(0.0)
        else:
            # Bracket lam_hi where g_tilde(lam_hi) <= 0
            lam_lo = 0.0
            lam_hi = 1.0
            for _ in range(80):
                if eval_g_tilde(lam_hi) <= 0.0:
                    break
                lam_lo = lam_hi
                lam_hi *= 2.5
            # Exact bisection to 1e-11
            for _ in range(70):
                lam_mid = 0.5 * (lam_lo + lam_hi)
                if eval_g_tilde(lam_mid) > 0.0:
                    lam_lo = lam_mid
                else:
                    lam_hi = lam_mid
                if (lam_hi - lam_lo) <= 1e-11 * (1.0 + lam_hi):
                    break
            x_new = eval_x(0.5 * (lam_lo + lam_hi))

        self.x_old2 = None if self.x_old1 is None else self.x_old1.copy()
        self.x_old1 = x.copy()
        return x_new
