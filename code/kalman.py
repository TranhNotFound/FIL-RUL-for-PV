"""Six-state seasonal Kalman matrices; original formulas, no experiment runner."""
import numpy as np
Y_ = 365.25 / 7; DT = 1 / Y_; HALF_LIFE = 4.0; RHO = np.exp(-np.log(2) * DT / HALF_LIFE); NU = 4.
CV = np.array([[DT ** 3 / 3, DT ** 2 / 2], [DT ** 2 / 2, DT]]); Z = np.array([1., 0, 1, 0, 1, 0]); C_H = {1: 1 - RHO ** 2, 2: (1 - RHO ** 2) / 4}
FLOOR = dict(r=.002 ** 2, a=.0005 ** 2, l=.0001 ** 2, m=.003 ** 2); CEIL = dict(r=.1 ** 2, a=.05 ** 2, l=.02 ** 2, m=.1 ** 2)
BASE = dict(r=.01 ** 2, a=.002 ** 2, l=.004 ** 2, m=.015 ** 2)   # config 0 of the project (kf_grid43)


def theta_from_cfg(c): return dict(r=c['sigma_obs'] ** 2, a=c['sigma_accel'] ** 2, l=c['sigma_level'] ** 2, m=c['amplitude'] ** 2)


def mats(th, init=None):
    F = np.eye(6); F[0, 1] = DT; Q = np.zeros((6, 6)); Q[:2, :2] = th['a'] * CV; Q[0, 0] += th['l'] * DT; P0 = np.zeros((6, 6)); P0[0, 0] = .1 ** 2; P0[1, 1] = .04 ** 2
    if init is not None: P0[1, 1] = init[1]
    for h in (1, 2):
        ix = 2 * h; ang = h * 2 * np.pi * DT; c, s = np.cos(ang), np.sin(ang); F[ix:ix + 2, ix:ix + 2] = RHO * np.array([[c, s], [-s, c]]); m = th['m'] / (1 if h == 1 else 4)
        Q[ix:ix + 2, ix:ix + 2] = np.eye(2) * m * (1 - RHO ** 2); P0[ix:ix + 2, ix:ix + 2] = np.eye(2) * max(m, 1e-12)
    return F, Q, P0


