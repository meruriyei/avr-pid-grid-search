"""Independent check with python-control (MATLAB-compatible API) and scipy's variable-step solver.
Run: python verify_itse.py   (needs numpy, scipy, control)"""
import numpy as np, control as ct
from scipy.integrate import solve_ivp
SETS = [("KA  (Ekinci 2019)", (1.0685, 1.0018, 0.5103)), ("GOA (Hekimoglu 2018)", (1.3825, 1.4608, 0.5462)),
        ("SSA (Ekinci 2018)", (1.3381, 1.1204, 0.6361)), ("grid-search minimiser", (1.4381, 1.2204, 0.7361))]
s = ct.tf("s"); G = 10 / (0.1 * s + 1) * 1 / (0.4 * s + 1) * 1 / (s + 1); H = 1 / (0.01 * s + 1); t = np.arange(0, 20.0005, 1e-3)
def ode(g, rtol, atol):
    Kp, Ki, Kd = g
    def f(_, x):
        xi, va, ve, vt, ys = x; e = 1 - ys; dys = (vt - ys) / 0.01; u = Kp * e + Ki * xi - Kd * dys
        return [e, (10 * u - va) / 0.1, (va - ve) / 0.4, ve - vt, dys]
    r = solve_ivp(f, (0, 20), [0, 100 * Kd, 0, 0, 0], t_eval=t, method="RK45", rtol=rtol, atol=atol); e = 1 - r.y[3]
    return np.trapezoid(t * e * e, t)
print(f'{"set":24s} {"tf + step":>10s} {"RK45 tight":>11s} {"RK45 default":>13s} {"peak":>7s}')
for name, g in SETS:
    C = g[0] + g[1] / s + g[2] * s; T = ct.minreal(ct.feedback(C * G, H), verbose=False); _, y = ct.step_response(T, t)
    print(f"{name:24s} {np.trapezoid(t * (1 - y) ** 2, t):10.6f} {ode(g, 1e-11, 1e-13):11.6f} {ode(g, 1e-3, 1e-6):13.6f} {y.max():7.4f}")
