"""From each published gain set, run a standard local optimiser (Nelder-Mead, i.e. MATLAB's fminsearch) on ITSE, T = 20 s,
with the gains kept inside [0.2, 2]. If the published set were a minimiser, the optimiser would stay there."""
import numpy as np, control as ct
from scipy.optimize import minimize
s = ct.tf("s"); G = 10 / (0.1 * s + 1) * 1 / (0.4 * s + 1) * 1 / (s + 1); H = 1 / (0.01 * s + 1); t = np.arange(0, 20.0005, 2e-3)
def J(g):
    if np.any(np.asarray(g) < 0.2) or np.any(np.asarray(g) > 2.0): return 1e3
    C = g[0] + g[1] / s + g[2] * s; T = ct.minreal(ct.feedback(C * G, H), verbose=False)
    if np.any(np.real(ct.poles(T)) >= 0): return 1e3
    _, y = ct.step_response(T, t); return float(np.trapezoid(t * (1 - y) ** 2, t))
for name, g in (("KA  (Ekinci 2019)", (1.0685, 1.0018, 0.5103)), ("GOA (Hekimoglu 2018)", (1.3825, 1.4608, 0.5462)), ("SSA (Ekinci 2018)", (1.3381, 1.1204, 0.6361))):
    r = minimize(J, g, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxfev": 2000})
    print(f"{name:22s} start J = {J(g):.6f}  ->  after {r.nfev:4d} evaluations J = {r.fun:.6f} at ({r.x[0]:.4f}, {r.x[1]:.4f}, {r.x[2]:.4f})")
