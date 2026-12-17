"""对十二组已发表 ITSE 增益统一做同一项检验：从该组增益出发运行 Nelder–Mead（界内，盒 [0.2,2]^3），看终点和终值。
T=10 s；三篇写明 T=20 s 的来源另用 T=20 s。需 numpy、scipy（临时环境）。项目根目录运行。"""
import json, os, sys, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
S = [("SFS", (1.2837, 1.3392, 0.7780)), ("GSA", (1.4379, 1.2208, 0.7363)), ("SSA", (1.3381, 1.1204, 0.6361)), ("KA", (1.0685, 1.0018, 0.5103)), ("GOA", (1.3825, 1.4608, 0.5462)),
     ("TSA", (1.1281, 0.9567, 0.5671)), ("MOL", (0.9877, 0.7780, 0.5014)), ("LUS", (1.2012, 0.9096, 0.4593)), ("BBO", (1.2464, 0.5893, 0.4596)),
     ("ABC", (1.6524, 0.4083, 0.3654)), ("PSO", (1.7774, 0.3827, 0.3184)), ("DE", (1.9499, 0.4430, 0.3427))]
def J(T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt)
    def f(g):
        g = np.asarray(g, float)
        if np.any(g < 0.2) or np.any(g > 2.0): return 1e3
        y, st = P.responses(g[None], t)
        return float(np.trapezoid(t * (1 - y[0]) ** 2, dx=dt)) if st[0] else 1e3
    return f
out = []
for T in (10.0, 20.0, 2.0):
    f = J(T); ref = None
    for n, g in S:
        if T == 20.0 and n not in ("SSA", "KA", "GOA"): continue
        if T == 2.0 and n != "SFS": continue
        r = minimize(f, g, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-11, "maxfev": 3000})
        out.append(dict(set=n, T=T, J0=f(g), J1=float(r.fun), x=[float(v) for v in r.x], nfev=int(r.nfev)))
        print(f"T={T:g} {n:4s} 起点 {f(g):.6f} → {r.fun:.6f} 于 ({r.x[0]:.4f}, {r.x[1]:.4f}, {r.x[2]:.4f})，{r.nfev} 次评估", flush=True)
json.dump(out, open("analysis/data/checks_17.json", "w"), indent=1)
ends = np.array([o["x"] for o in out if o["T"] == 10.0]); print("T=10 s 十二个终点的坐标范围:", ends.min(0).round(4), ends.max(0).round(4), "评估次数", min(o["nfev"] for o in out if o["T"] == 10.0), "–", max(o["nfev"] for o in out if o["T"] == 10.0))
