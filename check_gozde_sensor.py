"""Gozde 式(5) 的被积量印作 u_g，未定义。这里检验另一种读法：误差取传感器输出 e = Vref - Vs。"""
import numpy as np, io, contextlib
import avr_model as P
with contextlib.redirect_stdout(io.StringIO()):
    import check_ika_table3 as K
P.KA = 10.0
def itse_vs(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); out = []
    for i in range(0, len(g), 800):
        gg = g[i:i + 800]; e = 1 - K.resp_vs(gg, t)
        st = P.responses(gg, t[:2])[1]
        j = np.trapezoid(t * e * e, dx=dt, axis=1); j[~st] = np.inf; out.append(j)
    return np.concatenate(out)
np.seterr(all="ignore")
PUB = np.array([[1.6524, 0.4083, 0.3654], [1.7774, 0.3827, 0.3184], [1.9499, 0.4430, 0.3427]])
for T in (1.0, 2.0, 5.0, 10.0):
    lo, hi = 0.2, 2.0
    G = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing='ij'), -1).reshape(-1, 3)
    best = G[np.argmin(itse_vs(G, T))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(5):
        a, b = np.maximum(lo, best - w), np.minimum(hi, best + w)
        G = np.stack(np.meshgrid(*[np.linspace(a[k], b[k], 13) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        best = G[np.argmin(itse_vs(G, T))]; w /= 4
    j = itse_vs(best[None], T)[0]; c = itse_vs(PUB, T)
    print(f"T={T:<4} e=Vref-Vs 穷举 {best[0]:.4f} {best[1]:.4f} {best[2]:.4f} | J/J*: ABC {c[0]/j:.2f} PSO {c[1]/j:.2f} DE {c[2]/j:.2f}", flush=True)
