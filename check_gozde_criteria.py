"""Gozde 2011（ABC/PSO/DE，界 [0.2,2]，声称目标 ITSE，仿真时长未写）：
三组增益的 ITSE 是穷举最优的 3–4 倍。这里扫 4 种误差积分 × 多个仿真时长，
看是否存在某种口径使这三组增益接近最优。"""
import numpy as np
import avr_model as P
P.KA = 10.0
NAMES = ["IAE", "ISE", "ITAE", "ITSE"]
def crit(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); out = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); e = 1 - y
        c = np.stack([np.trapezoid(np.abs(e), dx=dt, axis=1), np.trapezoid(e * e, dx=dt, axis=1),
                      np.trapezoid(t * np.abs(e), dx=dt, axis=1), np.trapezoid(t * e * e, dx=dt, axis=1)], 1)
        c[~st] = np.inf; out.append(c)
    return np.concatenate(out)
def optimum_all(T, lo=0.2, hi=2.0):
    res = []
    G0 = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing='ij'), -1).reshape(-1, 3)
    C0 = crit(G0, T)
    for col in range(4):
        best = G0[np.argmin(C0[:, col])]; w = np.full(3, (hi - lo) / 10)
        for _ in range(5):
            a, b = np.maximum(lo, best - w), np.minimum(hi, best + w)
            G = np.stack(np.meshgrid(*[np.linspace(a[k], b[k], 13) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
            best = G[np.argmin(crit(G, T)[:, col])]; w = w / 4
        res.append((best, crit(best[None], T)[0, col]))
    return res
np.seterr(all="ignore")
PUB = np.array([[1.6524, 0.4083, 0.3654], [1.7774, 0.3827, 0.3184], [1.9499, 0.4430, 0.3427]])
print("T    目标  | 穷举最优 Kp Ki Kd        | J/J*: ABC   PSO   DE")
for T in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0):
    opt = optimum_all(T); c = crit(PUB, T)
    for col in range(4):
        g, j = opt[col]
        print(f"{T:<5}{NAMES[col]:<5} | {g[0]:.4f} {g[1]:.4f} {g[2]:.4f} | {c[0,col]/j:8.2f} {c[1,col]/j:6.2f} {c[2,col]/j:6.2f}", flush=True)
