"""检验"微分带一阶滤波"的假设：C(s)=Kp+Ki/s+Kd·N·s/(s+N)。
对 N 和仿真时长 T 做扫描，求 ITSE 网格最优，并算九组已发表增益（另加 IKA）在同一设置下的 J/J*。项目根目录运行。"""
import json, os, sys
import numpy as np
np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
P4 = np.polymul(np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1, 1]), [0.01, 1])
SETS = {"ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427), "MOL": (0.9877, 0.7780, 0.5014),
        "LUS": (1.2012, 0.9096, 0.4593), "BBO": (1.2464, 0.5893, 0.4596), "GSA": (1.4379, 1.2208, 0.7363), "SFS": (1.2837, 1.3392, 0.7780),
        "TSA": (1.1281, 0.9567, 0.5671), "IKA": (1.0426, 1.0093, 0.5999)}
G = np.array(list(SETS.values()))
def resp(g, N, t):
    kp, ki, kd = g.T; n = len(g); cn = np.stack([kp + kd * N, kp * N + ki, ki * N], 1)
    num = 10 * np.stack([0.01 * cn[:, 0], cn[:, 0] + 0.01 * cn[:, 1], cn[:, 1] + 0.01 * cn[:, 2], cn[:, 2]], 1)
    den = np.tile(np.polymul(np.polymul([1, 0], [1, N]), P4), (n, 1)).astype(float); den[:, 4:] += 10 * cn
    k = 6; comp = np.zeros((n, k, k)); comp[:, 0, :] = -den[:, 1:] / den[:, :1]; comp[:, 1:, :-1] = np.eye(k - 1)
    p = np.linalg.eigvals(comp); st = p.real.max(1) < 0
    Np = sum(num[:, i, None] * p ** (3 - i) for i in range(4)); dD = sum((k - i) * den[:, i, None] * p ** (k - 1 - i) for i in range(k))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
def make(N, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt)
    def f(g):
        o = []
        for i in range(0, len(g), 500):
            y, st = resp(g[i:i + 500], N, t); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo=0.2, hi=2.0):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(5):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
# 自检：N 很大时应回到理想 PID 的结果（T=2 s 最优 1.2837/1.3392/0.7780）
b, j = search(make(1e6, 2.0)); print("自检 N=1e6 T=2:", np.round(b, 4), j, flush=True)
out = []
for N in (10, 20, 50, 100, 200, 500, 1000):
    for T in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0):
        f = make(N, T); b, j = search(f); r = f(G) / j
        out.append({"N": N, "T": T, "opt": b.tolist(), "J": j, "ratio": dict(zip(SETS, r.tolist()))})
        print(f"N={N:<5} T={T:<4} 最优 {np.round(b, 4)} | " + " ".join(f"{k} {x:.3f}" for k, x in zip(SETS, r)), flush=True)
        json.dump(out, open(os.path.join(HERE, "data", "filter_scan.json"), "w"), indent=1)
print("\n各组在扫描范围内的最小比值：")
for k in SETS:
    i = int(np.argmin([o["ratio"][k] for o in out])); o = out[i]; print(f"  {k}: {o['ratio'][k]:.4f} @ N={o['N']} T={o['T']} 该处最优 {np.round(o['opt'], 4)}")
