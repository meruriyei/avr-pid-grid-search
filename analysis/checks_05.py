"""检验 Gozde 式(5) 的第三种读法：u_g 为控制器输出。理想 PID 的输出含冲激，这里用带微分滤波的 PID（N=100、1000）使其有定义。
目标取 ∫t·u²dt 与 ∫t·(u-u_ss)²dt 两种，界 [0.2,2]^3。项目根目录运行。"""
import json, os, numpy as np
np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
P4 = np.polymul(np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1, 1]), [0.01, 1])
TRIO = np.array([[1.6524, 0.4083, 0.3654], [1.7774, 0.3827, 0.3184], [1.9499, 0.4430, 0.3427]])
def u_resp(g, N, t):
    kp, ki, kd = g.T; n = len(g); cn = np.stack([kp + kd * N, kp * N + ki, ki * N], 1)
    num = np.stack([np.polymul(c, P4) for c in cn])  # degree 6
    den = np.tile(np.polymul(np.polymul([1, 0], [1, N]), P4), (n, 1)).astype(float); den[:, 4:] += 10 * cn
    k = 6; comp = np.zeros((n, k, k)); comp[:, 0, :] = -den[:, 1:] / den[:, :1]; comp[:, 1:, :-1] = np.eye(k - 1)
    p = np.linalg.eigvals(comp); st = p.real.max(1) < 0
    Np = sum(num[:, i, None] * p ** (6 - i) for i in range(7)); dD = sum((k - i) * den[:, i, None] * p ** (k - 1 - i) for i in range(k))
    return 0.1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
def search(f, lo=0.2, hi=2.0):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(5):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
out = []
for N in (100.0, 1000.0):
    for T in (2.0, 10.0):
        t = np.arange(0, T + 5e-4, 1e-3)
        for name, off in (("t*u^2", 0.0), ("t*(u-uss)^2", 0.1)):
            def f(g):
                o = []
                for i in range(0, len(g), 400):
                    u, st = u_resp(g[i:i + 400], N, t); j = np.trapezoid(t * (u - off) ** 2, dx=1e-3, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
                return np.concatenate(o)
            b, j = search(f); r = f(TRIO) / j
            out.append({"N": N, "T": T, "obj": name, "opt": b.tolist(), "ratio_trio": r.tolist()})
            print(f"N={N:g} T={T:g} {name:<12} 最小点 {np.round(b, 4)} | ABC/PSO/DE 比值 {np.round(r, 2)}", flush=True)
json.dump(out, open(os.path.join(HERE, "data", "ug_controller_output.json"), "w"), indent=1)
