"""核实审稿人的发现：ITAE 的误差若取在传感器输出（e = 1 − y_s），T=2 s、盒 [0.001,3]^3 上的最优点是否就是 Çavdar 2024 的公共点。
项目根目录运行，分批 400。"""
import json, os, sys, glob, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
def resp_sensor(g, t):
    kp, ki, kd = g.T; n = len(g); D = np.tile(P.OPEN_S, (n, 1)).astype(float); D[:, 3] += 10 * kd; D[:, 4] += 10 * kp; D[:, 5] += 10 * ki
    C = np.zeros((n, 5, 5)); C[:, 0, :] = -D[:, 1:] / D[:, :1]; C[:, 1:, :-1] = np.eye(4); p = np.linalg.eigvals(C); st = p.real.max(1) < 0
    N = 10 * np.stack([kd, kp, ki], 1); Np = sum(N[:, k, None] * p ** (2 - k) for k in range(3)); dD = sum((5 - k) * D[:, k, None] * p ** (4 - k) for k in range(5))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
def f(g, T=2.0, dt=1e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 400):
        y, st = resp_sensor(g[i:i + 400], t); j = np.trapezoid(t * np.abs(1 - y), dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
    return np.concatenate(o)
lo, hi = 0.001, 3.0
X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 25)] * 3, indexing="ij"), -1).reshape(-1, 3); v = f(X); best = (np.inf, None)
for b0 in X[np.argsort(v)[:6]]:
    b = b0.copy(); w = np.full(3, (hi - lo) / 12)
    for _ in range(7):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w); G = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 11) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); vv = f(G); b = G[np.argmin(vv)]; w /= 3
    if vv.min() < best[0]: best = (float(vv.min()), b)
J, b = best; print(f"ITAE（误差取传感器输出）T=2 s 盒[0.001,3]^3：最优 {np.round(b, 4)} J*={J:.6f}")
R = {r["id"]: r for fn in sorted(glob.glob("census/extraction/batch*-result.json")) if "batch10" not in fn for r in json.load(open(fn))}
S = [(s["algorithm"], [float(s[k]) for k in ("Kp", "Ki", "Kd")], s.get("objective_value")) for s in R["W4393064789"]["pid_sets"] if "ITAE" in s["algorithm"]]
r = f(np.array([g for _, g, _ in S])) / J; vals = f(np.array([g for _, g, _ in S]))
for (n, g, ov), x, val in zip(S, r, vals): print(f"  {n:16s} {g} 印刷目标值 {ov} 我算 {val:.4f} 比值 {x:.4f}")
print("比值 ≤1.0002 的组数", int((r <= 1.0002).sum()), "/", len(r), "；最大", round(float(r.max()), 4))
json.dump({"opt": b.tolist(), "J": J, "ratios": dict(zip([n for n, _, _ in S], r.tolist())), "values": dict(zip([n for n, _, _ in S], vals.tolist()))}, open("census/analysis_itae_sensor.json", "w"), indent=1)
