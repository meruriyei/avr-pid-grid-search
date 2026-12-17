"""普查的两项初步分析（项目根目录运行，分批）。
(a) Çavdar 2024 的 20 组 PID-ITAE 增益：按其写明的设置（ITAE，T=2 s，盒 [0.001,3]^3）与网格参考最优比较。
(b) 开放获取中不复现的几组：试 PI-D 与并联滤波 N=100 两种读法，以及"阶跃在 1 s 施加"对上升/调节时间读数的影响。"""
import json, os, sys, glob, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
exec(open("analysis/checks_04.py", encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": "analysis/checks_04.py"})
exec(open("analysis/checks_10.py", encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": "analysis/checks_10.py"})
def itae(g, T=2.0, dt=1e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 500):
        y, st = P.responses(g[i:i + 500], t); j = np.trapezoid(t * np.abs(1 - y), dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
    return np.concatenate(o)
def search(f, lo, hi, rounds=7):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 25)] * 3, indexing="ij"), -1).reshape(-1, 3); v = f(X); idx = np.argsort(v)[:4]; best = (np.inf, None)
    for b0 in X[idx]:                                   # ITAE 多峰：从最好的四个粗网格点分别细化
        b = b0.copy(); w = np.full(3, (hi - lo) / 12)
        for _ in range(rounds):
            a, c = np.maximum(lo, b - w), np.minimum(hi, b + w); G = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); vv = f(G); b = G[np.argmin(vv)]; w /= 3
        if vv.min() < best[0]: best = (float(vv.min()), b)
    return best
out = {}
R = {r["id"]: r for f in sorted(glob.glob("census/extraction/batch*-result.json")) if "batch10" not in f for r in json.load(open(f))}
S = [(s["algorithm"], [float(s[k]) for k in ("Kp", "Ki", "Kd")], s.get("objective_value")) for s in R["W4393064789"]["pid_sets"] if "ITAE" in s["algorithm"]]
J, b = search(itae, 0.001, 3.0); r = itae(np.array([g for _, g, _ in S])) / J
print(f"(a) ITAE, T=2 s, 盒 [0.001,3]^3：网格最优 {np.round(b, 4)} J*={J:.6f}")
for (n, g, ov), x in zip(S, r): print(f"    {n:18s} {g} 印刷目标值 {ov}  J/J* = {x:.4f}")
out["cavdar_itae"] = {"opt": b.tolist(), "J": J, "ratios": dict(zip([n for n, _, _ in S], r.tolist()))}
print("    比值范围 %.4f–%.4f；在 1%% 以内的 %d/%d" % (r.min(), r.max(), (r <= 1.01).sum(), len(r)))
# (b)
t = np.arange(0, 30, 1e-4)
def met(y):
    pk = y.max(); tr = t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]; ts = [t[min(np.nonzero(np.abs(y - 1) > q)[0][-1] + 1, len(t) - 1)] if (np.abs(y - 1) > q).any() else 0.0 for q in (.01, .02, .05)]
    return [round(float(v), 3) for v in (pk, tr, *ts)]
for name, g, pr in (("EDO 2024 (Frontiers)", (1.0, 0.3137, 0.1807), "峰值 1.107, ts(1%) 1.5, tr 0.76"), ("TS 2024 (Frontiers)", (1.0, 0.2971, 0.1821), "峰值 1.099, ts(1%) 1.075, tr 0.76"),
                    ("HS-DMOA 2024 (Sci Rep)", (1.004, 0.3347, 0.2009), "峰值 1.08, ts 1.1, tr 0.3"), ("PSO-GWO 2024", (1.1035, 0.9122, 0.4378), "峰值 1.1621, ts 0.8043, tr 0.1358"),
                    ("CSA 2022", (0.9265, 0.645, 0.2875), "峰值 1.12, ts 0.9, tr 0.198"), ("TLBO-ITAE 2022", (1.2298, 1.8472, 0.3944), "峰值 1.1636, ts 0.8533, tr 0.1623")):
    G1 = np.array([g]); a = met(P.responses(G1, t)[0][0]); p = met(n10["resp"](G1, t, "PI-D")[0][0]); f = met(n4["resp"](G1, 100, t)[0][0])
    out[name] = {"ideal": a, "PI-D": p, "N100": f}; print(f"(b) {name:24s} [峰值,tr,ts1%,ts2%,ts5%] 理想 {a} | PI-D {p} | 滤波 {f} | 印 {pr}")
json.dump(out, open("census/analysis_first.json", "w"), ensure_ascii=False, indent=1)
