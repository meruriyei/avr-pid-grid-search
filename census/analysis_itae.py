"""普查中以 ITAE 为单一目标、且印刷指标可复现的增益组：与网格参考最优比较。来源未写明时长的，给出 T=2、5、10、20 s 四个时长下的比值。
盒取来源所述；未述的取 [0.2,2]^3 并注明。项目根目录运行（分批 500）。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
def itae_f(T, dt=1e-3):
    t = np.arange(0, T + dt / 2, dt)
    def f(g):
        o = []
        for i in range(0, len(g), 400):
            y, st = P.responses(g[i:i + 400], t); j = np.trapezoid(t * np.abs(1 - y), dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo, hi):
    X = np.stack(np.meshgrid(*[np.linspace(l, h, 23) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3); v = f(X); best = (np.inf, None)
    for b0 in X[np.argsort(v)[:5]]:
        b = b0.copy(); w = (np.array(hi) - np.array(lo)) / 11
        for _ in range(6):
            a, c = np.maximum(lo, b - w), np.minimum(hi, b + w); G = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 11) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); vv = f(G); b = G[np.argmin(vv)]; w = w / 3
        if vv.min() < best[0]: best = (float(vv.min()), b)
    return best
SETS = [("Çavdar 2024, 18 algorithms (common point)", (1.4254, 1.007, 0.545), (0.001, 3), 2.0), ("Çavdar 2024, GSA", (1.6231, 1.1772, 0.6559), (0.001, 3), 2.0), ("Çavdar 2024, HS", (1.5443, 1.1144, 0.6221), (0.001, 3), 2.0),
        ("NMR 2023", (0.9487, 0.7096, 0.3713), (0.2, 2), None), ("Comparative 2022, PSO", (0.7027, 0.5471, 0.37852), (0.2, 2), None), ("Comparative 2022, CSO", (0.6999, 0.54672, 0.37904), (0.2, 2), None),
        ("Comparative 2022, MFO", (1.5643, 1.0713, 0.5132), (0.2, 2), None), ("Comparative 2022, WCO", (1.4802, 1.0153, 0.4809), (0.2, 2), None), ("Comparative 2022, HCO", (0.59, 0.42, 0.2), (0.2, 2), None)]
ref = {}; out = []
for T in (2.0, 5.0, 10.0, 20.0):
    for box in ((0.001, 3), (0.2, 2)):
        if box == (0.001, 3) and T != 2.0: continue
        f = itae_f(T); J, b = search(f, [box[0]] * 3, [box[1]] * 3); ref[(T, box)] = (J, b, f); print(f"ITAE 参考最优 T={T:g} 盒{box}: {np.round(b, 4)} J*={J:.6f}", flush=True)
for name, g, box, T in SETS:
    Ts = [T] if T else [2.0, 5.0, 10.0, 20.0]; r = {t: float(ref[(t, box)][2](np.array([g]))[0] / ref[(t, box)][0]) for t in Ts}
    out.append({"set": name, "g": g, "box": box, "ratios": r}); print(f"{name:44s} {g} " + "  ".join(f"T={t:g}: {v:.3f}" for t, v in r.items()))
json.dump({"ref": {f"{k[0]}|{k[1]}": {"J": v[0], "opt": v[1].tolist()} for k, v in ref.items()}, "sets": out}, open("census/analysis_itae.json", "w"), ensure_ascii=False, indent=1)
