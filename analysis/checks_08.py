"""延迟阶跃假设：阶跃在 t0 时刻施加而时间加权从仿真起点算，则目标为 ∫(τ+t0)e²dτ = ITSE + t0·ISE（τ 为阶跃后的时间）。
Simulink 的 Step 模块默认 t0=1 s。对九组 ITSE 增益算 J/J*，界 [0.2,2]^3。项目根目录运行。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427), "MOL": (0.9877, 0.7780, 0.5014),
        "LUS": (1.2012, 0.9096, 0.4593), "BBO": (1.2464, 0.5893, 0.4596), "GSA": (1.4379, 1.2208, 0.7363), "SFS": (1.2837, 1.3392, 0.7780), "TSA": (1.1281, 0.9567, 0.5671)}
G = np.array(list(SETS.values()))
def make(Tp, t0, dt=2e-3):
    t = np.arange(0, Tp + dt / 2, dt)
    def f(g):
        o = []
        for i in range(0, len(g), 800):
            y, st = P.responses(g[i:i + 800], t); j = np.trapezoid((t + t0) * (1 - y) ** 2, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo=0.2, hi=2.0):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(5):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
out = []
for t0 in (1.0, 0.5, 2.0):
    for Tp in (1.0, 2.0, 4.0, 9.0):
        f = make(Tp, t0); b, j = search(f); r = f(G) / j; out.append({"t0": t0, "T_after": Tp, "opt": b.tolist(), "ratio": dict(zip(SETS, r.tolist()))})
        print(f"t0={t0} 阶跃后时长 {Tp:g} 最小点 {np.round(b, 3)} | " + " ".join(f"{k} {x:.2f}" for k, x in zip(SETS, r)), flush=True)
json.dump(out, open(os.path.join(HERE, "data", "delayed_step.json"), "w"), indent=1)
for k in SETS: print(k, "最小比值", round(min(o["ratio"][k] for o in out), 3))
