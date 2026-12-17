"""二审后的补充计算（项目根目录运行）。
(i) 目标函数的离散实现：定步长 h 的矩形求和（h=0.01/0.05/0.1 s），看最小点和各组比值是否改变。
(ii) 仿真时长细扫：T=0.5…6 s 步长 0.25 s，另加 8、10 s，各组增益的 J/J*(T) 及其对 T 的最小值。"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {"ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427), "MOL": (0.9877, 0.7780, 0.5014),
        "LUS": (1.2012, 0.9096, 0.4593), "BBO": (1.2464, 0.5893, 0.4596), "GSA": (1.4379, 1.2208, 0.7363), "SFS": (1.2837, 1.3392, 0.7780), "TSA": (1.1281, 0.9567, 0.5671)}
G = np.array(list(SETS.values()))
def cost_fn(T, h, rule):
    t = np.arange(0, T + h / 2, h)
    def f(g):
        o = []
        for i in range(0, len(g), 800):
            y, st = P.responses(g[i:i + 800], t); q = t * (1 - y) ** 2
            j = np.trapezoid(q, dx=h, axis=1) if rule == "trap" else h * q[:, 1:].sum(1)
            j[~st] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo=0.2, hi=2.0):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3)
    b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(6):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
        b = X[np.argmin(f(X))]; w /= 4
    return b, float(f(b[None])[0])
out = {"discrete": [], "scan": {"T": [], "opt": [], "ratio": {k: [] for k in SETS}}}
for T in (2.0, 10.0):
    for h in (0.01, 0.05, 0.1):
        f = cost_fn(T, h, "rect"); b, j = search(f); r = f(G) / j
        out["discrete"].append({"T": T, "h": h, "opt": b.tolist(), "J": j, "ratio": dict(zip(SETS, r.tolist()))})
        print(f"(i) T={T:g} h={h} 最小点 {np.round(b, 4)} | " + " ".join(f"{k} {x:.2f}" for k, x in zip(SETS, r)), flush=True)
Ts = [round(x, 2) for x in np.arange(0.5, 6.01, 0.25)] + [8.0, 10.0]
for T in Ts:
    f = cost_fn(T, 2e-3, "trap"); b, j = search(f); r = f(G) / j
    out["scan"]["T"].append(T); out["scan"]["opt"].append(b.tolist() + [j])
    for k, x in zip(SETS, r): out["scan"]["ratio"][k].append(float(x))
    print(f"(ii) T={T:g} {np.round(b, 4)}", flush=True)
    json.dump(out, open(os.path.join(HERE, "data", "checks_02.json"), "w"), indent=1)
for k in SETS:
    r = out["scan"]["ratio"][k]; i = int(np.argmin(r)); print(f"(ii) {k}: 最小比值 {min(r):.4f} 出现在 T={Ts[i]} s")
