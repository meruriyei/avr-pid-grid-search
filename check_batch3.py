"""第三批来源（GOA、SSA、ALO、CAS、WCO）的重算与网格对比。项目根目录运行。"""
import json, numpy as np, avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); out = {}
def crits(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 600):
        y, st = P.responses(g[i:i + 600], t); e = 1 - y; a = np.abs(e)
        c = np.stack([np.trapezoid(a, dx=dt, axis=1), np.trapezoid(e * e, dx=dt, axis=1), np.trapezoid(t * a, dx=dt, axis=1),
                      np.trapezoid(t * e * e, dx=dt, axis=1), np.trapezoid(t * t * e * e, dx=dt, axis=1), np.maximum(y.max(1) - 1, 0)], 1)
        c[~st] = np.inf; o.append(c)
    return np.concatenate(o)
N = {"IAE": 0, "ISE": 1, "ITAE": 2, "ITSE": 3, "ISTSE": 4}
def search(f, lo, hi):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(6):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
def met(g):
    t = np.arange(0, 30, 1e-4); y = P.responses(np.array([g]), t)[0][0]
    ts = lambda b: (t[np.nonzero(np.abs(y - 1) > b)[0][-1] + 1] if (np.abs(y - 1) > b).any() else 0.0)
    return [round(float(x), 4) for x in (y.max(), ts(0.02), ts(0.05), t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)])]
print("== 指标（峰值, ts2%, ts5%, tr）")
S = {"GOA": (1.3825, 1.4608, 0.5462), "SSA": (1.3381, 1.1204, 0.6361), "WCO": (0.8887, 0.3014, 0.2124), "CAS": (0.5613, 0.3670, 0.2326),
     "ALO-IAE": (1.4818, 0.75449, 0.58979), "ALO-ISE": (1.9037, 1.249, 0.60313), "ALO-ITAE": (1.2833, 0.6713, 0.53431), "ALO-ITSE": (0.81918, 0.24366, 0.96832), "ALO-ISTSE": (1.3118, 0.96373, 0.4688)}
for k, g in S.items(): out[k] = {"gains": g, "metrics": met(g)}; print(" ", k, out[k]["metrics"])
print("== GOA、SSA：ITSE，T=20，界 [0.2,2]")
f = lambda g: crits(g, 20.0)[:, 3]; b, j = search(f, 0.2, 2.0)
for k in ("GOA", "SSA"):
    v = float(f(np.array([S[k]]))[0]); out[k].update({"J": v, "ratio": v / j}); print(f"  {k} J={v:.5f} 比值 {v / j:.4f}（J*={j:.6f}）")
print("== WCO：ITAE，T=10，界 [0.2,2]")
f = lambda g: crits(g, 10.0)[:, 2]; b, j = search(f, 0.2, 2.0); v = float(f(np.array([S["WCO"]]))[0]); out["WCO"].update({"J": v, "Jstar": j, "ratio": v / j, "opt": b.tolist()})
print(f"  WCO ITAE={v:.5f} 最优 {np.round(b, 3)} J*={j:.5f} 比值 {v / j:.3f}；原文印 0.0039")
print("== ALO：五种准则 × T，界 [0.2,2]")
for T in (2.0, 5.0, 10.0, 20.0):
    C = lambda g: crits(g, T); row = []
    for nm, col in N.items():
        b, j = search(lambda g: C(g)[:, col], 0.2, 2.0); v = float(C(np.array([S["ALO-" + nm]]))[0, col]); row.append(f"{nm} {v / j:.2f}"); out.setdefault("ALO", {})[f"{nm}@{T:g}"] = {"ratio": v / j, "opt": b.tolist()}
    print(f"  T={T:g}: " + "  ".join(row), flush=True)
print("== CAS：W=0.3·ITAE+0.7·Mp，界 [0.01,2.5]")
for T in (2.0, 5.0, 10.0):
    f = lambda g: (lambda c: 0.3 * c[:, 2] + 0.7 * c[:, 5])(crits(g, T)); b, j = search(f, 0.01, 2.5); v = float(f(np.array([S["CAS"]]))[0]); c = crits(np.array([S["CAS"]]), T)[0]
    out.setdefault("CAS_W", {})[str(T)] = {"W": v, "Wstar": j, "ratio": v / j, "opt": b.tolist()}
    print(f"  T={T:g}: W(原文增益)={v:.4f}（ITAE {c[2]:.4f}, Mp {c[5]:.4f}） 最好 {np.round(b, 3)} W*={j:.4f} 比值 {v / j:.3f}；原文 W=0.0146、十次平均 0.0243", flush=True)
json.dump(out, open("analysis/data/third_batch.json", "w"), indent=1)
