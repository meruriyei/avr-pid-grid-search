"""GA–BF（Kim 2011，Gaing 的 W 准则）与 WOA（Mosaad 等 2019，ISE，界 [0,1]^3）。项目根目录运行。"""
import json, numpy as np, avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); out = {}
def met(g):
    t = np.arange(0, 30, 1e-4); y = P.responses(np.array([g]), t)[0][0]
    ts = lambda b: (t[np.nonzero(np.abs(y - 1) > b)[0][-1] + 1] if (np.abs(y - 1) > b).any() else 0.0)
    return [round(float(x), 4) for x in ((y.max() - 1) * 100, ts(0.02), ts(0.05), t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)], abs(1 - y[int(5 / 1e-4)]), abs(1 - y[int(2 / 1e-4)]))]
print("== GA–BF 表10：超调% ts2% ts5% tr |1-y(5s)| |1-y(2s)|")
KIM = {0.5: ((0.68233, 0.6138, 0.26782), (1.94, 0.0171, 0.3770, 0.2522, 0.3614)), 1.0: ((0.68002, 0.52212, 0.24401), (1.97, 0.0067, 0.4010, 0.2684, 0.1487)), 1.5: ((0.67278, 0.47869, 0.22987), (1.97, 0.0014, 0.4180, 0.2795, 0.07562))}
for b, (g, pr) in KIM.items():
    m = met(g); out[f"kim{b}"] = m
    W = lambda mo: (1 - np.exp(-b)) * (mo + pr[1]) + np.exp(-b) * (pr[2] - pr[3])
    print(f"  β={b} 重算 {m} | 原文 Mo {pr[0]}% ess {pr[1]} ts {pr[2]} tr {pr[3]} 评价值 {pr[4]}；由原文指标算 W: 超调小数 {W(pr[0] / 100):.4f}, 百分数 {W(pr[0]):.4f}, 峰值 {W(1 + pr[0] / 100):.4f}；倒数 {1 / W(pr[0] / 100):.3f} {1 / W(pr[0]):.3f} {1 / W(1 + pr[0] / 100):.3f}")
def ise(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); j = np.trapezoid((1 - y) ** 2, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
    return np.concatenate(o)
def search(f, lo, hi):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(6):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
print("== WOA：0.7847/0.9961/0.3061，原文 峰值 1.07 tr 0.26 ts 0.555；目标 ISE，界 [0,1]^3（Ki 从 0.01 起）")
g = (0.7847, 0.9961, 0.3061); print("  指标", met(g)); out["woa"] = {"metrics": met(g)}
for T in (1.0, 2.0, 5.0, 10.0):
    f = lambda x: ise(x, T); b, j = search(f, 0.01, 1.0); v = float(f(np.array([g]))[0]); out["woa"][str(T)] = {"opt": b.tolist(), "ratio": v / j}
    print(f"  T={T:g}: ISE(原文增益)={v:.5f} 网格最优 {np.round(b, 3)} J*={j:.5f} 比值 {v / j:.3f}", flush=True)
for nm, crit in (("IAE", lambda e, t: np.abs(e)), ("ITAE", lambda e, t: t * np.abs(e)), ("ITSE", lambda e, t: t * e * e)):
    for T in (2.0, 10.0):
        t = np.arange(0, T + 1e-3, 2e-3)
        def f(x):
            o = []
            for i in range(0, len(x), 800):
                y, st = P.responses(x[i:i + 800], t); j = np.trapezoid(crit(1 - y, t), dx=2e-3, axis=1); j[~st] = np.inf; o.append(j)
            return np.concatenate(o)
        b, j = search(f, 0.01, 1.0); v = float(f(np.array([g]))[0]); print(f"  对照 {nm} T={T:g}: 最优 {np.round(b, 3)} 比值 {v / j:.3f}", flush=True)
json.dump(out, open("analysis/data/fourth_batch.json", "w"), indent=1)
