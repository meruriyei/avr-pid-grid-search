"""Kim 2011（GA–BF）：Gaing 的 W 准则，界 kp[0,1.5] ki[0,1] kd[0,1]。按其自身口径（T=2 s，Ess=|1-y(2)|，2% 带，Mp 取超调小数）
求网格加随机加密的最好值，并算三组增益的比值。项目根目录运行。"""
import json, numpy as np, avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); tt = np.arange(0, 2.0005, 1e-3)
def W(g, beta):
    o = []
    for i in range(0, len(g), 1500):
        y, st = P.responses(g[i:i + 1500], tt); pk = y.max(1); tr = tt[np.argmax(y >= .9, 1)] - tt[np.argmax(y >= .1, 1)]
        ob = np.abs(y - 1) > 0.02; last = y.shape[1] - 1 - np.argmax(ob[:, ::-1], 1); ts = np.where(ob.any(1), tt[np.minimum(last + 1, len(tt) - 1)], 0.0)
        w = (1 - np.exp(-beta)) * (np.maximum(pk - 1, 0) + np.abs(1 - y[:, -1])) + np.exp(-beta) * (ts - tr); w[~st | ~(y >= .9).any(1)] = np.inf; o.append(w)
    return np.concatenate(o)
lo, hi = np.array([0, 0.01, 0]), np.array([1.5, 1, 1]); rng = np.random.default_rng(3); out = {}
G0 = np.stack(np.meshgrid(*[np.linspace(lo[k], hi[k], 61) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
KIM = {0.5: (0.68233, 0.6138, 0.26782), 1.0: (0.68002, 0.52212, 0.24401), 1.5: (0.67278, 0.47869, 0.22987)}
for b, g in KIM.items():
    w = W(G0, b); idx = np.argsort(w)[:30]; pool, pw = G0[idx], w[idx]; sg = 0.02
    for r in range(8):
        C = np.clip(pool[rng.integers(0, 30, 30000)] + sg * rng.standard_normal((30000, 3)), lo, hi); wc = W(C, b); A, B = np.vstack([pool, C]), np.concatenate([pw, wc]); idx = np.argsort(B)[:30]; pool, pw = A[idx], B[idx]; sg *= 0.6
    wp = float(W(np.array([g]), b)[0]); out[str(b)] = {"best": pool[0].tolist(), "Wbest": float(pw[0]), "Wpub": wp, "ratio": wp / float(pw[0])}
    print(f"β={b}: 最好 {np.round(pool[0], 4)} W={pw[0]:.4f} | 原文增益 W={wp:.4f} 比值 {wp / pw[0]:.3f}", flush=True)
json.dump(out, open("analysis/data/kim_W.json", "w"), indent=1)
