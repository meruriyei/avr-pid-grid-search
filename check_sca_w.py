"""SCA（Hekimoğlu 2019）：Gaing 准则 W，β=1，界 [0.2,2]^3。其印刷的 J=0.2844 由印刷指标按"Mp 取超调小数、5% 带"得到。
按这一读法在盒内求网格加随机加密的最好值，并算该文增益、Gaing 2004 增益的 W。T=5 s，分批 500 组。项目根目录运行。"""
import json, numpy as np, avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); tt = np.arange(0, 5.0005, 1e-3)
def W(g, beta=1.0, band=0.05):
    o = []
    for i in range(0, len(g), 500):
        y, st = P.responses(g[i:i + 500], tt); pk = y.max(1); tr = tt[np.argmax(y >= .9, 1)] - tt[np.argmax(y >= .1, 1)]
        ob = np.abs(y - 1) > band; last = y.shape[1] - 1 - np.argmax(ob[:, ::-1], 1); ts = np.where(ob.any(1), tt[np.minimum(last + 1, len(tt) - 1)], 0.0)
        w = (1 - np.exp(-beta)) * (np.maximum(pk - 1, 0) + np.abs(1 - y[:, -1])) + np.exp(-beta) * (ts - tr); w[~st | ~(y >= .9).any(1)] = np.inf; o.append(w)
    return np.concatenate(o)
lo, hi = np.full(3, 0.2), np.full(3, 2.0); rng = np.random.default_rng(3); out = {}
G0 = np.stack(np.meshgrid(*[np.linspace(0.2, 2.0, 46)] * 3, indexing="ij"), -1).reshape(-1, 3)
for band in (0.05, 0.02):
    w = W(G0, band=band); idx = np.argsort(w)[:30]; pool, pw = G0[idx], w[idx]; sg = 0.02
    for r in range(6):
        C = np.clip(pool[rng.integers(0, 30, 6000)] + sg * rng.standard_normal((6000, 3)), lo, hi); wc = W(C, band=band)
        A, B = np.vstack([pool, C]), np.concatenate([pw, wc]); idx = np.argsort(B)[:30]; pool, pw = A[idx], B[idx]; sg *= 0.6
    pub = {"SCA": (0.9826, 0.8337, 0.4982), "Gaing": (0.6570, 0.5389, 0.2458), "IKA": (1.0426, 1.0093, 0.5999)}
    wp = {k: float(W(np.array([g]), band=band)[0]) for k, g in pub.items()}
    out[str(band)] = {"best": pool[0].tolist(), "Wbest": float(pw[0]), "pub": wp}
    print(f"带 {band:.0%}: 盒内最好 {np.round(pool[0], 4)} W={pw[0]:.4f} | " + "  ".join(f"{k} W={v:.4f} (×{v / pw[0]:.2f})" for k, v in wp.items()), flush=True)
json.dump(out, open("analysis/data/sca_W.json", "w"), indent=1)
