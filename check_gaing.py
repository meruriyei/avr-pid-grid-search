"""Gaing 2004：W = (1-e^-β)(Mp+Ess) + e^-β(ts-tr)，评价值 f=1/W；界 kp[0,1.5] ki[0,1] kd[0,1]。
表II：β=1.0 → 0.6570/0.5389/0.2458，Mp 1.16%，ts 0.4025，tr 0.2767，f=1.4583；
      β=1.5 → 0.6254/0.4577/0.2187，Mp 0.44%，ts 0.4528，tr 0.3070，f=1.2303。
(1) 反推 Mp 以什么量纲进入 W；(2) 重算指标；(3) 在同一界上穷举 W 的最小值。"""
import numpy as np
import avr_model as P
P.KA = 10.0
T, dt = 5.0, 1e-3
t = np.arange(0, T + dt / 2, dt)

def feats(g, band):
    out = []
    for i in range(0, len(g), 1500):
        y, st = P.responses(g[i:i + 1500], t)
        peak = y.max(1)
        tr = t[np.argmax(y >= 0.9, 1)] - t[np.argmax(y >= 0.1, 1)]
        o = np.abs(y - 1) > band
        last = y.shape[1] - 1 - np.argmax(o[:, ::-1], 1)
        ts = np.where(o.any(1), t[np.minimum(last + 1, len(t) - 1)], 0.0)
        ess = np.abs(1 - y[:, -1])
        bad = ~st | ~(y >= 0.9).any(1) | ~np.isfinite(peak)
        f = np.stack([peak, ts, tr, ess], 1); f[bad] = np.nan
        out.append(f)
    return np.concatenate(out)

def W(f, beta, mode):
    mp = f[:, 0] if mode == "peak" else np.maximum(f[:, 0] - 1, 0)
    w = (1 - np.exp(-beta)) * (mp + f[:, 3]) + np.exp(-beta) * (f[:, 1] - f[:, 2])
    return np.where(np.isnan(w), np.inf, w)

np.seterr(all="ignore")
PUB = {1.0: (0.6570, 0.5389, 0.2458, 1.16, 0.4025, 0.2767, 1.4583), 1.5: (0.6254, 0.4577, 0.2187, 0.44, 0.4528, 0.3070, 1.2303)}
print("一、用原文自报的 Mp、ts、tr 代回公式（Ess=0）")
for b, r in PUB.items():
    for nm, mp in (("超调小数", r[3] / 100), ("超调百分数", r[3]), ("峰值 1+超调", 1 + r[3] / 100)):
        w = (1 - np.exp(-b)) * mp + np.exp(-b) * (r[4] - r[5])
        print(f"  β={b} Mp取{nm:<8} 1/W={1 / w:8.4f}   原文 f={r[6]}")
print("\n二、重算指标（T=5 s）")
for band in (0.02, 0.05):
    for b, r in PUB.items():
        f = feats(np.array([r[:3]]), band)[0]
        print(f"  β={b} 带{band:.0%} 重算 超调{(f[0]-1)*100:.2f}% ts={f[1]:.4f} tr={f[2]:.4f} Ess={f[3]:.4f} | 原文 {r[3]}% {r[4]} {r[5]}")
print("\n三、穷举（界同原文；ki 从 0.01 起，ki=0 无积分作用不计）")
lo, hi = np.array([0.0, 0.01, 0.0]), np.array([1.5, 1.0, 1.0])
G0 = np.stack(np.meshgrid(*[np.linspace(lo[k], hi[k], 51) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
for band in (0.02, 0.05):
    F0 = feats(G0, band)
    for b, r in PUB.items():
        for mode in ("peak", "overshoot"):
            w0 = W(F0, b, mode); best = G0[np.argmin(w0)]; wd = (hi - lo) / 50
            for _ in range(3):
                a, c = np.maximum(lo, best - 2 * wd), np.minimum(hi, best + 2 * wd)
                G = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 21) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
                best = G[np.argmin(W(feats(G, band), b, mode))]; wd = wd / 5
            fb = feats(best[None], band); wb = W(fb, b, mode)[0]
            wp = W(feats(np.array([r[:3]]), band), b, mode)[0]
            print(f"  带{band:.0%} β={b} Mp={mode:<9} 穷举 {best[0]:.4f} {best[1]:.4f} {best[2]:.4f} W={wb:.4f} (超调{(fb[0,0]-1)*100:.2f}% ts={fb[0,1]:.3f} tr={fb[0,2]:.3f}) | 原文增益 W={wp:.4f} 比值 {wp / wb:.3f}", flush=True)
