"""IKA（Ekinci & Hekimoğlu 2019, IEEE Access）按其自身目标 J = 50·ITSE + W 检验。
原文只给 β 的范围 [0.5,1.5]；先由表 3 印刷的 Mp、ts、tr、ZLG 反推 β，再在 [0.2,2]^3 内求网格加随机加密的最好值。
W 取超调小数、2% 带（表 3 的 ts=0.753 只在 2% 带复现；5% 带仅作对照）；ITSE 用机端电压误差。时长原文未写明，取 5、10、20 s。项目根目录运行。"""
import json, numpy as np, avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
ROWS = {"IKA": (15.00, .753, .128, .3247), "PSO39": (18.82, .815, .149, .3640), "DE": (32.85, 2.649, .152, 1.1272),
        "ABC": (25.01, 3.094, .156, 1.2389), "LUS": (15.56, .800, .149, .3381), "PSA": (16.84, .804, .144, .3496),
        "BBO": (15.52, 1.446, .149, .5783), "GOA": (20.53, .971, .130, .4390)}
out = {"beta": {}}
for k, (m, ts, tr, z) in ROWS.items():
    out["beta"][k] = float(-np.log((z - m / 100) / (ts - tr - m / 100)))
print("反推 β：", {k: round(v, 4) for k, v in out["beta"].items()}, flush=True)

def J(g, T, band=0.05, beta=1.0, dt=1e-3, peak=False, parts=False):
    tt = np.arange(0, T + dt / 2, dt); n = max(20, int(2.5e6 / len(tt))); o = []
    for i in range(0, len(g), n):
        y, st = P.responses(g[i:i + n], tt); e = 1 - y
        f = tt * e * e; itse = (f.sum(1) - .5 * (f[:, 0] + f[:, -1])) * dt
        tr = tt[np.argmax(y >= .9, 1)] - tt[np.argmax(y >= .1, 1)]
        ob = np.abs(e) > band; last = y.shape[1] - 1 - np.argmax(ob[:, ::-1], 1)
        ts = np.where(ob.any(1), tt[np.minimum(last + 1, len(tt) - 1)], 0.0)
        mp = y.max(1) if peak else np.maximum(y.max(1) - 1, 0)
        w = (1 - np.exp(-beta)) * (mp + np.abs(e[:, -1])) + np.exp(-beta) * (ts - tr)
        v = 50 * itse + w; v[~st | ~(y >= .9).any(1)] = np.inf
        o.append(np.stack([v, itse, w, y.max(1) - 1, ts, tr], 1) if parts else v)
    return np.concatenate(o)

pub = np.array([[1.0426, 1.0093, 0.5999]])
# J 因 ts 的跳变有多个局部谷：先 73^3 网格（步长 0.025），按最小间距挑出分散的起点，各自独立加密，再合并
G0 = np.stack(np.meshgrid(*[np.linspace(0.2, 2.0, 73)] * 3, indexing="ij"), -1).reshape(-1, 3)

def niches(g, v, k, d):
    keep = []
    for i in np.argsort(v):
        if not np.isfinite(v[i]) or len(keep) == k: break
        if all(np.abs(g[i] - g[j]).max() > d for j in keep): keep.append(i)
    return g[keep]

def search(T, band, seed, w0, k=60, m=60, rounds=16):
    rng = np.random.default_rng(seed); x = niches(G0, w0, k, 0.06); v = J(x, T, band); sg = 0.03
    for r in range(rounds):
        C = np.clip(x[:, None] + sg * rng.standard_normal((len(x), m, 3)), .2, 2.); c = J(C.reshape(-1, 3), T, band).reshape(len(x), m)
        b = c.argmin(1); cb = c[np.arange(len(x)), b]; u = cb < v; x[u] = C[np.arange(len(x)), b][u]; v[u] = cb[u]; sg *= 0.75
    return x[np.argsort(v)], np.sort(v)

for band in (0.02, 0.05):
    w0 = J(G0, 5, band, dt=2e-3)
    for T, seed in ((5, 1), (5, 2), (5, 3), (10, 1), (20, 1)):
        x, v = search(T, band, seed, w0)
        b = J(x[:1], T, band, parts=True)[0]; p = J(pub, T, band, parts=True)[0]
        bk, pk = J(x[:1], T, band, peak=True)[0], J(pub, T, band, peak=True)[0]
        fine = float(J(pub, T, band, dt=2e-4)[0] / J(x[:1], T, band, dt=2e-4)[0])
        out[f"band{band}_T{T}_seed{seed}"] = dict(best=x[0].tolist(), best_parts=b.tolist(), pub_parts=p.tolist(), ratio=float(p[0] / b[0]), ratio_peak=float(pk / bk), ratio_dt2e4=fine)
        print(f"带{band:.0%} T={T} 种子{seed}: 最好 {np.round(x[0],4)} [J,ITSE,W,Mp,ts,tr]={np.round(b,5)} | 原文 {np.round(p,5)} | 比 {p[0]/b[0]:.4f}（峰值形式 {pk/bk:.4f}；dt=0.2ms {fine:.4f}）| 前五谷 {np.round(v[:5],4)}", flush=True)

# 最低谷是一条沿 ts 跳变边界的窄脊：从各次所得最好点出发，按精英协方差采样继续加密
seeds = [o["best"] for k, o in out.items() if k.startswith("band0.02")] + [[.95, .9297, .3587]]
for seed in (1, 2, 3):
    rng = np.random.default_rng(100 + seed); x = np.array(seeds); v = J(x, 10, 0.02); f = 1.0
    for r in range(25):
        S = np.cov(x[:20].T) * 2 + np.eye(3) * (3e-3 * 0.8 ** r) ** 2
        C = np.clip(x[rng.integers(0, min(len(x), 20), 1500)] + rng.multivariate_normal(np.zeros(3), S, 1500), .2, 2.)
        A, B = np.vstack([x, C]), np.concatenate([v, J(C, 10, 0.02)]); i = np.argsort(B)[:40]; x, v = A[i], B[i]
    pr = {T: float(J(pub, T, 0.02)[0] / J(x[:1], T, 0.02)[0]) for T in (5, 10, 20)}; b = J(x[:1], 10, 0.02, parts=True)[0]
    pk = float(J(pub, 10, 0.02, peak=True)[0] / J(x[:1], 10, 0.02, peak=True)[0])
    out[f"ridge_seed{seed}"] = dict(best=x[0].tolist(), parts=b.tolist(), ratio=pr, ratio_peak=pk)
    print(f"窄脊 种子{seed}: {np.round(x[0],5)} {np.round(b,5)} 比 {({k: round(u,4) for k,u in pr.items()})} 峰值形式 {pk:.4f}", flush=True)
json.dump(out, open("analysis/data/ika_J.json", "w"), indent=1)
