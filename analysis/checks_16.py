"""外部审稿意见后的两项数值核实（项目根目录运行，全部分批）。
(a) 21^3 粗网格上闭环极点的最小间距分布；间距最小的 200 个点用 RK4 状态空间积分对照留数公式的 ITSE。
(b) 多起点局部搜索：100 个拉丁超立方起点各跑 Nelder–Mead（界内截断），T=10 s 与 T=2 s，看是否都收敛到同一点。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
def poles(g):
    kp, ki, kd = g.T; n = len(g); D = np.tile(P.OPEN_S, (n, 1)); D[:, 3] += 10 * kd; D[:, 4] += 10 * kp; D[:, 5] += 10 * ki
    C = np.zeros((n, 5, 5)); C[:, 0, :] = -D[:, 1:] / D[:, :1]; C[:, 1:, :-1] = np.eye(4); return np.linalg.eigvals(C)
def itse(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 500):
        y, st = P.responses(g[i:i + 500], t); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
    return np.concatenate(o)
def itse_rk4(g, T, dt=2e-4):          # 理想 PID 回路写成 5 阶多项式系统的可控标准形，RK4 积分
    kp, ki, kd = g.T; n = len(g); D = np.tile(P.OPEN_S, (n, 1)).astype(float); D[:, 3] += 10 * kd; D[:, 4] += 10 * kp; D[:, 5] += 10 * ki
    N = 10 * np.stack([0.01 * kd, 0.01 * kp + kd, 0.01 * ki + kp, ki], 1); a = D[:, 1:] / D[:, :1]; b = N / D[:, :1]
    x = np.zeros((n, 5)); J = np.zeros(n); prev = np.zeros(n); K = int(round(T / dt))
    def f(x): return np.concatenate([(1.0 - (a * x).sum(1))[:, None], x[:, :-1]], 1)
    for k in range(K + 1):
        y = (b * x[:, 1:]).sum(1); cur = k * dt * (1 - y) ** 2
        if k: J += 0.5 * dt * (prev + cur)
        prev = cur
        if k == K: break
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3); x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return J
# (a)
G = np.stack(np.meshgrid(*[np.linspace(0.2, 2.0, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); p = poles(G)
d = np.abs(p[:, :, None] - p[:, None, :]); d[:, np.arange(5), np.arange(5)] = np.inf; sep = d.min((1, 2)); st = p.real.max(1) < 0
print("(a) 稳定点 %d/%d；极点最小间距：最小 %.2e，1%% 分位 %.2e，中位 %.2e" % (st.sum(), len(G), sep[st].min(), np.quantile(sep[st], 0.01), np.median(sep[st])), flush=True)
idx = np.argsort(np.where(st, sep, np.inf))[:200]; a1 = itse(G[idx], 10.0, 2e-4); a2 = itse_rk4(G[idx], 10.0); rel = np.abs(a1 - a2) / a2
print("    间距最小的 200 个稳定点：留数公式对 RK4 的 ITSE 相对差 最大 %.2e 中位 %.2e（这些点间距 %.2e–%.2e）" % (rel.max(), np.median(rel), sep[idx].min(), sep[idx].max()), flush=True)
out["poles"] = {"min_sep": float(sep[st].min()), "q01": float(np.quantile(sep[st], 0.01)), "median": float(np.median(sep[st])), "max_rel_diff_200": float(rel.max())}
# (b) 批量 Nelder–Mead：100 个起点并行
def nm(T, n=100, iters=260, seed=0):
    rng = np.random.default_rng(seed); x0 = (np.stack([rng.permutation(n) for _ in range(3)], 1) + rng.random((n, 3))) / n * 1.8 + 0.2
    S = np.repeat(x0[:, None, :], 4, 1); S[:, 1:, :] += 0.15 * np.eye(3)[None]; S = np.clip(S, 0.2, 2.0); F = itse(S.reshape(-1, 3), T).reshape(n, 4); ar = np.arange(n)
    f = lambda X: itse(np.clip(X, 0.2, 2.0), T)
    for _ in range(iters):
        o = np.argsort(F, 1); S = np.take_along_axis(S, o[:, :, None], 1); F = np.take_along_axis(F, o, 1)
        c = S[:, :3].mean(1); xr = np.clip(c + (c - S[:, 3]), 0.2, 2.0); fr = f(xr); xe = np.clip(c + 2 * (c - S[:, 3]), 0.2, 2.0); fe = f(xe)
        xc = c + 0.5 * (S[:, 3] - c); fc = f(xc)
        use_e = (fr < F[:, 0]) & (fe < fr); use_r = (~use_e) & (fr < F[:, 2]); use_c = (~use_e) & (~use_r) & (fc < F[:, 3]); shrink = ~(use_e | use_r | use_c)
        for m, X, FX in ((use_e, xe, fe), (use_r, xr, fr), (use_c, xc, fc)): S[m, 3] = X[m]; F[m, 3] = FX[m]
        if shrink.any():
            S[shrink, 1:] = S[shrink, :1] + 0.5 * (S[shrink, 1:] - S[shrink, :1]); F[shrink, 1:] = itse(S[shrink, 1:].reshape(-1, 3), T).reshape(-1, 3)
    b = F.argmin(1); return x0, S[ar, b], F[ar, b]
hz = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json")))
for T in (10.0, 2.0):
    ref = hz["opt"][hz["T"].index(T)]; x0, xb, fb = nm(T); dist = np.abs(xb - np.array(ref[:3])).max(1); r = fb / ref[3]
    out[f"nm_T{T:g}"] = {"n": 100, "max_ratio": float(r.max()), "min_ratio": float(r.min()), "max_dist": float(dist.max()), "n_within_1e-3": int((dist < 1e-3).sum())}
    print(f"(b) T={T:g} s：100 个起点的终值/J* 最小 {r.min():.7f} 最大 {r.max():.7f}；终点到网格最优点的最大坐标差 {dist.max():.2e}；{(dist < 1e-3).sum()} 个在 0.001 以内", flush=True)
json.dump(out, open(os.path.join(HERE, "data", "checks_16.json"), "w"), indent=1)
