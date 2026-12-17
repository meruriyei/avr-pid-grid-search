"""一审后的补充计算（在项目根目录运行）。
(a) 式(3) 与状态空间 RK4 积分互校；(b) 积分步长敏感性；(c) 粗网格局部极小个数；
(d) Kd=Kd* 截面平坦区范围（细网格）；(e) Gaing 准则（超调形式、2% 带）的稠密搜索；
(f) 图2 改为对 Kd 取最小的剖面；(g) 附录表（Duman 16 组、Panda 4 组）。"""
import json, os, sys, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P.KA = 10.0; np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
SETS = {"PSO-G": (0.6570, 0.5389, 0.2458), "ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427),
        "MOL": (0.9877, 0.7780, 0.5014), "LUS": (1.2012, 0.9096, 0.4593), "BBO": (1.2464, 0.5893, 0.4596), "GSA": (1.4379, 1.2208, 0.7363),
        "SFS": (1.2837, 1.3392, 0.7780), "SOS": (0.5693, 0.4097, 0.1750), "IKA": (1.0426, 1.0093, 0.5999), "TSA": (1.1281, 0.9567, 0.5671)}
def itse(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); e = 1 - y
        j = np.trapezoid(t * e * e, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
    return np.concatenate(o)
# (a) RK4 on controllable canonical form of N(s)/D(s)
def rk4(g, T=10.0, h=1e-4):
    kp, ki, kd = g
    D = P.OPEN_S.copy(); D[3] += 10 * kd; D[4] += 10 * kp; D[5] += 10 * ki
    N = 10 * np.array([0.01 * kd, 0.01 * kp + kd, 0.01 * ki + kp, ki])
    a = D[1:] / D[0]; A = np.zeros((5, 5)); A[0] = -a; A[1:, :-1] = np.eye(4); B = np.zeros(5); B[0] = 1 / D[0]
    C = np.zeros(5); C[1:] = N
    x = np.zeros(5); n = int(round(T / h)); y = np.empty(n + 1); y[0] = 0
    f = lambda x: A @ x + B
    for k in range(n):
        k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); y[k + 1] = C @ x
    return y
t = np.arange(0, 10 + 5e-5, 1e-4); md = 0
for k, g in SETS.items():
    d = np.abs(rk4(g) - P.responses(np.array([g]), t)[0][0]).max(); md = max(md, d)
out["rk4_max_abs_diff"] = float(md); print("(a) RK4 vs 式(3) 最大偏差", md, flush=True)
# (b)
gs = np.array([[1.4381, 1.2204, 0.7361], [1.2837, 1.3392, 0.7780]])
for T, g in ((10.0, gs[:1]), (2.0, gs[1:])):
    a, b = itse(g, T, 2e-3)[0], itse(g, T, 1e-4)[0]; out[f"dt_rel_T{T:g}"] = float(abs(a - b) / b); print("(b) 步长 2ms vs 0.1ms 相对差", T, abs(a - b) / b)
# (c)
ax = np.linspace(0.2, 2, 21); G = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)
for T in (1.0, 2.0, 5.0, 10.0):
    Z = itse(G.reshape(-1, 3), T).reshape(21, 21, 21); Zp = np.pad(Z, 1, constant_values=np.inf); cnt = 0
    for i in range(21):
        for j in range(21):
            for k in range(21):
                nb = Zp[i:i + 3, j:j + 3, k:k + 3].copy(); c = nb[1, 1, 1]; nb[1, 1, 1] = np.inf
                cnt += c < nb.min()
    out[f"local_minima_T{T:g}"] = int(cnt); print("(c) 粗网格严格局部极小个数 T=", T, cnt, flush=True)
# (d)
d = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); i10 = d["T"].index(10.0); go, jo = d["opt"][i10][:3], d["opt"][i10][3]
kp = np.arange(0.2, 2.0001, 0.004); ki = np.arange(0.2, 2.0001, 0.004); KP, KI = np.meshgrid(kp, ki, indexing="ij")
Z = itse(np.stack([KP.ravel(), KI.ravel(), np.full(KP.size, go[2])], 1), 10.0).reshape(KP.shape) / jo
for lev in (1.02, 1.10):
    m = Z <= lev; r = [float(kp[m.any(1)].min()), float(kp[m.any(1)].max()), float(ki[m.any(0)].min()), float(ki[m.any(0)].max())]
    out[f"flat_{lev}"] = r; print("(d)", lev, r, flush=True)
# (e) Gaing W, overshoot form
tt = np.arange(0, 5.0005, 1e-3)
def Wov(g, beta, band=0.02):
    o = []
    for i in range(0, len(g), 1500):
        y, st = P.responses(g[i:i + 1500], tt); pk = y.max(1)
        tr = tt[np.argmax(y >= .9, 1)] - tt[np.argmax(y >= .1, 1)]
        ob = np.abs(y - 1) > band; last = y.shape[1] - 1 - np.argmax(ob[:, ::-1], 1)
        ts = np.where(ob.any(1), tt[np.minimum(last + 1, len(tt) - 1)], 0.0)
        w = (1 - np.exp(-beta)) * (np.maximum(pk - 1, 0) + np.abs(1 - y[:, -1])) + np.exp(-beta) * (ts - tr)
        w[~st | ~(y >= .9).any(1) | ~np.isfinite(pk)] = np.inf; o.append(w)
    return np.concatenate(o)
lo, hi = np.array([0, 0.01, 0]), np.array([1.5, 1, 1]); rng = np.random.default_rng(1)
G0 = np.stack(np.meshgrid(*[np.linspace(lo[k], hi[k], 61) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
for beta, pub in ((1.0, (0.6570, 0.5389, 0.2458)), (1.5, (0.6254, 0.4577, 0.2187))):
    w = Wov(G0, beta); idx = np.argsort(w)[:30]; pool, pw = G0[idx], w[idx]; sg = 0.02
    for r in range(8):
        C = np.clip(pool[rng.integers(0, len(pool), 30000)] + sg * rng.standard_normal((30000, 3)), lo, hi); wc = Wov(C, beta)
        allg, allw = np.vstack([pool, C]), np.concatenate([pw, wc]); idx = np.argsort(allw)[:30]; pool, pw = allg[idx], allw[idx]; sg *= 0.6
    wp = Wov(np.array([pub]), beta)[0]; out[f"W_beta{beta}"] = {"best": pool[0].tolist(), "Wbest": float(pw[0]), "Wpub": float(wp), "ratio": float(wp / pw[0])}
    print("(e) β", beta, pool[0], pw[0], "原文增益", wp, "比值", wp / pw[0], flush=True)
json.dump(out, open(os.path.join(HERE, "data", "checks_01.json"), "w"), indent=1, ensure_ascii=False)
# (f) profile over Kd
kp = np.linspace(0.2, 2, 61); ki = np.linspace(0.2, 2, 61); kd = np.linspace(0.2, 2, 46)
GG = np.stack(np.meshgrid(kp, ki, kd, indexing="ij"), -1).reshape(-1, 3)
Zp = itse(GG, 10.0).reshape(61, 61, 46).min(2) / jo
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42})
sty = {"ABC": ("#1f77b4", "o"), "PSO": ("#1f77b4", "s"), "DE": ("#1f77b4", "^"), "MOL": ("#7f7f7f", "v"), "LUS": ("#7f7f7f", "D"),
       "BBO": ("#7f7f7f", "x"), "TSA": ("#7f7f7f", "+"), "GSA": ("#d62728", "o"), "SFS": ("#d62728", "s")}
fig, ax = plt.subplots(figsize=(3.4, 2.9))
cs = ax.contour(*np.meshgrid(kp, ki, indexing="ij"), Zp, levels=[1.02, 1.1, 1.25, 1.5, 2, 3], colors="k", linewidths=0.6)
ax.clabel(cs, levels=[1.1, 1.25, 1.5, 2, 3], fmt="%g", fontsize=6)
off = {"ABC": (-8, 6), "PSO": (-6, -11), "DE": (-4, 6), "TSA": (-17, 2), "LUS": (5, -8), "SFS": (-17, 3), "GSA": (6, -2), "MOL": (-20, -3), "BBO": (5, 2)}
for k, (c, m) in sty.items():
    g = SETS[k]; ax.plot(g[0], g[1], m, color=c, ms=4.5, mfc="none" if m not in "x+" else c, clip_on=False)
    ax.annotate(k, (g[0], g[1]), textcoords="offset points", xytext=off[k], fontsize=6.5, color=c)
ax.plot(go[0], go[1], "*", color="k", ms=7)
ax.set_xlabel(r"$K_p$"); ax.set_ylabel(r"$K_i$"); ax.set_xlim(0.2, 2.02); ax.set_ylim(0.2, 2)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, "figures", "fig_landscape.pdf")); print("(f) 图已重画", flush=True)
# (g) appendix tables from earlier result files
root = os.path.dirname(HERE); rows = []
for ln in open(os.path.join(root, "check_gsa_table5_output.txt"), encoding="utf-8"):
    p = [x.strip() for x in ln.split("|")]
    if len(p) < 4 or not re.match(r"^\d", p[0]): continue
    kg, crit, T = p[0].split()
    if T != "10": continue
    a, b = p[1].split(), p[2].split(); rows.append(f"{kg} & {crit} & {a[0]} & {a[1]} & {a[2]} & {b[0]} & {b[1]} & {b[2]} & {float(p[3]):.3f}\\\\")
open(os.path.join(HERE, "data", "tab_duman.tex"), "w").write("\n".join(rows) + "\n"); print("(g) Duman 行数", len(rows))
pub = {"IAE": (0.9931, 0.7461, 0.4249), "ISE": (0.9544, 0.9434, 0.9909), "ITAE": (0.5857, 0.4189, 0.1772), "ITSE": (0.9877, 0.7780, 0.5014)}
rat = {k: [] for k in pub}; opt5 = {}
for ln in open(os.path.join(root, "check_panda_output.txt"), encoding="utf-8"):
    p = [x.strip() for x in ln.split("|")]
    if len(p) < 3 or not re.match(r"^\d", p[0]): continue
    T, crit = p[0].split(); rat[crit].append(float(p[2]))
    if T == "5.0": opt5[crit] = p[1].split()
rows = [f"{c} & {pub[c][0]:.4f} & {pub[c][1]:.4f} & {pub[c][2]:.4f} & {opt5[c][0]} & {opt5[c][1]} & {opt5[c][2]} & {min(rat[c]):.2f}--{max(rat[c]):.2f}\\\\" for c in ("IAE", "ISE", "ITAE", "ITSE")]
open(os.path.join(HERE, "data", "tab_panda.tex"), "w").write("\n".join(rows) + "\n"); print(rows)
