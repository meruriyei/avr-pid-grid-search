"""二审后的补充计算之二（项目根目录运行）。
(1) Duman 16 组重算：加精修（坐标模式搜索），并用 K_G×增益 的不变性自检；(2) Panda 4 组全精度重算；
(3) 四种准则在各时长下粗网格局部极小个数；(4) 小规模 PSO 对速度限幅的敏感性；
(5) 两个对象/控制器变体下 Gozde 三组是否接近最优：H1 单位反馈（反馈通道无传感器），H4 带微分滤波 N=100；
(6) 重画图 1 右。"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
NAMES = ["IAE", "ISE", "ITAE", "ITSE"]
def crit(g, T, dt=1e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 400):
        y, st = P.responses(g[i:i + 400], t); e = 1 - y
        c = np.stack([np.trapezoid(np.abs(e), dx=dt, axis=1), np.trapezoid(e * e, dx=dt, axis=1),
                      np.trapezoid(t * np.abs(e), dx=dt, axis=1), np.trapezoid(t * e * e, dx=dt, axis=1)], 1)
        c[~st] = np.inf; o.append(c)
    return np.concatenate(o)
def polish(f, b, lo, hi):
    h = 0.02; fb = f(b[None])[0]
    while h > 2e-5:
        cand = np.clip(b[None] + h * np.vstack([np.eye(3), -np.eye(3), [[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1], [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1]]]), lo, hi)
        fc = f(cand); i = int(np.argmin(fc))
        if fc[i] < fb - 1e-15: b, fb = cand[i], fc[i]
        else: h /= 2
    return b, float(fb)
def search_all(T, lo, hi):
    G0 = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); C0 = crit(G0, T); res = []
    for col in range(4):
        f = lambda g, col=col: crit(g, T)[:, col]
        b = G0[np.argmin(C0[:, col])]; w = np.full(3, (hi - lo) / 10)
        for _ in range(5):
            a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
            X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3)
            b = X[np.argmin(f(X))]; w /= 3
        res.append(polish(f, b, lo, hi))
    return res, C0
# (1) Duman
PUB = {0.7: [(2.0000, 1.4668, 0.8639), (1.6889, 2.0000, 1.9785), (1.9656, 1.3511, 0.6335), (1.9398, 1.7845, 1.0851)],
       0.8: [(2.0000, 1.4206, 0.8825), (1.4473, 2.0000, 1.7424), (1.8063, 1.2567, 0.6446), (1.8031, 1.8250, 1.0181)],
       0.9: [(2.0000, 1.5909, 1.1247), (0.8296, 2.0000, 1.6192), (1.9334, 1.3627, 0.6536), (1.4250, 1.4025, 0.8732)],
       1.0: [(1.9105, 1.3435, 0.8359), (1.1383, 2.0000, 1.4091), (1.3029, 0.9045, 0.4269), (1.4379, 1.2208, 0.7363)]}
rows = []; out["duman"] = []
for Kg, pubs in PUB.items():
    P.KA = 10.0 * Kg; res, _ = search_all(10.0, 0.2, 2.0)
    for col, pg in enumerate(pubs):
        b, j = res[col]; jp = crit(np.array([pg]), 10.0)[0, col]; onb = bool((np.abs(b - 2.0) < 1e-9).any() or (np.abs(b - 0.2) < 1e-9).any())
        out["duman"].append({"Kg": Kg, "crit": NAMES[col], "pub": pg, "opt": b.tolist(), "ratio": float(jp / j), "on_bound": onb})
        rows.append(f"{Kg:.1f} & {NAMES[col]} & {pg[0]:.4f} & {pg[1]:.4f} & {pg[2]:.4f} & {b[0]:.4f} & {b[1]:.4f} & {b[2]:.4f} & {jp / j:.3f}\\\\")
        print(f"(1) Kg={Kg} {NAMES[col]:<5} 最优 {np.round(b, 4)} Kg·增益 {np.round(Kg * b, 4)} 比值 {jp / j:.4f} 贴界 {onb}", flush=True)
open(os.path.join(HERE, "data", "tab_duman.tex"), "w").write("\n".join(rows) + "\n")
r = [d["ratio"] for d in out["duman"]]; print("(1) ≤1.02 的组数", sum(x <= 1.02 for x in r), "最大", max(r), "贴界组数", sum(d["on_bound"] for d in out["duman"]))
# (2) Panda
P.KA = 10.0; pp = {"IAE": (0.9931, 0.7461, 0.4249), "ISE": (0.9544, 0.9434, 0.9909), "ITAE": (0.5857, 0.4189, 0.1772), "ITSE": (0.9877, 0.7780, 0.5014)}
rat = {k: [] for k in pp}; opt5 = {}
for T in (1.0, 1.5, 2.0, 3.0, 5.0):
    res, _ = search_all(T, 0.01, 2.0)
    for col, k in enumerate(NAMES):
        rat[k].append(float(crit(np.array([pp[k]]), T)[0, col] / res[col][1]))
        if T == 5.0: opt5[k] = res[col][0]
out["panda"] = {"ratio": rat, "opt5": {k: v.tolist() for k, v in opt5.items()}}
rows = [f"{k} & {pp[k][0]:.4f} & {pp[k][1]:.4f} & {pp[k][2]:.4f} & {opt5[k][0]:.4f} & {opt5[k][1]:.4f} & {opt5[k][2]:.4f} & {min(rat[k]):.3f}--{max(rat[k]):.3f}\\\\" for k in NAMES]
open(os.path.join(HERE, "data", "tab_panda.tex"), "w").write("\n".join(rows) + "\n"); print("(2)", {k: (round(min(v), 4), round(max(v), 4)) for k, v in rat.items()}, flush=True)
# (3) local minima counts
out["localmin"] = {}
for T in (0.5, 1.0, 2.0, 5.0, 10.0):
    G0 = np.stack(np.meshgrid(*[np.linspace(0.2, 2, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); C0 = crit(G0, T, 2e-3); cnt = []
    for col in range(4):
        Z = C0[:, col].reshape(21, 21, 21); Zp = np.pad(Z, 1, constant_values=np.inf); n = 0
        for i in range(21):
            for j in range(21):
                for k in range(21):
                    nb = Zp[i:i + 3, j:j + 3, k:k + 3].copy(); c = nb[1, 1, 1]; nb[1, 1, 1] = np.inf; n += c < nb.min()
        cnt.append(int(n))
    out["localmin"][str(T)] = cnt; print("(3) T=", T, dict(zip(NAMES, cnt)), flush=True)
# (4) PSO small budget, velocity clamp sensitivity
src = open(os.path.join(HERE, "rerun_optimisers.py"), encoding="utf-8").read().split("d = json.load")[0]
ns = {"__file__": os.path.join(HERE, "rerun_optimisers.py")}; exec(src, ns)
js = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); J2 = js["opt"][js["T"].index(2.0)][3]
f2 = ns["make_cost"](2.0); out["pso_clamp"] = {}
def pso_v(f, pop, iters, rng, vfrac):
    LO, HI, R = 0.2, 2.0, 30
    x = rng.uniform(LO, HI, (R, pop, 3)); v = rng.uniform(-1, 1, (R, pop, 3)) * 0.1 * (HI - LO); fx = f(x); pb, pf = x.copy(), fx.copy(); ar = np.arange(R)
    for k in range(iters):
        w = 0.9 - 0.5 * k / max(iters - 1, 1); gb = pb[ar, pf.argmin(1)][:, None, :]
        v = w * v + 2 * rng.random(x.shape) * (pb - x) + 2 * rng.random(x.shape) * (gb - x)
        if vfrac: v = np.clip(v, -vfrac * (HI - LO), vfrac * (HI - LO))
        x = np.clip(x + v, LO, HI); fx = f(x); m = fx < pf; pb[m], pf[m] = x[m], fx[m]
    return pf.min(1)
for vf in (0.2, 0.5, 1.0, 0):
    rr = pso_v(f2, 20, 30, np.random.default_rng(77), vf) / J2
    out["pso_clamp"][str(vf)] = {"median": float(np.median(rr)), "worst": float(rr.max()), "within1": int((rr <= 1.01).sum())}
    print("(4) PSO 20×30 速度限幅", vf, out["pso_clamp"][str(vf)], flush=True)
# (5) variants H1, H4 via generic transfer-function response
def resp_tf(num, den, t):
    n = den.shape[0]; k = den.shape[1] - 1; comp = np.zeros((n, k, k)); comp[:, 0, :] = -den[:, 1:] / den[:, :1]; comp[:, 1:, :-1] = np.eye(k - 1)
    p = np.linalg.eigvals(comp); st = p.real.max(1) < 0
    Np = sum(num[:, i, None] * p ** (num.shape[1] - 1 - i) for i in range(num.shape[1]))
    dD = sum((k - i) * den[:, i, None] * p ** (k - 1 - i) for i in range(k))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
P3 = np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1, 1]); P4 = np.polymul(P3, [0.01, 1])
def tf_H1(g):
    kp, ki, kd = g.T; n = len(g); num = 10 * np.stack([kd, kp, ki], 1); den = np.tile(np.polymul(P3, [1, 0]), (n, 1)).astype(float); den[:, 2:] += num; return num, den
def tf_H4(g, N=100.0):
    kp, ki, kd = g.T; n = len(g); cn = np.stack([kp + kd * N, kp * N + ki, ki * N], 1)
    num = 10 * np.stack([0.01 * cn[:, 0], cn[:, 0] + 0.01 * cn[:, 1], cn[:, 1] + 0.01 * cn[:, 2], cn[:, 2]], 1)
    den = np.tile(np.polymul(np.polymul([1, 0], [1, N]), P4), (n, 1)).astype(float); den[:, 4:] += 10 * cn; return num, den
TRIO = np.array([[1.6524, 0.4083, 0.3654], [1.7774, 0.3827, 0.3184], [1.9499, 0.4430, 0.3427]]); out["variants"] = {}
for name, tf in (("H1 unity feedback", tf_H1), ("H4 derivative filter N=100", tf_H4)):
    for T in (2.0, 10.0):
        t = np.arange(0, T + 1e-3, 2e-3)
        def f(g):
            o = []
            for i in range(0, len(g), 600):
                num, den = tf(g[i:i + 600]); y, st = resp_tf(num, den, t); j = np.trapezoid(t * (1 - y) ** 2, dx=2e-3, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
            return np.concatenate(o)
        X = np.stack(np.meshgrid(*[np.linspace(0.2, 2, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, 0.18)
        for _ in range(5):
            a, c = np.maximum(0.2, b - w), np.minimum(2.0, b + w)
            X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
        j = f(b[None])[0]; r = f(TRIO) / j; out["variants"][f"{name} T={T:g}"] = {"opt": b.tolist(), "ratio_trio": r.tolist()}
        print(f"(5) {name} T={T:g} 最优 {np.round(b, 4)} | ABC/PSO/DE 比值 {np.round(r, 2)}", flush=True)
json.dump(out, open(os.path.join(HERE, "data", "checks_03.json"), "w"), indent=1, ensure_ascii=False)
# (6) figure
P.KA = 10.0; i10 = js["T"].index(10.0); go, jo = js["opt"][i10][:3], js["opt"][i10][3]
kp = np.linspace(0.2, 2, 61); ki = np.linspace(0.2, 2, 61); kd = np.linspace(0.2, 2, 46)
GG = np.stack(np.meshgrid(kp, ki, kd, indexing="ij"), -1).reshape(-1, 3); Zp = crit(GG, 10.0, 2e-3)[:, 3].reshape(61, 61, 46).min(2) / jo
SETS = {"ABC": (1.6524, 0.4083), "PSO": (1.7774, 0.3827), "DE": (1.9499, 0.4430), "MOL": (0.9877, 0.7780), "LUS": (1.2012, 0.9096), "BBO": (1.2464, 0.5893), "GSA": (1.4379, 1.2208), "SFS": (1.2837, 1.3392), "TSA": (1.1281, 0.9567)}
sty = {"ABC": ("#1f77b4", "o"), "PSO": ("#1f77b4", "s"), "DE": ("#1f77b4", "^"), "MOL": ("#7f7f7f", "v"), "LUS": ("#7f7f7f", "D"), "BBO": ("#7f7f7f", "x"), "TSA": ("#7f7f7f", "+"), "GSA": ("#d62728", "o"), "SFS": ("#d62728", "s")}
off = {"ABC": (-10, -12), "PSO": (-8, 7), "DE": (-14, 7), "TSA": (-19, 3), "LUS": (6, -9), "SFS": (-18, 5), "GSA": (7, -3), "MOL": (-21, -9), "BBO": (6, -9)}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.4, 2.9))
cs = ax.contour(*np.meshgrid(kp, ki, indexing="ij"), Zp, levels=[1.02, 1.1, 1.25, 1.5, 2, 3], colors="0.45", linewidths=0.5)
ax.clabel(cs, levels=[1.1, 1.25, 1.5, 2], fmt="%g", fontsize=6, manual=[(1.33, 1.75), (1.12, 1.75), (0.93, 1.75), (0.72, 1.75)])
for k, (c, m) in sty.items():
    g = SETS[k]; ax.plot(g[0], g[1], m, color=c, ms=4.5, mfc="white" if m not in "x+" else c, zorder=3)
    ax.annotate(k, (g[0], g[1]), textcoords="offset points", xytext=off[k], fontsize=6.5, color=c, zorder=4, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
ax.plot(go[0], go[1], "*", color="k", ms=7, zorder=3)
ax.set_xlabel(r"$K_p$"); ax.set_ylabel(r"$K_i$"); ax.set_xlim(0.2, 2.06); ax.set_ylim(0.2, 2)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, "figures", "fig_landscape.pdf")); print("(6) 图已重画")
