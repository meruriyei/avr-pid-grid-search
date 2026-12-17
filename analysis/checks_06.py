"""三审后的补充计算（项目根目录运行）。
A 事后挑 (N,T) 的零假设检验：随机"还不错"的增益有多大比例能在 56 个组合中的某一个进入 2%。
B 另一种滤波写法（标准型，Tf=Kd/(Kp·N)）下 Gozde 三组的比值。
C 小规模 PSO 各 300 次、四种速度限幅。
D 阶跃响应图。 G 各组增益到 N=100 最优点的距离。"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P.KA = 10.0; np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
src = open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0]
ns = {"__file__": os.path.join(HERE, "checks_04.py")}; exec(src, ns); make, SETS = ns["make"], ns["SETS"]
fs = json.load(open(os.path.join(HERE, "data", "filter_scan.json")))
sc = json.load(open(os.path.join(HERE, "data", "checks_02.json")))["scan"]
# G
out["dist_N100"] = {}
for k in ("TSA", "MOL", "IKA", "LUS"):
    sub = [o for o in fs if o["N"] == 100]; o = min(sub, key=lambda o: o["ratio"][k]); d = float(np.abs(np.array(o["opt"]) - np.array(SETS[k])).max())
    out["dist_N100"][k] = {"T": o["T"], "ratio": o["ratio"][k], "maxdiff": d}; print("G", k, out["dist_N100"][k], flush=True)
# A
rng = np.random.default_rng(5); X = rng.uniform(0.2, 2.0, (40000, 3))
def itse_ideal(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
    return np.concatenate(o)
J10 = sc["opt"][sc["T"].index(10.0)][3]; r0 = itse_ideal(X, 10.0) / J10
cand = X[(r0 > 1.05) & (r0 < 1.5)][:1500]; print("A 候选数", len(cand), flush=True)
best = np.full(len(cand), np.inf); b100 = np.full(len(cand), np.inf)
for o in fs:
    r = make(o["N"], o["T"])(cand) / o["J"]; best = np.minimum(best, r)
    if o["N"] == 100: b100 = np.minimum(b100, r)
out["null"] = {"n": int(len(cand)), "frac_within2_any": float((best <= 1.02).mean()), "frac_within2_N100": float((b100 <= 1.02).mean()), "frac_within1_any": float((best <= 1.01).mean())}
print("A", out["null"], flush=True)
# B standard form
P4 = np.polymul(np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1, 1]), [0.01, 1]); TRIO = np.array([SETS[k] for k in ("ABC", "PSO", "DE")])
def resp_std(g, N, t):
    kp, ki, kd = g.T; n = len(g); tf = kd / (kp * N)
    cn = np.stack([kp * tf + kd, kp + ki * tf, ki], 1)
    num = 10 * np.stack([0.01 * cn[:, 0], cn[:, 0] + 0.01 * cn[:, 1], cn[:, 1] + 0.01 * cn[:, 2], cn[:, 2]], 1)
    base = np.polymul([1, 0], P4)  # s·P4, degree 5
    den = np.zeros((n, 7)); den[:, :6] += tf[:, None] * base[None, :]; den[:, 1:] += base[None, :]; den[:, 4:] += 10 * cn
    k = 6; comp = np.zeros((n, k, k)); comp[:, 0, :] = -den[:, 1:] / den[:, :1]; comp[:, 1:, :-1] = np.eye(k - 1)
    p = np.linalg.eigvals(comp); st = p.real.max(1) < 0
    Np = sum(num[:, i, None] * p ** (3 - i) for i in range(4)); dD = sum((k - i) * den[:, i, None] * p ** (k - 1 - i) for i in range(k))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
def search(f, lo=0.2, hi=2.0):
    Xg = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = Xg[np.argmin(f(Xg))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(5):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        Xg = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = Xg[np.argmin(f(Xg))]; w /= 3
    return b, float(f(b[None])[0])
out["stdform"] = []
for N in (5, 10, 20, 100):
    for T in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        t = np.arange(0, T + 1e-3, 2e-3)
        def f(g):
            o = []
            for i in range(0, len(g), 500):
                y, st = resp_std(g[i:i + 500], N, t); j = np.trapezoid(t * (1 - y) ** 2, dx=2e-3, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
            return np.concatenate(o)
        b, j = search(f); r = f(TRIO) / j; out["stdform"].append({"N": N, "T": T, "opt": b.tolist(), "ratio": r.tolist()})
        print(f"B 标准型 N={N} T={T} 最优 {np.round(b, 3)} 三组比值 {np.round(r, 2)}", flush=True)
# C
src2 = open(os.path.join(HERE, "rerun_optimisers.py"), encoding="utf-8").read().split("d = json.load")[0]; ns2 = {"__file__": os.path.join(HERE, "rerun_optimisers.py")}; exec(src2, ns2)
f2 = ns2["make_cost"](2.0); J2 = sc["opt"][sc["T"].index(2.0)][3]; out["pso300"] = {}
def pso_v(rng, vfrac, R=300, pop=20, iters=30):
    LO, HI = 0.2, 2.0; x = rng.uniform(LO, HI, (R, pop, 3)); v = rng.uniform(-1, 1, (R, pop, 3)) * 0.1 * (HI - LO); fx = f2(x); pb, pf = x.copy(), fx.copy(); ar = np.arange(R)
    for k in range(iters):
        w = 0.9 - 0.5 * k / (iters - 1); gb = pb[ar, pf.argmin(1)][:, None, :]
        v = w * v + 2 * rng.random(x.shape) * (pb - x) + 2 * rng.random(x.shape) * (gb - x)
        if vfrac: v = np.clip(v, -vfrac * (HI - LO), vfrac * (HI - LO))
        x = np.clip(x + v, LO, HI); fx = f2(x); m = fx < pf; pb[m], pf[m] = x[m], fx[m]
    return pf.min(1) / J2
for vf in (0.2, 0.5, 1.0, 0):
    r = pso_v(np.random.default_rng(900 + int(vf * 10)), vf)
    out["pso300"][str(vf)] = {"worst": float(r.max()), "over1pct": int((r > 1.01).sum()), "median": float(np.median(r))}; print("C 限幅", vf, out["pso300"][str(vf)], flush=True)
json.dump(out, open(os.path.join(HERE, "data", "checks_06.json"), "w"), indent=1, ensure_ascii=False)
# D
t = np.arange(0, 4.0, 1e-3); plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.6, 2.5))
for k, c, ls, lab in (("ABC", "#1f77b4", "-", "ABC"), ("TSA", "#7f7f7f", "--", "TSA"), ("SFS", "#d62728", "-", "SFS"), ("GSA", "#d62728", ":", "GSA")):
    ax.plot(t, P.responses(np.array([SETS[k]]), t)[0][0], color=c, ls=ls, lw=1.0, label=lab)
ax.axhline(1, color="k", lw=0.4); ax.set_xlim(0, 4); ax.set_ylim(0, 1.3); ax.set_xlabel("time (s)"); ax.set_ylabel("terminal voltage (p.u.)")
ax.legend(frameon=False, fontsize=7, loc="lower right"); ax.grid(True, lw=0.3, alpha=0.5); fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, "figures", "fig_step.pdf")); print("D 图已画")
