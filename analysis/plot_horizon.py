"""论文用图与汇总数据。运行：../../挑战杯/ATO仿真/.venv/bin/python analysis/plot_horizon.py（在项目根目录）
图1：各已发表 ITSE 增益的 J/J* 随仿真时长的变化。图2：T=10 s 时 ITSE 在 Kd=Kd* 截面上的等高线与各增益位置。"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P.KA = 10.0
np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

def itse(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); out = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); e = 1 - y
        j = np.trapezoid(t * e * e, dx=dt, axis=1); j[~st] = np.inf; out.append(j)
    return np.concatenate(out)

def optimum(T, lo=0.2, hi=2.0):
    G = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing='ij'), -1).reshape(-1, 3)
    best = G[np.argmin(itse(G, T))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(6):
        a, b = np.maximum(lo, best - w), np.minimum(hi, best + w)
        G = np.stack(np.meshgrid(*[np.linspace(a[k], b[k], 13) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        best = G[np.argmin(itse(G, T))]; w /= 4
    return best, float(itse(best[None], T)[0])

PUB = [("ABC", "gozde2011", 1.6524, 0.4083, 0.3654), ("PSO", "gozde2011", 1.7774, 0.3827, 0.3184),
       ("DE", "gozde2011", 1.9499, 0.4430, 0.3427), ("MOL", "panda2012", 0.9877, 0.7780, 0.5014),
       ("LUS", "mohanty2014", 1.2012, 0.9096, 0.4593), ("BBO", "guvenc2016", 1.2464, 0.5893, 0.4596),
       ("GSA", "duman2016", 1.4379, 1.2208, 0.7363), ("SFS", "celik2018sfs", 1.2837, 1.3392, 0.7780),
       ("TSA", "kose2020", 1.1281, 0.9567, 0.5671)]
G = np.array([p[2:] for p in PUB])
Ts = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0]
data = {"T": Ts, "opt": [], "ratio": {p[0]: [] for p in PUB}, "J": {p[0]: [] for p in PUB}}
for T in Ts:
    g, j = optimum(T); data["opt"].append([*map(float, g), j])
    c = itse(G, T)
    for p, cj in zip(PUB, c):
        data["ratio"][p[0]].append(float(cj / j)); data["J"][p[0]].append(float(cj))
    print(T, np.round(g, 4), j, flush=True)
json.dump(data, open(os.path.join(HERE, "data", "itse_vs_horizon.json"), "w"), indent=1)

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.4, 2.7))
sty = {"ABC": ("#1f77b4", "o"), "PSO": ("#1f77b4", "s"), "DE": ("#1f77b4", "^"), "MOL": ("#7f7f7f", "v"), "LUS": ("#7f7f7f", "D"),
       "BBO": ("#7f7f7f", "x"), "TSA": ("#7f7f7f", "+"), "GSA": ("#d62728", "o"), "SFS": ("#d62728", "s")}
for p in PUB:
    c, m = sty[p[0]]
    ax.plot(Ts, data["ratio"][p[0]], color=c, marker=m, ms=3.5, lw=0.9, label=p[0], mfc="none" if m not in "x+" else c)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
ax.set_yticks([1, 1.5, 2, 3, 4]); ax.set_yticklabels(["1", "1.5", "2", "3", "4"]); ax.minorticks_off()
ax.set_xlabel(r"simulation horizon $T$ (s)"); ax.set_ylabel(r"$J/J^\ast$ (ITSE)")
ax.legend(ncol=3, fontsize=6.5, frameon=True, framealpha=1, edgecolor="none", loc="center", bbox_to_anchor=(0.62, 0.43), columnspacing=0.8, handlelength=1.6, borderpad=0.2)
ax.grid(True, lw=0.3, alpha=0.5); fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, "figures", "fig_ratio_vs_horizon.pdf"))

T = 10.0; gs, js = data["opt"][Ts.index(T)][:3], data["opt"][Ts.index(T)][3]
kp = np.linspace(0.2, 2.0, 91); ki = np.linspace(0.2, 2.0, 91)
KP, KI = np.meshgrid(kp, ki, indexing="ij")
Z = itse(np.stack([KP.ravel(), KI.ravel(), np.full(KP.size, gs[2])], 1), T).reshape(KP.shape) / js
fig, ax = plt.subplots(figsize=(3.4, 2.9))
cs = ax.contour(KP, KI, Z, levels=[1.02, 1.1, 1.25, 1.5, 2, 3, 4], colors="k", linewidths=0.6)
ax.clabel(cs, levels=[1.1, 1.25, 1.5, 2, 3, 4], fmt="%g", fontsize=6)
for p in PUB:
    c, m = sty[p[0]]
    ax.plot(p[2], p[3], m, color=c, ms=4.5, mfc="none" if m not in "x+" else c)
    off = {"ABC": (-6, 6), "PSO": (-27, -9), "DE": (3, 5), "TSA": (-16, 2), "LUS": (4, -8), "SFS": (-16, 3), "GSA": (5, -1)}.get(p[0], (4, 3))
    ax.annotate(p[0], (p[2], p[3]), textcoords="offset points", xytext=off, fontsize=6.5, color=c)
ax.plot(gs[0], gs[1], "*", color="k", ms=7)
ax.set_xlabel(r"$K_p$"); ax.set_ylabel(r"$K_i$"); ax.set_xlim(0.2, 2); ax.set_ylim(0.2, 2)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, "figures", "fig_landscape_slice.pdf"))  # 截面版不再入稿；入稿的剖面版由 checks_01.py 生成
for lev in (1.02, 1.10):
    m = Z <= lev
    print("slice Kd=Kd*: J/J*<=%.2f spans Kp %.2f-%.2f, Ki %.2f-%.2f" % (lev, kp[m.any(1)].min(), kp[m.any(1)].max(), ki[m.any(0)].min(), ki[m.any(0)].max()))
r = np.array([data["ratio"][k] for k in ("ABC", "PSO", "DE")]); print("Gozde trio ratio range", r.min(), r.max())
r = np.array([data["ratio"][k] for k in ("MOL", "LUS", "BBO", "TSA")]); print("others range", r.min(), r.max(), {k: [round(x, 3) for x in data["ratio"][k]] for k in ("MOL", "LUS", "BBO", "TSA", "GSA", "SFS")})
print("done")
