"""正文图 1 下图：T=10 s 时 min_Kd J/J* 的等高线，十二组已发表增益，以及最优点随仿真时长、滤波系数、控制器结构的移动。
项目根目录运行。代价分批计算（每批 800 组），峰值内存几百 MB。"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
def itse(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
    return np.concatenate(o)
S = [("SFS", (1.2837, 1.3392), "#d62728", "s", (-17, 3)), ("GSA", (1.4379, 1.2208), "#d62728", "o", (6, -2)), ("SSA", (1.3381, 1.1204), "#d62728", "^", (5, -8)),
     ("KA", (1.0685, 1.0018), "#2ca02c", "o", (-15, -3)), ("GOA", (1.3825, 1.4608), "#2ca02c", "s", (5, 2)),
     ("TSA", (1.1281, 0.9567), "#7f7f7f", "+", (-1, 6)), ("MOL", (0.9877, 0.7780), "#7f7f7f", "v", (6, -4)), ("LUS", (1.2012, 0.9096), "#7f7f7f", "D", (6, -4)), ("BBO", (1.2464, 0.5893), "#7f7f7f", "x", (5, 2)),
     ("ABC", (1.6524, 0.4083), "#1f77b4", "o", (-10, 6)), ("PSO", (1.7774, 0.3827), "#1f77b4", "s", (-8, -11)), ("DE", (1.9499, 0.4430), "#1f77b4", "^", (-7, 6))]
kp = np.linspace(0.2, 2.0, 61); ki = np.linspace(0.2, 2.0, 61); kd = np.linspace(0.2, 2.0, 46)
GG = np.stack(np.meshgrid(kp, ki, kd, indexing="ij"), -1).reshape(-1, 3)
jo = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); jo = jo["opt"][jo["T"].index(10.0)][3]
Zp = itse(GG, 10.0).reshape(61, 61, 46).min(2) / jo
sc = json.load(open(os.path.join(HERE, "data", "checks_02.json")))["scan"]; hor = np.array([o[:2] for o in sc["opt"]]); Ts = sc["T"]
filt = np.array([(1.438, 1.220), (1.391, 1.177), (1.240, 1.041), (1.106, 0.923), (0.930, 0.775), (0.674, 0.571)]); Ns = ["", "1000", "200", "100", "50", "20"]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(4.3, 3.7))
cs = ax.contour(*np.meshgrid(kp, ki, indexing="ij"), Zp, levels=[1.02, 1.1, 1.25, 1.5, 2, 3], colors="0.55", linewidths=0.5)
ax.clabel(cs, levels=[1.1, 1.25, 1.5, 2], fmt="%g", fontsize=6)
ax.plot(hor[:, 0], hor[:, 1], "-", color="k", lw=1.1, zorder=3)
for T in (1.0, 2.0):
    i = Ts.index(T); ax.plot(*hor[i], "o", color="k", ms=2.6, zorder=4); ax.annotate(f"$T={T:g}$", hor[i], textcoords="offset points", xytext=(4, 3) if T > 1 else (-19, -9), fontsize=6.5)
ax.plot(filt[:, 0], filt[:, 1], "--", color="k", lw=1.1, zorder=3)
for (x, y), n in zip(filt[1:], Ns[1:]):
    ax.plot(x, y, "o", color="k", ms=2.6, zorder=4); ax.annotate(f"$N={n}$", (x, y), textcoords="offset points", xytext={"1000": (-37, 1), "200": (-22, 6), "100": (-14, -10), "50": (-33, -1), "20": (-33, -1)}[n], fontsize=6.5)
ax.plot(hor[-1, 0], hor[-1, 1], "*", color="k", ms=9, zorder=5)
ax.plot(2.0, 0.390, "P", color="k", ms=6, zorder=5, clip_on=False); ax.annotate("PI-D", (2.0, 0.390), textcoords="offset points", xytext=(-22, -10), fontsize=6.5)
for n, g, c, m, off in S:
    ax.plot(g[0], g[1], m, color=c, ms=4.5, mfc="none" if m not in "x+" else c, zorder=6)
    ax.annotate(n, g, textcoords="offset points", xytext=off, fontsize=6.5, color=c)
ax.set_xlabel(r"$K_p$"); ax.set_ylabel(r"$K_i$"); ax.set_xlim(0.2, 2.03); ax.set_ylim(0.2, 2.03)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(HERE, "figures", "fig_landscape.pdf")); print("ok", hor[0], hor[-1])
