"""正文图 1 上图：十二组已发表 ITSE 增益的 J/J* 随仿真时长的变化（最优值取自 plot_horizon.py 生成的 itse_vs_horizon.json）。
运行（项目根目录）：../../挑战杯/ATO仿真/.venv/bin/python analysis/plot_ratio.py"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json")))
sc = json.load(open(os.path.join(HERE, "data", "checks_02.json")))["scan"]      # 0.5–10 s 的 25 个时长；20 s 取自上一个文件
TT = list(sc["T"]) + [20.0]; OPT = [o[3] for o in sc["opt"]] + [d["opt"][d["T"].index(20.0)][3]]
# (名称, 增益, 颜色, 标记)；颜色按正文四类：重合或接近 / 设置全写明 / 原因未定 / 对照三组
S = [("SFS", (1.2837, 1.3392, 0.7780), "#d62728", "s"), ("GSA", (1.4379, 1.2208, 0.7363), "#d62728", "o"), ("SSA", (1.3381, 1.1204, 0.6361), "#d62728", "^"),
     ("KA", (1.0685, 1.0018, 0.5103), "#2ca02c", "o"), ("GOA", (1.3825, 1.4608, 0.5462), "#2ca02c", "s"),
     ("TSA", (1.1281, 0.9567, 0.5671), "#7f7f7f", "+"), ("MOL", (0.9877, 0.7780, 0.5014), "#7f7f7f", "v"), ("LUS", (1.2012, 0.9096, 0.4593), "#7f7f7f", "D"), ("BBO", (1.2464, 0.5893, 0.4596), "#7f7f7f", "x"),
     ("ABC", (1.6524, 0.4083, 0.3654), "#1f77b4", "o"), ("PSO", (1.7774, 0.3827, 0.3184), "#1f77b4", "s"), ("DE", (1.9499, 0.4430, 0.3427), "#1f77b4", "^")]
G = np.array([s[1] for s in S]); dt = 2e-3; R = []
for T, jo in zip(TT, OPT):
    t = np.arange(0, T + dt / 2, dt); y, st = P.responses(G, t); e = 1 - y
    R.append(np.trapezoid(t * e * e, dx=dt, axis=1) / jo)
R = np.array(R)
for k, s in enumerate(S):      # 与旧数据核对
    if s[0] in d["ratio"]: assert np.allclose([R[TT.index(T), k] for T in d["T"]], d["ratio"][s[0]], rtol=1e-6), s[0]
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.6, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(4.3, 3.3))
for k, (n, g, c, m) in enumerate(S):
    ax.plot(TT, R[:, k], color=c, marker=m, ms=3, lw=0.9, markevery=[TT.index(x) for x in (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0)], label=n, mfc="none" if m not in "x+" else c)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
ax.set_yticks([1, 1.5, 2, 3, 4, 6]); ax.set_yticklabels(["1", "1.5", "2", "3", "4", "6"]); ax.minorticks_off()
ax.set_xlabel(r"simulation horizon $T$ (s)"); ax.set_ylabel(r"$J/J^{*}$ (ITSE)")
ax.legend(ncol=1, fontsize=6.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.8, labelspacing=0.35)
ax.grid(True, lw=0.3, alpha=0.5)
# 局部放大：下面九条线挤在 1.0–1.5 之间
ax.set_ylim(0.93, 13); ix = ax.inset_axes([0.2, 0.66, 0.77, 0.31])
for k, (n, g, c, m) in enumerate(S[:9]):
    ix.plot(TT, R[:, k], color=c, marker=m, ms=2.5, lw=0.8, mfc="none" if m not in "x+" else c, markevery=[TT.index(x) for x in (2.0, 3.0, 5.0, 10.0, 20.0)])
ix.set_xscale("log"); ix.set_xlim(1.8, 22); ix.set_ylim(0.99, 1.2); ix.set_xticks([2, 5, 10, 20]); ix.set_xticklabels(["2", "5", "10", "20"], fontsize=6); ix.minorticks_off()
ix.set_yticks([1.0, 1.05, 1.1, 1.15, 1.2]); ix.set_yticklabels(["1", "1.05", "1.1", "1.15", "1.2"], fontsize=6); ix.grid(True, lw=0.3, alpha=0.5); ix.tick_params(length=2, pad=1.5)
for sp in ix.spines.values(): sp.set_linewidth(0.5)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(HERE, "figures", "fig_ratio_vs_horizon.pdf")); print("ok", R.min(), R.max())
