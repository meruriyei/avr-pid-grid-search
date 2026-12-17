"""生成论文表格片段（analysis/data/*.tex）。在项目根目录运行，需先跑 plot_horizon.py（用其 JSON）。"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
t = np.arange(0, 30, 1e-4)
def met(g):
    y = P.responses(np.array([g]), t)[0][0]
    def ts(b):
        o = np.abs(y - 1) > b
        return t[np.nonzero(o)[0][-1] + 1] if o.any() else 0.0
    return y.max(), ts(0.02), ts(0.05), t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]
# 来源, 方法, 增益, 原文报的 峰值/调节时间/带宽/上升时间
R = [("gaing2004", "PSO", (0.6570, 0.5389, 0.2458), 1.0116, 0.4025, "n/s", 0.2767),
     ("gozde2011", "ABC", (1.6524, 0.4083, 0.3654), 1.250, 0.920, "5", 0.156),
     ("gozde2011", "PSO", (1.7774, 0.3827, 0.3184), 1.300, 1.000, "5", 0.161),
     ("gozde2011", "DE", (1.9499, 0.4430, 0.3427), 1.330, 0.952, "5", 0.152),
     ("panda2012", "MOL", (0.9877, 0.7780, 0.5014), 1.1143, 0.8769, "2", 0.1468),
     ("mohanty2014", "LUS", (1.2012, 0.9096, 0.4593), 1.1556, 0.7998, "2", 0.1492),
     ("guvenc2016", "BBO", (1.2464, 0.5893, 0.4596), 1.160, 0.766, "5", 0.149),
     ("duman2016", "GSA", (1.4379, 1.2208, 0.7363), 1.240, 0.597, "5", 0.107),
     ("celik2018sfs", "SFS", (1.2837, 1.3392, 0.7780), 1.228, 0.584, "5", 0.103),
     ("celik2018sos", "SOS", (0.5693, 0.4097, 0.1750), 1.013, 0.485, "5", 0.353),
     ("ekinci2019", "IKA", (1.0426, 1.0093, 0.5999), 1.1500, 0.753, "n/s", 0.128),
     ("kose2020", "TSA", (1.1281, 0.9567, 0.5671), 1.155, 0.758, "n/s", 0.131),
     ("ekinci2019ka", "KA", (1.0685, 1.0018, 0.5103), 1.136, 0.771, "2", 0.143),
     ("hekimoglu2018goa", "GOA", (1.3825, 1.4608, 0.5462), 1.205, 0.971, "2", 0.130),
     ("ekinci2018ssa", "SSA", (1.3381, 1.1204, 0.6361), 1.203, 0.690, "2", 0.119),
     ("kim2011", "GA--BF", (0.68002, 0.52212, 0.24401), 1.0197, 0.4010, "n/s", 0.2684),
     ("mosaad2019", "WOA", (0.7847, 0.9961, 0.3061), 1.07, 0.555, "n/s", 0.26)]
rows = []
for src, m, g, pk, ts, band, tr in R:
    a = met(g)
    rows.append(f"\\cite{{{src}}} & {m} & {pk:.3f} & {ts:.3f} & {band} & {tr:.3f} & {a[0]:.3f} & {a[1]:.3f} & {a[2]:.3f} & {a[3]:.3f}\\\\")
    print(m, [round(float(x), 4) for x in a], "| 原文", pk, ts, band, tr)
open(os.path.join(HERE, "data", "tab_repro.tex"), "w").write("\n".join(rows) + "\n")
d = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json")))
Ts = d["T"]; sel = [Ts.index(x) for x in (2.0, 5.0, 10.0)]
names = {"ABC": "gozde2011", "PSO": "gozde2011", "DE": "gozde2011", "MOL": "panda2012", "LUS": "mohanty2014", "BBO": "guvenc2016", "GSA": "duman2016", "SFS": "celik2018sfs", "TSA": "kose2020"}
rows = [f"\\cite{{{names[k]}}} & {k} & " + " & ".join(f"{d['J'][k][i]*1e3:.3f} & {d['ratio'][k][i]:.2f}" for i in sel) + "\\\\" for k in names]
rows.append("\\midrule\n\\multicolumn{2}{@{}l}{Grid-search minimum $J^\\ast$} & " + " & ".join(f"{d['opt'][i][3]*1e3:.3f} & 1.00" for i in sel) + "\\\\")
open(os.path.join(HERE, "data", "tab_itse.tex"), "w").write("\n".join(rows) + "\n")
rows = [f"{Ts[i]:g} & {d['opt'][i][0]:.4f} & {d['opt'][i][1]:.4f} & {d['opt'][i][2]:.4f} & {d['opt'][i][3]*1e3:.3f}\\\\" for i in range(len(Ts))]
open(os.path.join(HERE, "data", "tab_opt.tex"), "w").write("\n".join(rows) + "\n")
print("tables written")
