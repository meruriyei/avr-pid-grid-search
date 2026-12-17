"""生成 data/tab_filter.tex：各增益组在理想 PID 与带微分滤波（各 N）下，对仿真时长取最小后的 J/J*。项目根目录运行。"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sc = json.load(open(os.path.join(HERE, "data", "checks_02.json")))["scan"]; fs = json.load(open(os.path.join(HERE, "data", "filter_scan.json")))
order = ["ABC", "PSO", "DE", "MOL", "LUS", "BBO", "TSA", "IKA", "GSA", "SFS", "KA"]
cite = {"ABC": "gozde2011", "PSO": "gozde2011", "DE": "gozde2011", "MOL": "panda2012", "LUS": "mohanty2014", "BBO": "guvenc2016", "TSA": "kose2020", "IKA": "ekinci2019", "GSA": "duman2016", "SFS": "celik2018sfs", "KA": "ekinci2019ka"}
T8 = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0]; i8 = [sc["T"].index(x) for x in T8]  # 理想列与滤波列用同一组时长
ideal = {k: (min(v[i] for i in i8), 0) for k, v in sc["ratio"].items()}
for k, g in (("IKA", (1.0426, 1.0093, 0.5999)), ("KA", (1.0685, 1.0018, 0.5103))):
    r = []
    for T, o in zip(sc["T"], sc["opt"]):
        t = np.arange(0, T + 1e-3, 2e-3); e = 1 - P.responses(np.array([g]), t)[0][0]; r.append(float(np.trapezoid(t * e * e, dx=2e-3) / o[3]))
    ideal[k] = (min(r[i] for i in i8), 0)
# KA 不在 filter_scan.json 的比值里，用同一函数对存档的最优值补算
exec(open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": os.path.join(HERE, "checks_04.py")})
for o in fs: o["ratio"]["KA"] = float(n4["make"](o["N"], o["T"])(np.array([[1.0685, 1.0018, 0.5103]]))[0] / o["J"])
Ns = [1000, 500, 200, 100, 50, 20, 10]; rows = []; summ = {}
for k in order:
    cells = [f"{ideal[k][0]:.3f}"]
    for N in Ns:
        sub = [o for o in fs if o["N"] == N]; v = [o["ratio"][k] for o in sub]; cells.append(f"{min(v):.3f}")
        if N == 100: summ[k] = (min(v), sub[int(np.argmin(v))]["T"])
    rows.append(f"\\cite{{{cite[k]}}} & {k} & " + " & ".join(cells) + "\\\\")
    print(k, "理想", round(ideal[k][0], 4), "@T", ideal[k][1], "| N=100", round(summ[k][0], 4), "@T", summ[k][1])
open(os.path.join(HERE, "data", "tab_filter.tex"), "w").write("\n".join(rows) + "\n")
print([(o["N"], o["T"], [round(x, 3) for x in o["opt"]]) for o in fs if o["T"] == 10.0])
