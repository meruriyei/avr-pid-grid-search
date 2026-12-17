"""正文汇总表：十二组 ITSE 增益在各口径下相对网格最优的比值。项目根目录运行。
列：来源自述时长；理想 PID 下 T=2、10、20 s 的比值；25 个时长中的最小比值；并联滤波 N=100 下 8 个时长中的最小比值；PI-D（T=10 s）。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
S = [("celik2018sfs", "SFS", (1.2837, 1.3392, 0.7780), "n/s"), ("duman2016", "GSA", (1.4379, 1.2208, 0.7363), "n/s"), ("ekinci2018ssa", "SSA", (1.3381, 1.1204, 0.6361), "20"),
     ("kose2020", "TSA", (1.1281, 0.9567, 0.5671), "n/s"), ("ekinci2019ka", "KA", (1.0685, 1.0018, 0.5103), "20"), ("hekimoglu2018goa", "GOA", (1.3825, 1.4608, 0.5462), "20"),
     ("panda2012", "MOL", (0.9877, 0.7780, 0.5014), "n/s"), ("mohanty2014", "LUS", (1.2012, 0.9096, 0.4593), "n/s"), ("guvenc2016", "BBO", (1.2464, 0.5893, 0.4596), "n/s"),
     ("gozde2011", "ABC", (1.6524, 0.4083, 0.3654), "n/s"), ("gozde2011", "PSO", (1.7774, 0.3827, 0.3184), "n/s"), ("gozde2011", "DE", (1.9499, 0.4430, 0.3427), "n/s")]
G = np.array([s[2] for s in S])
sc = json.load(open(os.path.join(HERE, "data", "checks_02.json")))["scan"]; hz = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); fs = json.load(open(os.path.join(HERE, "data", "filter_scan.json")))
def itse(T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); e = 1 - P.responses(G, t)[0]; return np.trapezoid(t * e * e, dx=dt, axis=1)
R = np.array([itse(T) / o[3] for T, o in zip(sc["T"], sc["opt"])])          # (25, 12)
r20 = itse(20.0) / hz["opt"][hz["T"].index(20.0)][3]
exec(open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": os.path.join(HERE, "checks_04.py")})
rf = np.min([n4["make"](100, o["T"])(G) / o["J"] for o in fs if o["N"] == 100], 0)
exec(open(os.path.join(HERE, "checks_10.py"), encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": os.path.join(HERE, "checks_10.py")})
f = n10["make"](10.0, "PI-D"); b, j = n10["search"](f); rp = f(G) / j
i2, i10 = sc["T"].index(2.0), sc["T"].index(10.0); rows = []; out = []
for k, (c, m, g, T) in enumerate(S):
    mn = R[:, k].min(); tm = sc["T"][int(R[:, k].argmin())]
    fmt = lambda x: f"{x:.3f}" if x < 10 else f"{x:.2f}"
    rows.append(f"\\cite{{{c}}} & {m} & {T} & {fmt(R[i2, k])} & {fmt(R[i10, k])} & {fmt(r20[k])} & {fmt(mn)} ({tm:g}) & {fmt(rf[k])} & {fmt(rp[k])}\\\\")
    out.append({"set": m, "T2": float(R[i2, k]), "T10": float(R[i10, k]), "T20": float(r20[k]), "min": float(mn), "Tmin": tm, "N100": float(rf[k]), "PID_D": float(rp[k])})
    print(m, out[-1])
# 行按正文的四类排列：重合或接近 / 设置全写明 / 原因未定 / 对照三组
byname = {o["set"]: r for o, r in zip(out, rows)}
groups = [["SFS", "GSA", "SSA"], ["KA", "GOA"], ["TSA", "MOL", "LUS", "BBO"], ["ABC", "PSO", "DE"]]
assert sorted(sum(groups, [])) == sorted(byname)
rows = "\n\\addlinespace\n".join("\n".join(byname[m] for m in g) for g in groups)
open(os.path.join(HERE, "data", "tab_main.tex"), "w").write(rows + "\n"); json.dump(out, open(os.path.join(HERE, "data", "main_table.json"), "w"), indent=1)
