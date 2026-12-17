"""第 8 轮内部审稿后的核实计算（项目根目录运行；全部分批，每批不超过 800 组）。
(a) T=2 s 时盒内均匀点落在最优 1% 以内的比例（核对 ERT 表中 PSO 的中位数是否合理）；
(b) 被搁置的六组增益在 PI-D 与并联滤波 N=100 两种读法下的指标；
(c) PI-D 最优点与限幅回路最优点互相代入的代价；(d) 限幅回路在放大的盒 [0.2,4]^3 上的最优点；
(e) Blondin 2018 的点对 Kd 第六位小数的敏感性。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
exec(open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": os.path.join(HERE, "checks_04.py")})
exec(open(os.path.join(HERE, "checks_10.py"), encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": os.path.join(HERE, "checks_10.py")})
exec(open(os.path.join(HERE, "checks_14.py"), encoding="utf-8").read().split("search = n10")[0].split("def sat_cost")[1].join(["def sat_cost", ""]), n14 := {"np": np})
sat_cost = n14["sat_cost"]
def itse(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
    return np.concatenate(o)
# (a)
J2 = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); J2 = J2["opt"][J2["T"].index(2.0)][3]
r = itse(np.random.default_rng(8).uniform(0.2, 2.0, (40000, 3)), 2.0) / J2
out["frac_T2"] = {str(th): float((r <= th).mean()) for th in (1.001, 1.01, 1.05)}; p = out["frac_T2"]["1.01"]
print("(a) T=2 s 盒内比例:", out["frac_T2"], "| 50 个初始点含 1% 内点的概率", round(1 - (1 - p) ** 50, 3), flush=True)
# (b)
def met(y, t):
    pk = y.max(); tr = t[np.argmax(y >= 0.9)] - t[np.argmax(y >= 0.1)]
    ts = [t[np.nonzero(np.abs(y - 1) > b)[0][-1] + 1] if (np.abs(y - 1) > b).any() else 0.0 for b in (0.02, 0.05)]
    return [round(float(v), 4) for v in (pk, tr, ts[0], ts[1])]
t = np.arange(0, 30, 1e-4); out["alt"] = {}
for name, g, pr in (("Sambariya", (1.2454, 0.7516, 0.4821), "峰值 1.116 ts 4.995"), ("Chatterjee", (0.5302, 0.4001, 0.1787), "tr 0.3537 ts 0.5603 峰值 1.00"),
                    ("Odili", (3.007, 1.0734, 0.4304), "超调 0 tr 1.77"), ("Razmjooy", (0.8887, 0.3014, 0.2124), "超调 2.1e-4"),
                    ("Pradhan", (0.81918, 0.24366, 0.96832), "超调 0 tr 0.138"), ("Zhu", (0.5613, 0.3670, 0.2326), "超调 0.47% ts 0.44")):
    G1 = np.array([g]); a = met(P.responses(G1, t)[0][0], t); b = met(n10["resp"](G1, t, "PI-D")[0][0], t); c = met(n4["resp"](G1, 100, t)[0][0], t)
    out["alt"][name] = {"ideal": a, "PI-D": b, "N100": c}; print(f"(b) {name:10s} [峰值, tr, ts2%, ts5%] 理想 {a} | PI-D {b} | 滤波N=100 {c} | 原文印 {pr}", flush=True)
# (c)
fp = n10["make"](2.0, "PI-D"); bp, jp = n10["search"](fp); fs = sat_cost(1.0, 100, 2.0); bs = np.array([2.0, 0.350, 0.377]); js = float(fs(bs[None])[0])
bs2, js2 = n10["search"](fs)
out["cross"] = {"pid_opt": bp.tolist(), "sat_opt": bs2.tolist(), "pid_opt_under_sat": float(fs(bp[None])[0] / js2), "sat_opt_under_pid": float(fp(bs2[None])[0] / jp)}
print("(c) PI-D 最优点", np.round(bp, 3), "在限幅回路下 ×%.4f；限幅最优点" % out["cross"]["pid_opt_under_sat"], np.round(bs2, 3), "在 PI-D 下 ×%.4f" % out["cross"]["sat_opt_under_pid"], flush=True)
# (d)
b4, j4 = n10["search"](fs, 0.2, 4.0); out["sat_box4"] = {"opt": b4.tolist(), "J": j4, "J_box2": js2, "trio": (fs(np.array([(1.6524, 0.4083, 0.3654), (1.7774, 0.3827, 0.3184), (1.9499, 0.4430, 0.3427)])) / j4).tolist()}
print("(d) 限幅 U=1 T=2 盒 [0.2,4]: 最优", np.round(b4, 3), "J", j4, "比盒 [0.2,2] 低 %.2f%%" % (100 * (1 - j4 / js2)), "三组比值", np.round(out["sat_box4"]["trio"], 3), flush=True)
# (e)
tf = np.arange(0, 3, 2e-5)
for kd in (0.26217, 0.262173, 0.262175, 0.26218):
    y = P.responses(np.array([(0.67387, 0.59506, kd)]), tf)[0][0]; ip = y.argmax(); print(f"(e) Kd={kd}: 峰后最低 {y[ip:].min():.7f}", flush=True)
json.dump(out, open(os.path.join(HERE, "data", "checks_15.json"), "w"), indent=1, ensure_ascii=False)
