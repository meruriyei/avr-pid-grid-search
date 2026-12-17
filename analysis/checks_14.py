"""第 7 轮内部审稿后的补充计算（项目根目录运行）。
(a) 控制器输出限幅 |u|<=U（并联滤波 N=100，无抗饱和，RK4）下的 ITSE 网格最优与十二组增益的比值；
(b) 纯均匀随机搜索 2000 次评估×30 次在 [19] 的问题（理想 PID，T=20 s）上的终值；
(c) 各设置最优点互相代入的交叉代价；(d) I-PD 下三组基线的比值；(e) 并联滤波最小值随 N 的变化（T=20 s）；
(f) 三组基线在均匀随机增益中的百分位（理想 PID，T=10 s）。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": os.path.join(HERE, "checks_04.py")})
exec(open(os.path.join(HERE, "checks_10.py"), encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": os.path.join(HERE, "checks_10.py")})
S = {"SFS": (1.2837, 1.3392, 0.7780), "GSA": (1.4379, 1.2208, 0.7363), "SSA": (1.3381, 1.1204, 0.6361), "KA": (1.0685, 1.0018, 0.5103), "GOA": (1.3825, 1.4608, 0.5462),
     "TSA": (1.1281, 0.9567, 0.5671), "MOL": (0.9877, 0.7780, 0.5014), "LUS": (1.2012, 0.9096, 0.4593), "BBO": (1.2464, 0.5893, 0.4596),
     "ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427)}
G = np.array(list(S.values())); out = {}

def sat_cost(U, N, T, dt=5e-4):
    def f(g):
        kp, ki, kd = g.T; n = len(g); x = np.zeros((6, n))          # 积分器、滤波状态、放大器、励磁机、发电机、传感器
        def rhs(x):
            e = 1 - x[5]; u = kp * e + ki * x[0] + kd * N * (e - x[1])
            if U is not None: u = np.clip(u, -U, U)
            return np.stack([e, N * (e - x[1]), (10 * u - x[2]) / 0.1, (x[2] - x[3]) / 0.4, x[3] - x[4], (x[4] - x[5]) / 0.01])
        J = np.zeros(n); prev = np.zeros(n); K = int(round(T / dt))
        for k in range(K + 1):
            cur = k * dt * (1 - x[4]) ** 2
            if k: J += 0.5 * dt * (prev + cur)
            prev = cur
            if k == K: break
            k1 = rhs(x); k2 = rhs(x + dt / 2 * k1); k3 = rhs(x + dt / 2 * k2); k4 = rhs(x + dt * k3); x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        J[~np.isfinite(J) | (np.abs(x).max(0) > 50)] = np.inf; return J
    return f
search = n10["search"]
# (a)
f0 = sat_cost(None, 100, 2.0); b, j = search(f0); print("自检 无限幅 N=100 T=2:", np.round(b, 4), j, "解析:", np.round(n4["search"](n4["make"](100, 2.0))[0], 4) if "search" in n4 else "", flush=True)
out["sat"] = []; rng = np.random.default_rng(5); RX = rng.uniform(0.2, 2.0, (4000, 3))
for U, T in ((1.0, 2.0), (1.0, 10.0), (0.5, 2.0), (2.0, 2.0), (5.0, 2.0)):
    f = sat_cost(U, 100, T, 5e-4 if T <= 2 else 1e-3); b, j = search(f); r = f(G) / j; rr = f(RX) / j
    out["sat"].append({"U": U, "T": T, "opt": b.tolist(), "J": j, "ratio": dict(zip(S, r.tolist())), "rand_within5": float((rr <= 1.05).mean()), "rand_within25": float((rr <= 1.25).mean())})
    print(f"限幅 U={U} T={T}: opt {np.round(b, 3)} J {j:.5f} |", {k: round(v, 3) for k, v in zip(S, r)}, "| 随机 5%/25%:", (rr <= 1.05).mean(), (rr <= 1.25).mean(), flush=True)
# (b)
def itse(g, T, dt=2e-3):                       # 分批算：一次算 4 万组×1 万个时刻会占三十多 GB
    t = np.arange(0, T + dt / 2, dt); o = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st] = np.inf; o.append(j)
    return np.concatenate(o)
J20 = n10["search"](lambda g: itse(g, 20.0))[1]; rng = np.random.default_rng(1)
fin = np.array([itse(rng.uniform(0.2, 2.0, (2000, 3)), 20.0).min() for _ in range(30)]) / J20
big = itse(rng.uniform(0.2, 2.0, (40000, 3)), 20.0) / J20; p = float((big <= 1.110).mean())
out["random_search"] = {"J20": J20, "best": float(fin.min()), "median": float(np.median(fin)), "worst": float(fin.max()), "frac_within_1.110": p, "P_init40": 1 - (1 - p) ** 40}
print("随机搜索 2000×30 终值/J*: 最好 %.4f 中位 %.4f 最差 %.4f；盒内优于 1.110 的比例 %.4f；40 个初始点含这样的点的概率 %.3f" % (fin.min(), np.median(fin), fin.max(), p, 1 - (1 - p) ** 40), flush=True)
# (c)
fs = {"A 理想 T=10": lambda g: itse(g, 10.0), "B 理想 T=2": lambda g: itse(g, 2.0), "C 滤波 N=100 T=10": n4["make"](100, 10.0), "D PI-D T=10": n10["make"](10.0, "PI-D")}
opt = {k: search(f) for k, f in fs.items()}; out["cross"] = {}
for k, (b, j) in opt.items():
    out["cross"][k] = {"opt": b.tolist(), "J": j, "under": {m: float(fs[m](b[None])[0] / opt[m][1]) for m in fs}}
    print("交叉代价", k, np.round(b, 4), {m: round(v, 3) for m, v in out["cross"][k]["under"].items()}, flush=True)
# (d)
f = n10["make"](10.0, "I-PD"); b, j = search(f); r = f(G[-3:]) / j; out["ipd"] = {"opt": b.tolist(), "J": j, "trio": r.tolist()}; print("I-PD T=10:", np.round(b, 3), j, np.round(r, 1), flush=True)
# (e)
out["filterN"] = {}
for N in (50, 100, 200, 500, 1000):
    b, j = search(n4["make"](N, 20.0)); out["filterN"][N] = {"opt": b.tolist(), "J": j}; print(f"滤波 N={N} T=20: opt {np.round(b, 3)} J {j:.6f}", flush=True)
# (f)
big10 = itse(rng.uniform(0.2, 2.0, (40000, 3)), 10.0); tr = itse(G[-3:], 10.0); out["percentile"] = [float((big10 < x).mean()) for x in tr]; print("随机增益中优于 ABC/PSO/DE 的比例:", out["percentile"])
json.dump(out, open(os.path.join(HERE, "data", "checks_14.json"), "w"), indent=1, ensure_ascii=False)
