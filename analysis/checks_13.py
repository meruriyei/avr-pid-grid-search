"""五审后的补充计算（项目根目录运行）。
A 控制器输出被积量：用非均匀细网格重算（N=1000 时初始尖峰约 1 ms，原 1 ms 网格不够）。
B PI-D：10 万组随机对照（均匀；Kp∈[1.6,2]）；各组在自身 Kp 下相对 (Ki,Kd) 最优的超出；ISE 下的比值。
C 收敛统计加 ERT。 D 参考实例的参考值与测试向量。"""
import json, os, numpy as np
np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); out = {}
exec(open(os.path.join(HERE, "checks_05.py"), encoding="utf-8").read().split("out = []")[0], n5 := {"__file__": os.path.join(HERE, "checks_05.py")})
u_resp, TRIO = n5["u_resp"], n5["TRIO"]
def grid(T): return np.unique(np.concatenate([np.linspace(0, 0.02, 4001), np.linspace(0.02, 0.2, 1801), np.arange(0.2, T + 5e-4, 1e-3)]))
def srch(f, lo=0.2, hi=2.0, m=11, reps=5):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 17)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 8)
    for _ in range(reps):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], m) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
out["A"] = []
for N in (100.0, 1000.0):
    for T in (2.0, 10.0):
        t = grid(T)
        for name, off in (("t*u^2", 0.0), ("t*(u-uss)^2", 0.1)):
            def f(g):
                o = []
                for i in range(0, len(g), 150):
                    u, st = u_resp(g[i:i + 150], N, t); j = np.trapezoid(t * (u - off) ** 2, x=t, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
                return np.concatenate(o)
            b, j = srch(f); r = f(TRIO) / j; out["A"].append({"N": N, "T": T, "obj": name, "opt": b.tolist(), "ratio": r.tolist()})
            print(f"A N={N:g} T={T:g} {name:<12} 最小点 {np.round(b, 3)} 三组 {np.round(r, 2)}", flush=True)
exec(open(os.path.join(HERE, "checks_10.py"), encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": os.path.join(HERE, "checks_10.py")})
make, search, resp, SETS = n10["make"], n10["search"], n10["resp"], n10["SETS"]; rng = np.random.default_rng(31); out["B"] = {}
f10 = make(10.0, "PI-D"); b10, j10 = search(f10); trio = np.array([SETS[k] for k in ("ABC", "PSO", "DE")]); rt = f10(trio) / j10
X = rng.uniform(0.2, 2.0, (100000, 3)); r = f10(X) / j10; r = r[np.isfinite(r)]
out["B"]["uniform"] = {"n": int(len(r)), "w25": float((r <= 1.25).mean()), "w12": float((r <= 1.12).mean()), "w5": float((r <= 1.05).mean()), "rank": {k: float((r <= x).mean()) for k, x in zip(("ABC", "PSO", "DE"), rt)}}
X[:, 0] = rng.uniform(1.6, 2.0, len(X)); r = f10(X) / j10; r = r[np.isfinite(r)]
out["B"]["Kp1.6-2"] = {"w25": float((r <= 1.25).mean()), "w12": float((r <= 1.12).mean()), "w5": float((r <= 1.05).mean()), "rank": {k: float((r <= x).mean()) for k, x in zip(("ABC", "PSO", "DE"), rt)}}
print("B 对照", json.dumps(out["B"]), flush=True)
out["B"]["cond"] = {}
ax = np.linspace(0.2, 2.0, 181)
for k, g in zip(("ABC", "PSO", "DE"), trio):
    KI, KD = np.meshgrid(ax, ax, indexing="ij"); Xc = np.stack([np.full(KI.size, g[0]), KI.ravel(), KD.ravel()], 1); jc = f10(Xc); jm = jc.min(); js = f10(g[None])[0]
    out["B"]["cond"][k] = {"excess_at_own_Kp": float(js / jm - 1), "frac_square_as_good": float((jc <= js).mean()), "argmin": Xc[int(jc.argmin())].tolist()}
    print("B 同 Kp 条件下", k, out["B"]["cond"][k], flush=True)
t = np.arange(0, 10.001, 2e-3)
def ise(g):
    y, st = resp(g, t, "PI-D"); j = np.trapezoid((1 - y) ** 2, dx=2e-3, axis=1); j[~st] = np.inf; return j
def fise(g): return np.concatenate([ise(g[i:i + 800]) for i in range(0, len(g), 800)])
bi, ji = search(fise); out["B"]["ISE"] = {"opt": bi.tolist(), "ratio": (fise(trio) / ji).tolist()}; print("B ISE", np.round(bi, 3), np.round(fise(trio) / ji, 3), flush=True)
# D reference instances
out["D"] = {}; tv = np.array([[1.0, 1.0, 0.5], [0.6570, 0.5389, 0.2458]])
for name, form, T in (("AVR-ITSE-ideal-T10", "PID", 10.0), ("AVR-ITSE-ideal-T2", "PID", 2.0), ("AVR-ITSE-PID_D-T10", "PI-D", 10.0)):
    f = make(T, form, 1e-3); b, j = search(f); out["D"][name] = {"opt": b.tolist(), "J": j, "test": f(tv).tolist()}; print("D", name, np.round(b, 4), f"{j:.6e}", [f"{x:.6e}" for x in f(tv)], flush=True)
exec(open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": os.path.join(HERE, "checks_04.py")})
f = n4["make"](100.0, 10.0, 1e-3); b, j = n4["search"](f); out["D"]["AVR-ITSE-filtN100-T10"] = {"opt": b.tolist(), "J": j, "test": f(tv).tolist()}; print("D filtN100", np.round(b, 4), f"{j:.6e}", [f"{x:.6e}" for x in f(tv)], flush=True)
# C ERT
exec(open(os.path.join(HERE, "rerun_optimisers.py"), encoding="utf-8").read().split("d = json.load")[0], nr := {"__file__": os.path.join(HERE, "rerun_optimisers.py")})
R = nr["R"]; Jd = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); JS = Jd["opt"][Jd["T"].index(2.0)][3]; base = nr["make_cost"](2.0); TH = (1.01, 1.001)
def tracked():
    st = {"ev": np.zeros(R, int), "best": np.full(R, np.inf), "hit": {th: np.full(R, -1) for th in TH}}
    def f(X):
        v = base(X)
        if X.ndim == 3 and X.shape[0] == R:
            cum = np.minimum(st["best"][:, None], np.minimum.accumulate(v, 1))
            for th in TH:
                ok = cum <= th * JS; new = (st["hit"][th] < 0) & ok.any(1); st["hit"][th][new] = st["ev"][new] + ok.argmax(1)[new] + 1
            st["best"] = cum[:, -1]; st["ev"] += X.shape[1]
        return v
    return f, st
CFG = [("PSO", r"$c_1{=}c_2{=}2$", lambda f, r: nr["pso"](f, 50, 300, r)), ("DE", r"$F{=}0.5$", lambda f, r: nr["de"](f, 50, 300, r)), ("DE", r"$F{=}0.02$", lambda f, r: nr["de"](f, 50, 300, r, F=0.02)),
       ("ABC", "colony 50", lambda f, r: nr["abc"](f, 50, 300, r)), ("ABC", "colony 20", lambda f, r: nr["abc"](f, 20, 300, r))]
rows = []; out["C"] = []
for i, (a, p, fn) in enumerate(CFG):
    hits = {th: [] for th in TH}; budget = 0
    for rep in range(2):  # 两批各 30 次，共 60 次
        f, st = tracked(); fn(f, np.random.default_rng(4000 + i + 100 * rep)); budget = int(st["ev"].max())
        for th in TH: hits[th] += st["hit"][th].tolist()
    cells = []; rec = {"alg": a, "param": p, "budget": budget}
    for th in TH:
        h = np.array(hits[th]); ok = h > 0; ert = (h[ok].sum() + budget * (~ok).sum()) / max(ok.sum(), 1)
        rec[str(th)] = {"succ": int(ok.sum()), "n": int(len(h)), "median": float(np.median(h[ok])) if ok.any() else None, "ert": float(ert)}
        cells += [f"{int(ok.sum())}/{len(h)}", f"{int(np.median(h[ok]))}" if ok.any() else "--", f"{int(round(ert))}" if ok.any() else "--"]
    out["C"].append(rec); rows.append(f"{a} & {p} & " + " & ".join(cells) + "\\\\"); print("C", a, p, cells, flush=True)
open(os.path.join(HERE, "data", "tab_conv_noscout.tex"), "w").write("\n".join(rows) + "\n")
json.dump(out, open(os.path.join(HERE, "data", "checks_13.json"), "w"), indent=1, ensure_ascii=False)
