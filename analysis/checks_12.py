"""对 PI-D 推断的更严对照（项目根目录运行）。
A 条件对照：Kp 限制在 [1.6,2.0]（及 [1.9,2.0]）的随机增益，落在 PI-D 最优 5%/12%/25% 以内的比例（T=2、10 s）。
B 在 PI-D 回路上重跑 PSO、DE(F=0.5/0.02)、ABC 各 30 次（T=2 s，种群 50、迭代 300），看终值离散和终点位置。"""
import json, os, numpy as np
np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "checks_10.py"), encoding="utf-8").read().split("out = {")[0]; ns = {"__file__": os.path.join(HERE, "checks_10.py")}; exec(src, ns)
make, search = ns["make"], ns["search"]; out = {"cond": [], "rerun": []}; rng = np.random.default_rng(21)
for T in (2.0, 10.0):
    f = make(T, "PI-D"); b, j = search(f)
    for lo in (1.6, 1.9):
        X = rng.uniform(0.2, 2.0, (6000, 3)); X[:, 0] = rng.uniform(lo, 2.0, 6000); r = f(X) / j; r = r[np.isfinite(r)]
        rec = {"T": T, "Kp_lo": lo, "n": int(len(r)), "w5": float((r <= 1.05).mean()), "w12": float((r <= 1.12).mean()), "w25": float((r <= 1.25).mean()), "median": float(np.median(r))}
        out["cond"].append(rec); print("A", rec, flush=True)
    # 进一步：Kp∈[1.6,2]、Ki∈[0.2,0.6]、Kd∈[0.2,0.6]
    X = np.stack([rng.uniform(1.6, 2, 6000), rng.uniform(0.2, 0.6, 6000), rng.uniform(0.2, 0.6, 6000)], 1); r = f(X) / j; r = r[np.isfinite(r)]
    rec = {"T": T, "box": "Kp[1.6,2] Ki,Kd[0.2,0.6]", "w5": float((r <= 1.05).mean()), "w12": float((r <= 1.12).mean()), "w25": float((r <= 1.25).mean())}; out["cond"].append(rec); print("A", rec, flush=True)
src2 = open(os.path.join(HERE, "rerun_optimisers.py"), encoding="utf-8").read().split("d = json.load")[0]; ns2 = {"__file__": os.path.join(HERE, "rerun_optimisers.py")}; exec(src2, ns2)
base = make(2.0, "PI-D"); bopt, jopt = search(base)
def f2(X):
    v = base(X.reshape(-1, 3)); v[~np.isfinite(v)] = ns2["PEN"]; return v.reshape(X.shape[:-1])
for name, fn in (("PSO", lambda r: ns2["pso"](f2, 50, 300, r)), ("DE F=0.5", lambda r: ns2["de"](f2, 50, 300, r)), ("DE F=0.02", lambda r: ns2["de"](f2, 50, 300, r, F=0.02)), ("ABC 50", lambda r: ns2["abc"](f2, 50, 300, r)), ("ABC 20", lambda r: ns2["abc"](f2, 20, 300, r))):
    bx, bf, _ = fn(np.random.default_rng(hash(name) % 1000 + 7)); r = bf / jopt
    rec = {"alg": name, "median": float(np.median(r)), "worst": float(r.max()), "within1": int((r <= 1.01).sum()), "over10": int((r > 1.10).sum()), "Kp_min": float(bx[:, 0].min()), "worst_gains": bx[int(r.argmax())].tolist()}
    out["rerun"].append(rec); print("B", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != "worst_gains"}, np.round(rec["worst_gains"], 3), flush=True)
json.dump(out, open(os.path.join(HERE, "data", "pid_structure_controls.json"), "w"), indent=1)
