"""重跑实验的收敛统计：到达 1.01·J* 与 1.001·J* 所需的目标函数计算次数（T=2 s，每种配置 30 次）。项目根目录运行。"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "rerun_optimisers.py"), encoding="utf-8").read().split("d = json.load")[0]; ns = {"__file__": os.path.join(HERE, "rerun_optimisers.py")}; exec(src, ns)
R = ns["R"]; J = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); JS = J["opt"][J["T"].index(2.0)][3]
base = ns["make_cost"](2.0); TH = (1.01, 1.001)
def tracked():
    st = {"ev": np.zeros(R, int), "best": np.full(R, np.inf), "hit": {th: np.full(R, -1) for th in TH}}
    def f(X):
        v = base(X)
        if X.ndim == 3 and X.shape[0] == R:
            # 逐个体累计，按列顺序近似计入评估次数
            run = np.minimum.accumulate(v, 1); cum = np.minimum(st["best"][:, None], run)
            for th in TH:
                ok = cum <= th * JS; first = np.where(ok.any(1), ok.argmax(1) + 1, 0); new = (st["hit"][th] < 0) & ok.any(1)
                st["hit"][th][new] = st["ev"][new] + first[new]
            st["best"] = cum[:, -1]; st["ev"] += X.shape[1]
        return v
    return f, st
CFG = [("PSO", "c1=c2=2", lambda f, r: ns["pso"](f, 50, 300, r)), ("DE", "F=0.5", lambda f, r: ns["de"](f, 50, 300, r)),
       ("DE", "F=0.02", lambda f, r: ns["de"](f, 50, 300, r, F=0.02)), ("ABC", "colony 50", lambda f, r: ns["abc"](f, 50, 300, r)), ("ABC", "colony 20", lambda f, r: ns["abc"](f, 20, 300, r))]
out = []; rows = []
for i, (a, p, fn) in enumerate(CFG):
    f, st = tracked(); fn(f, np.random.default_rng(4000 + i)); rec = {"alg": a, "param": p}
    cells = []
    for th in TH:
        h = st["hit"][th]; ok = h > 0; rec[str(th)] = {"success": int(ok.sum()), "median": float(np.median(h[ok])) if ok.any() else None, "max": int(h[ok].max()) if ok.any() else None}
        cells += [f"{int(ok.sum())}/{R}", f"{int(np.median(h[ok]))}" if ok.any() else "--", f"{int(h[ok].max())}" if ok.any() else "--"]
    out.append(rec); par = {"c1=c2=2": r"$c_1{=}c_2{=}2$", "F=0.5": r"$F{=}0.5$", "F=0.02": r"$F{=}0.02$", "colony 50": "colony 50", "colony 20": "colony 20"}[p]
    rows.append(f"{a} & {par} & " + " & ".join(cells) + "\\\\"); print(a, p, rec, flush=True)
json.dump(out, open(os.path.join(HERE, "data", "rerun_convergence.json"), "w"), indent=1)
open(os.path.join(HERE, "data", "tab_conv_30runs.tex"), "w").write("\n".join(rows) + "\n")
