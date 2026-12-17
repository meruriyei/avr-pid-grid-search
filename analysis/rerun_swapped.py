"""Gozde 2011 写"迭代次数与种群规模……取 50 和 300"，未用 respectively。rerun_optimisers.py 用的是种群 50、迭代 300；
这里补按行文顺序的读法：种群 300、迭代 50（ABC 另按其写明的蜂群 20、迭代 50）。30 次独立运行，[0.2,2]^3，T=2、10 s。项目根目录运行。"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "rerun_optimisers.py"), encoding="utf-8").read().split("d = json.load")[0]; ns = {"__file__": os.path.join(HERE, "rerun_optimisers.py")}; exec(src, ns)
R = ns["R"]; J = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json"))); res = []; rows = []
CFG = [("PSO", r"$c_1{=}c_2{=}2$, $w$ 0.9$\to$0.4", 300, lambda f, r: ns["pso"](f, 300, 50, r)),
       ("DE", r"$F{=}0.5$, $C_R{=}0.9$", 300, lambda f, r: ns["de"](f, 300, 50, r)),
       ("DE", r"$F{=}0.02$, $C_R{=}0.9$", 300, lambda f, r: ns["de"](f, 300, 50, r, F=0.02)),
       ("ABC", "colony 300", 150, lambda f, r: ns["abc"](f, 300, 50, r)),
       ("ABC", "colony 20", 10, lambda f, r: ns["abc"](f, 20, 50, r))]
for T in (2.0, 10.0):
    f = ns["make_cost"](T); js = J["opt"][J["T"].index(T)][3]
    if rows: rows.append(r"\midrule")
    for i, (a, par, size, fn) in enumerate(CFG):
        bx, bf, nev = fn(f, np.random.default_rng(7000 + 100 * int(T) + i)); q = bf / js
        r = dict(T=T, alg=a, param=par, size=size, iters=50, evals=int(nev), median=float(np.median(q)), max=float(q.max()), within_1pct=int((q <= 1.01).sum()), ratios=np.sort(q).tolist())
        res.append(r); rows.append(f"{T:g} & {a} & {par} & {size} & 50 & {nev} & {r['median']:.4f} & {r['max']:.4f} & {r['within_1pct']}/{R}\\\\"); print(rows[-1], flush=True)
json.dump(res, open(os.path.join(HERE, "data", "rerun_swapped.json"), "w"), indent=1)
open(os.path.join(HERE, "data", "tab_rerun_swapped.tex"), "w").write("\n".join(rows) + "\n")
