"""把 Simulink 的两个默认值合在一起检验：PID 模块并联型滤波 N=100 + Step 模块阶跃时刻 1 s（时间加权从仿真起点算）。
目标 ∫(τ+1)e²dτ，τ 为阶跃后时间。项目根目录运行。"""
import json, os, numpy as np
np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "checks_04.py"), encoding="utf-8").read().split("# 自检")[0]; ns = {"__file__": os.path.join(HERE, "checks_04.py")}; exec(src, ns)
resp, SETS, search = ns["resp"], ns["SETS"], ns["search"]; G = np.array(list(SETS.values())); out = []
for N in (100.0,):
    for Tp in (1.0, 2.0, 3.0, 4.0, 9.0):
        t = np.arange(0, Tp + 1e-3, 2e-3)
        def f(g):
            o = []
            for i in range(0, len(g), 500):
                y, st = resp(g[i:i + 500], N, t); j = np.trapezoid((t + 1.0) * (1 - y) ** 2, dx=2e-3, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
            return np.concatenate(o)
        b, j = search(f); r = f(G) / j; out.append({"N": N, "t0": 1.0, "T_after": Tp, "opt": b.tolist(), "ratio": dict(zip(SETS, r.tolist()))})
        print(f"N=100 t0=1 阶跃后 {Tp:g}s 最小点 {np.round(b, 3)} | " + " ".join(f"{k} {x:.2f}" for k, x in zip(SETS, r)), flush=True)
json.dump(out, open(os.path.join(HERE, "data", "simulink_defaults.json"), "w"), indent=1)
for k in SETS: print(k, round(min(o["ratio"][k] for o in out), 3))
