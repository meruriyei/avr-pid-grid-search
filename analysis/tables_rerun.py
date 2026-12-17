"""由 data/rerun.json 生成 data/tab_rerun.tex，并打印正文要引用的汇总数。"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "data", "rerun.json")))
par = {"c1=c2=2, w 0.9→0.4": r"$c_1{=}c_2{=}2$, $w$ 0.9$\to$0.4", "rand/1/bin, F=0.5, CR=0.9": r"$F{=}0.5$, $C_R{=}0.9$",
       "rand/1/bin, F=0.02, CR=0.9": r"$F{=}0.02$, $C_R{=}0.9$", "colony 50, limit 100": "colony 50", "colony 20, limit 100": "colony 20"}
rows = []; last = None
for r in res:
    if last is not None and r["T"] != last: rows.append(r"\midrule")
    last = r["T"]
    rows.append(f"{r['T']:g} & {r['alg']} & {par[r['param']]} & {r['pop'] if r['alg'] != 'ABC' else r['pop'] // 2} & {r['iters']} & {r['evals']} & "
                f"{r['ratio_median']:.4f} & {r['ratio_max']:.4f} & {r['within_1pct']}/{r['runs']}\\\\")
open(os.path.join(HERE, "data", "tab_rerun.tex"), "w").write("\n".join(rows) + "\n")
std = [r for r in res if "0.02" not in r["param"]]; f02 = [r for r in res if "0.02" in r["param"]]
print("配置数", len(res), "| 标准配置 最差比值", max(r["ratio_max"] for r in std), "全部≤1%:", all(r["within_1pct"] == r["runs"] for r in std))
print("F=0.02:", [(r["T"], round(r["ratio_median"], 4), round(r["ratio_max"], 4), r["within_1pct"]) for r in f02])
print("小规模(20,30) 最差:", max(r["ratio_max"] for r in std if r["iters"] == 30), "评估次数", sorted({r["evals"] for r in std if r["iters"] == 30}))
