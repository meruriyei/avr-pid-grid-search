"""外部审稿后补齐：以单一积分准则为目标、且至少一组印刷指标复现的来源里，原先没有与网格参考比较的几组。
ALO 2025（W4406717599）里复现的一组；DPSO 2026（W7212134445）里复现的组（机端读法为 PSO 行，来源自身回路为 GOA 行）；
Comparative 2022 更正后的 TLBO 组。未写时长的给 T=2、5、10、20 s；DPSO 的盒为来源所述 [0.01,2]^3；ALO 2025 未述盒，其 GWO 组 Kd=0.046 在 [0.2,2] 之外，故也取 [0.01,2]^3；Comparative 2022 取 [0.2,2]^3。项目根目录运行。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
exec(open("census/analysis_itae.py", encoding="utf-8").read().split("SETS = [")[0], na := {}); itae, search = na["itae_f"], na["search"]
src = open("census/analysis_itae_sensor.py", encoding="utf-8").read().split("lo, hi = 0.001, 3.0")[0]; exec(src, ns := {})
rows = json.load(open("census/readings_test.json")); ok = lambda r: r["read"]["ideal"]["peak_ok"] and r["read"]["ideal"]["ts_ok"]
S = [(r["id"], r["alg"], r["g"]) for r in rows if (r["id"] == "W4406717599" and ok(r)) or r["id"] == "W7212134445" or (r["correction"] and "1.8472" in r["correction"])]; out = []
for T in (2.0, 5.0, 10.0, 20.0):
    fs = {"terminal": itae(T), "controller input": lambda g, T=T: ns["f"](g, T)}
    for sig, f in fs.items():
        for box in ((0.2, 2), (0.01, 2)):
            use = [s for s in S if (s[0] in ("W7212134445", "W4406717599")) == (box == (0.01, 2)) and (sig == "terminal" or s[0] == "W7212134445")]
            if not use: continue
            J, b = search(f, [box[0]] * 3, [box[1]] * 3); v = f(np.array([s[2] for s in use])) / J
            for s, x in zip(use, v): out.append(dict(id=s[0], alg=s[1], T=T, signal=sig, box=box, ratio=float(x), opt=b.tolist(), J=J))
            print(f"T={T:g} {sig} 盒{box} 最优 {np.round(b,4)} J*={J:.6f} |", "  ".join(f"{s[1]} {x:.4f}" for s, x in zip(use, v)), flush=True)
json.dump(out, open("census/analysis_itae_added.json", "w"), indent=1, ensure_ascii=False)
