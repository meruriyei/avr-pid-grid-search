"""对纳入普查的全部增益组，系统地用四种回路重算峰值、调节时间（1%、2%、5% 带）、上升时间，与印刷值比较。
回路：理想 PID（所印回路）；PI-D（微分作用在测量值上）；并联滤波 N=100；以传感器输出为被控输出（传感器在前向通道）。
判据同正文：峰值与调节时间都在 0.01 以内记为"复现"。项目根目录运行。"""
import json, os, sys, glob, collections, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
exec(open("analysis/checks_04.py", encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": "analysis/checks_04.py"})
exec(open("analysis/checks_10.py", encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": "analysis/checks_10.py"})
def num(x):
    try: return float(str(x).replace("%", "").strip())
    except Exception: return None
def resp_sensor(g, t):                       # y_s：分子去掉 (0.01s+1)
    kp, ki, kd = g.T; n = len(g); D = np.tile(P.OPEN_S, (n, 1)).astype(float); D[:, 3] += 10 * kd; D[:, 4] += 10 * kp; D[:, 5] += 10 * ki
    C = np.zeros((n, 5, 5)); C[:, 0, :] = -D[:, 1:] / D[:, :1]; C[:, 1:, :-1] = np.eye(4); p = np.linalg.eigvals(C)
    N = 10 * np.stack([kd, kp, ki], 1); Np = sum(N[:, k, None] * p ** (2 - k) for k in range(3)); dD = sum((5 - k) * D[:, k, None] * p ** (4 - k) for k in range(5))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real
t = np.arange(0, 30, 1e-4)
def met(y):
    pk = y.max(); tr = t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]
    ts = [t[min(np.nonzero(np.abs(y - 1) > q)[0][-1] + 1, len(t) - 1)] if (np.abs(y - 1) > q).any() else 0.0 for q in (.01, .02, .05)]
    return float(pk), [float(x) for x in ts], float(tr)
D = json.load(open("census/fulltext_screening.json")); inc = {k for k, d in D.items() if d["decision"] == "纳入"}
R = {}
for f in sorted(glob.glob("census/extraction/batch*-result.json")):
    if "batch10" in f: continue
    for r in json.load(open(f)):
        if r["id"] not in R or r.get("fulltext_read"): R[r["id"]] = r          # 同一篇有多条时取读到全文的那条
rows = []
for k in sorted(inc, key=lambda k: (D[k]["year"], k)):
    for s in R[k].get("pid_sets") or []:
        g = [num(s.get(a)) for a in ("Kp", "Ki", "Kd")]
        if None in g: continue
        corr = None
        if k == "W3131569472" and g[0] == 15.0:       # 原文表 3 把 1.5 印成 15：搜索上界是 1.5，相邻一行（IAE，50 次迭代）指标相同、Kp=1.5
            g[0] = 1.5; corr = "Kp printed as 15; bound is 1.5; read as 1.5"
        if k == "W4213123014" and g[1] == 1.8472:     # 原文表 3 把 0.8472 印成 1.8472：改后峰值、调节时间、上升时间均与印刷值一致（1.1637、0.8533、0.1622）
            g[1] = 0.8472; corr = "Ki printed as 1.8472; read as 0.8472"
        ppk = num(s.get("peak_value")); os_ = num(s.get("overshoot_percent")); pts = num(s.get("settling_time")); ptr = num(s.get("rise_time"))
        if ppk is None and os_ is not None: ppk = 1 + os_ / 100
        if ppk is None or pts is None: continue
        G1 = np.array([g]); ys = {"ideal": P.responses(G1, t)[0][0], "PI-D": n10["resp"](G1, t, "PI-D")[0][0], "N100": n4["resp"](G1, 100, t)[0][0], "sensor": resp_sensor(G1, t)[0]}
        rec = dict(id=k, year=D[k]["year"], alg=str(s.get("algorithm"))[:26], g=g, printed=[ppk, pts, ptr], read={}, correction=corr)
        for name, y in ys.items():
            pk, ts, tr = met(y); rec["read"][name] = dict(peak=round(pk, 4), ts=[round(x, 4) for x in ts], tr=round(tr, 4), peak_ok=abs(pk - ppk) <= 0.01, peak_tight=abs(pk - ppk) <= 0.003, ts_ok=min(abs(x - pts) for x in ts) <= 0.01, tr_ok=(ptr is not None and abs(tr - ptr) <= 0.01))
        rd = rec["read"]; rec["class"] = next((n for n in ("ideal", "PI-D", "N100") if rd[n]["peak_ok"] and rd[n]["ts_ok"]), None)
        rec["peak_only"] = None if rec["class"] else next((n for n in ("PI-D", "N100") if rd[n]["peak_tight"] and not rd["ideal"]["peak_ok"]), None)
        rows.append(rec)
json.dump(rows, open("census/readings_test.json", "w"), ensure_ascii=False, indent=1)
cnt = collections.Counter(r["class"] or ("仅峰值:" + r["peak_only"] if r["peak_only"] else "均不符") for r in rows); print("各组结论:", dict(cnt), "共", len(rows))
# 对照：在理想回路下复现的组，其印刷峰值与另外三种回路的峰值"碰巧"吻合到 0.003 的有多少
ok = [r for r in rows if r["class"] == "ideal"]; print("对照（理想回路复现的 %d 组中，峰值同时与下列回路吻合到 0.003 的组数）:" % len(ok), {n: sum(r["read"][n]["peak_tight"] for r in ok) for n in ("PI-D", "N100", "sensor")})
print()
for r in rows:
    if r["class"] != "ideal":
        rd = r["read"]; print(f'{r["id"]} {r["year"]} {r["alg"]:26s} {r["g"]} 印 {r["printed"]} | 理想 {rd["ideal"]["peak"]}/{rd["ideal"]["ts"][1]}/{rd["ideal"]["tr"]} | PI-D {rd["PI-D"]["peak"]}/{rd["PI-D"]["ts"]}/{rd["PI-D"]["tr"]} | 传感器 {rd["sensor"]["peak"]}/{rd["sensor"]["ts"][1]} | → {r["class"] or ("仅峰值:" + r["peak_only"] if r["peak_only"] else "均不符")}')
by = collections.defaultdict(list)
for r in rows: by[r["id"]].append(r["class"])
pc = collections.Counter("全部在理想回路下复现" if all(c == "ideal" for c in v) else "部分在理想回路下复现" if any(c == "ideal" for c in v) else "无一在理想回路下复现" for v in by.values()); print("\n论文层面:", dict(pc), "共", len(by), "篇（纳入", len(inc), "篇）")

# 置换对照：把不复现各组的印刷峰值在组间随机置换，统计 PI-D 峰值落在 0.002 以内的组数
bad = [r for r in rows if r["class"] != "ideal"]; pp = np.array([r["printed"][0] for r in bad]); pd = np.array([r["read"]["PI-D"]["peak"] for r in bad]); rng = np.random.default_rng(0)
obs = int((np.abs(pp - pd) <= 0.002).sum()); sim = np.array([(np.abs(rng.permutation(pp) - pd) <= 0.002).sum() for _ in range(200000)])
print("置换对照：不复现 %d 组，PI-D 峰值吻合到 0.002 的实际 %d 组；置换下平均 %.2f 组，≥%d 组的比例 %.5f" % (len(bad), obs, sim.mean(), obs, (sim >= obs).mean()))
print("这些组的印刷上升时间与 PI-D 上升时间之差:", [(r["alg"][:10], None if r["printed"][2] is None else round(abs(r["printed"][2] - r["read"]["PI-D"]["tr"]), 3)) for r in bad if abs(r["printed"][0] - r["read"]["PI-D"]["peak"]) <= 0.002])
