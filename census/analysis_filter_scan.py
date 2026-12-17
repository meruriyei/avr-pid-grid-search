"""第 9 轮内部审稿后的核实（项目根目录运行，分批）。
(a) 对普查中不在所印回路下复现的各组，扫描并联滤波系数 N，看峰值、调节时间、上升时间能否同时对上；与 PI-D 读法并列。
(b) 普查中以单一积分准则为目标、且复现的增益组，对各自盒上的网格参考最优（HHO 2021 的四个准则；盒 [0,1.5]x[0,1]^2）。
(c) 去掉三篇人工保留的文献后的复现统计；不允许 1% 带时的复现统计。"""
import json, os, sys, collections, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
exec(open("analysis/checks_04.py", encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": "analysis/checks_04.py"})
exec(open("analysis/checks_10.py", encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": "analysis/checks_10.py"})
t = np.arange(0, 30, 1e-4); out = {}
def met(y):
    pk = y.max(); tr = t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]; tp = t[y.argmax()]
    ts = [t[min(np.nonzero(np.abs(y - 1) > q)[0][-1] + 1, len(t) - 1)] if (np.abs(y - 1) > q).any() else 0.0 for q in (.01, .02, .05)]
    return float(pk), [float(x) for x in ts], float(tr), float(tp)
RV = json.load(open("census/readings_test.json")); bad = [r for r in RV if r["class"] != "ideal"]
print("(a) 滤波系数扫描（N 从 20 到 2000）；每组给出峰值与调节时间两项偏差中较大者最小的 N")
Ns = [20, 30, 50, 75, 100, 130, 150, 175, 200, 250, 300, 400, 500, 700, 1000, 2000]; out["scan"] = []   # 十六个值
for r in bad:
    G1 = np.array([r["g"]]); ppk, pts, ptr = r["printed"]; best = None
    for N in Ns:
        pk, ts, tr, tp = met(n4["resp"](G1, N, t)[0][0])
        sc = max(abs(pk - ppk), min(abs(x - pts) for x in ts))            # 峰值与调节时间两项偏差中较大的一项，取最小者
        if best is None or sc < best[5]: best = (N, pk, ts, tr, tp, sc)
    pk, ts, tr, tp = met(n10["resp"](G1, t, "PI-D")[0][0]); N, fpk, fts, ftr, ftp, _ = best
    okf = abs(fpk - ppk) <= 0.01 and min(abs(x - pts) for x in fts) <= 0.01; okp = abs(pk - ppk) <= 0.01 and min(abs(x - pts) for x in ts) <= 0.01
    rec = dict(id=r["id"], alg=r["alg"], g=r["g"], printed=r["printed"], filt=dict(N=N, peak=round(fpk, 4), ts=[round(x, 3) for x in fts], tr=round(ftr, 3), tp=round(ftp, 3), repro=okf), pid=dict(peak=round(pk, 4), ts=[round(x, 3) for x in ts], tr=round(tr, 3), tp=round(tp, 3), repro=okp)); out["scan"].append(rec)
    print(f'  {r["id"]} {r["alg"][:14]:14s} 印 {[round(x,4) if x is not None else None for x in r["printed"]]} | 滤波 N={N}: 峰值 {fpk:.4f} ts {rec["filt"]["ts"]} tr {ftr:.3f} tp {ftp:.3f} {"复现" if okf else ""} | PI-D: 峰值 {pk:.4f} ts {rec["pid"]["ts"]} tr {tr:.3f} tp {tp:.3f} {"复现" if okp else ""}')
# (b)
def crit(name, T, dt=2e-3):
    tt = np.arange(0, T + dt / 2, dt)
    def f(g):
        o = []
        for i in range(0, len(g), 400):
            y, st = P.responses(g[i:i + 400], tt); e = 1 - y
            j = {"ITSE": np.trapezoid(tt * e * e, dx=dt, axis=1), "ISE": np.trapezoid(e * e, dx=dt, axis=1), "IAE": np.trapezoid(np.abs(e), dx=dt, axis=1), "ITAE": np.trapezoid(tt * np.abs(e), dx=dt, axis=1)}[name]
            j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    X = np.stack(np.meshgrid(*[np.linspace(l, h, 21) for l, h in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3); v = f(X); best = (np.inf, None)
    for b0 in X[np.argsort(v)[:5]]:
        b = b0.copy(); w = (hi - lo) / 10
        for _ in range(6):
            a, c = np.maximum(lo, b - w), np.minimum(hi, b + w); G = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 11) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); vv = f(G); b = G[np.argmin(vv)]; w = w / 3
        if vv.min() < best[0]: best = (float(vv.min()), b)
    return best
HHO = [r for r in RV if r["id"] == "W3131569472"]; print("(b) HHO 2021（盒 [0,1.5]x[0.01,1]x[0,1]；来源未写时长，给 T=2、10 s）"); out["hho"] = []
for r in HHO:
    name = next((n for n in ("ITAE", "ITSE", "ISE", "IAE") if r["alg"].replace("HHO-PID (", "").startswith(n)), None)
    if not name: continue
    rec = dict(alg=r["alg"], g=r["g"], crit=name, repro=r["class"] == "ideal")
    for T in (2.0, 10.0):
        f = crit(name, T); J, b = search(f, [0, 0.01, 0], [1.5, 1, 1]); rec[f"T{T:g}"] = dict(opt=[round(float(x), 4) for x in b], ratio=float(f(np.array([r["g"]]))[0] / J))
    out["hho"].append(rec); print(f'  {r["alg"]:28s} {r["g"]} 复现={rec["repro"]} | T=2: 最优 {rec["T2"]["opt"]} 比值 {rec["T2"]["ratio"]:.4f} | T=10: 最优 {rec["T10"]["opt"]} 比值 {rec["T10"]["ratio"]:.4f}', flush=True)
# (c)
D = json.load(open("census/fulltext_screening.json")); hand = {k for k, d in D.items() if d.get("override") and d["decision"] == "纳入"}
def paper_stats(rows):
    by = collections.defaultdict(list)
    for r in rows: by[r["id"]].append(r["class"] == "ideal")
    return dict(collections.Counter("all" if all(v) else "some" if any(v) else "none" for v in by.values())), sum(r["class"] == "ideal" for r in rows), len(rows)
print("(c) 全部:", paper_stats(RV)); print("    去掉人工保留的", len(hand), "篇:", paper_stats([r for r in RV if r["id"] not in hand]))
strict = sum((abs(r["read"]["ideal"]["peak"] - r["printed"][0]) <= 0.01) and min(abs(x - r["printed"][1]) for x in r["read"]["ideal"]["ts"][1:]) <= 0.01 for r in RV)
print("    只允许 2%、5% 带时在所印回路下复现的组数:", strict, "/", len(RV)); out["strict_2_5"] = int(strict); out["hand"] = sorted(hand)
json.dump(out, open("census/analysis_filter_scan.json", "w"), ensure_ascii=False, indent=1)
