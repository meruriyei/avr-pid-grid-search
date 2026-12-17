"""外部审稿（2026-12-17）后的补充计算，项目根目录运行：
(1) 十二组 ITSE 增益两两比较，改变时长、滤波、结构后次序反转的对数；
(2) 普查 93 组在不同容差、调节带、是否更正误植下的复现数，以及以传感器输出计指标的交叉统计；
(3) 把传感器写进前向通道的一篇来源（W7212134445）按其自身回路的判定与滤波扫描；(4) 更正后的 TLBO 组的 ITAE 比值。"""
import json, os, sys, collections, itertools, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); HERE = "analysis"; out = {}
exec(open(f"{HERE}/checks_04.py", encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": f"{HERE}/checks_04.py"})
exec(open(f"{HERE}/checks_10.py", encoding="utf-8").read().split("out = {")[0], n10 := {"__file__": f"{HERE}/checks_10.py"})
# (1)
S = dict(n4["SETS"]); S.pop("IKA"); S.update(KA=(1.0685, 1.0018, 0.5103), GOA=(1.3825, 1.4608, 0.5462), SSA=(1.3381, 1.1204, 0.6361)); G = np.array(list(S.values())); K = list(S)
def itse(resp, T, dt):
    t = np.arange(0, T + dt / 2, dt); return np.trapezoid(t * (1 - resp(t)) ** 2, dx=dt, axis=1)
for dt in (1e-3, 2e-4):
    J = {"A": itse(lambda t: P.responses(G, t)[0], 10.0, dt), "B": itse(lambda t: P.responses(G, t)[0], 2.0, dt), "C": itse(lambda t: n4["resp"](G, 100, t)[0], 10.0, dt), "PI-D": itse(lambda t: n10["resp"](G, t, "PI-D")[0], 10.0, dt)}
    for k in ("B", "C", "PI-D"):
        for gap in (0.0, 0.01):
            pr = [(K[i], K[j]) for i, j in itertools.combinations(range(12), 2) if np.log(J["A"][i] / J["A"][j]) * np.log(J[k][i] / J[k][j]) < 0 and min(abs(np.log(J["A"][i] / J["A"][j])), abs(np.log(J[k][i] / J[k][j]))) > np.log1p(gap)]
            out[f"rev_{k}_{gap}_{dt}"] = {"n": len(pr), "pairs": pr}; print(f"反转 A→{k} 差距>{gap:.0%} dt={dt}: {len(pr)}/66", pr if k != "PI-D" else "", flush=True)
    print({k: K[int(v.argmin())] for k, v in J.items()}, "KA/GSA", {k: round(float(v[K.index('KA')] / v[K.index('GSA')]), 4) for k, v in J.items()})
# (2)
rows = json.load(open("census/readings_test.json")); t = np.arange(0, 30, 1e-4)
def met(y):
    d = np.abs(y - 1); return y.max(), [t[min(np.nonzero(d > q)[0][-1] + 1, len(t) - 1)] if (d > q).any() else 0.0 for q in (.01, .02, .05)]
M = []
for r in rows:
    g = list(r["g"]); m1 = met(P.responses(np.array([g]), t)[0][0]); m0 = m1
    if r["correction"]:
        if "15" in r["correction"][:20]: g[0] = 15.0
        else: g[1] = 1.8472
        m0 = met(P.responses(np.array([g]), t)[0][0])
    M.append((r["id"], r["printed"], m0, m1))
def count(corr, bands, tol):
    by = collections.defaultdict(list)
    for i, p, m0, m1 in M:
        m = m1 if corr else m0; by[i].append(abs(m[0] - p[0]) <= tol and min(abs(m[1][b] - p[1]) for b in bands) <= tol)
    return sum(map(sum, by.values())), sum(all(v) for v in by.values()), sum(any(v) and not all(v) for v in by.values()), sum(not any(v) for v in by.values())
for tol in (0.01, 0.005, 0.003, 0.001):
    for corr in (False, True):
        for bands in ((1, 2), (0, 1, 2)):
            c = count(corr, bands, tol); out[f"repr_tol{tol}_corr{corr}_bands{len(bands)}"] = c; print(f"容差 {tol} 更正={corr} 调节带={'1/2/5%' if len(bands) == 3 else '2/5%'}: {c[0]}/93，来源 全/部分/无 {c[1:]}", flush=True)
ok = lambda r, n: r["read"][n]["peak_ok"] and r["read"][n]["ts_ok"]
out["cross"] = {f"{a}/{b}": sum(ok(r, "ideal") == a and ok(r, "sensor") == b for r in rows) for a in (True, False) for b in (True, False)}; print("机端/传感器 交叉", out["cross"])
w = [len(v) for v in [[1 for r in rows if r["id"] == "W4393064789"]]][0]; print("最大一篇", w, "组；去掉后", sum(ok(r, "ideal") for r in rows if r["id"] != "W4393064789"), "/", 93 - w)
# (3)
def sens(g, t, N=None):      # 输出取传感器：y_s = L/(1+L)
    kp, ki, kd = g
    if N is None: nc, dc = np.array([kd, kp, ki]), np.array([1.0, 0.0])
    else: nc, dc = np.array([kp + kd * N, kp * N + ki, ki * N]), np.array([1.0, N, 0.0])
    num = 10 * nc; den = np.polyadd(np.polymul(dc, n4["P4"]), num); p = np.roots(den); r = np.polyval(num, p) / (p * np.polyval(np.polyder(den), p)); return 1 + (r[:, None] * np.exp(np.outer(p, t))).sum(0).real
Ns = (20, 30, 40, 50, 70, 100, 130, 160, 200, 250, 300, 400, 500, 700, 1000, 2000); out["dpso"] = {}
tt = np.arange(0, 10.0005, 1e-3)
for r in [r for r in rows if r["id"] == "W7212134445"]:
    a, b = met(P.responses(np.array([r["g"]]), t)[0][0]), met(sens(r["g"], t)); p = r["printed"]
    good = lambda m: bool(abs(m[0] - p[0]) <= .01 and min(abs(x - p[1]) for x in m[1]) <= .01)
    f = [N for N in Ns if good(met(sens(r["g"], t, N)))]; ja = {T: float(np.trapezoid(tt[:int(T * 1000) + 1] * np.abs(1 - sens(r["g"], tt[:int(T * 1000) + 1])), dx=1e-3)) for T in (2, 5, 10)}
    out["dpso"][r["alg"]] = dict(terminal=good(a), own=good(b), own_filter=f, own_metrics=[b[0], b[1]], itae=ja); print(r["alg"], "印", [round(x, 4) for x in p[:2]], "| 机端", round(a[0], 4), np.round(a[1], 4), good(a), "| 自身回路", round(b[0], 4), np.round(b[1], 4), good(b), "| 自身回路+滤波通过的 N", f, "| ITAE", ja, flush=True)
# (4)
exec(open("census/analysis_itae.py", encoding="utf-8").read().split("SETS = [")[0], na := {}); ref = json.load(open("census/analysis_itae.json"))["ref"]
g = np.array([[r["g"] for r in rows if r["correction"] and "1.8472" in r["correction"]][0]]); out["tlbo_itae"] = {}
for T in (2.0, 5.0, 10.0, 20.0): out["tlbo_itae"][T] = float(na["itae_f"](T)(g)[0] / ref[f"{T}|(0.2, 2)"]["J"])
print("TLBO 更正后 ITAE 比值", g, out["tlbo_itae"])
L = []
for tol, c, b in ((0.01, False, 2), (0.01, False, 3), (0.01, True, 2), (0.01, True, 3), (0.005, True, 3), (0.003, True, 3), (0.001, True, 3)):
    x = out[f"repr_tol{tol}_corr{c}_bands{b}"]; L.append(f"{tol} & " + (r"1\%, 2\%, 5\%" if b == 3 else r"2\%, 5\%") + f" & {'yes' if c else 'no'} & {x[0]} & {x[1]} / {x[2]} / {x[3]}\\\\")
open(f"{HERE}/data/tab_census_sens.tex", "w").write("\n".join(L) + "\n")
json.dump(out, open(f"{HERE}/data/checks_18.json", "w"), indent=1, ensure_ascii=False, default=lambda o: o.item())
