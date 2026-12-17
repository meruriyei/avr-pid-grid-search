"""固定目标统计重做（外部审稿后）：侦察蜂的重置点计入评估次数与首次命中；并在三个验证实例 A、B、C 上以 1 ms 步长重复。
写 data/tab_conv.tex（T=2 s、2 ms，正文表）、tab_conv_inst.tex（三个实例、1 ms，补充材料）、checks_19.json。项目根目录运行。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd()); HERE = "analysis"
exec(open(f"{HERE}/rerun_optimisers.py", encoding="utf-8").read().split("d = json.load")[0], nr := {"__file__": os.path.abspath(f"{HERE}/rerun_optimisers.py")})
exec(open(f"{HERE}/checks_04.py", encoding="utf-8").read().split("# 自检")[0], n4 := {"__file__": f"{HERE}/checks_04.py"})
R = nr["R"]; TH = (1.01, 1.001); Jd = json.load(open(f"{HERE}/data/itse_vs_horizon.json")); v13 = json.load(open(f"{HERE}/data/checks_13.json"))["D"]
class Done(Exception): pass
class Track:
    def __init__(s, base, js, stop): s.b, s.js, s.stop = base, js, stop; s.ev = np.zeros(R, int); s.best = np.full(R, np.inf); s.hit = {th: np.full(R, -1) for th in TH}; s.sc = np.zeros(R, int); s.schit = 0
    def __call__(s, X):
        v = s.b(X)
        if X.ndim == 3 and X.shape[0] == R:
            cum = np.minimum(s.best[:, None], np.minimum.accumulate(v, 1))
            for th in TH:
                ok = cum <= th * s.js; new = (s.hit[th] < 0) & ok.any(1); s.hit[th][new] = s.ev[new] + ok.argmax(1)[new] + 1
            s.best = cum[:, -1]; s.ev += X.shape[1]
            if s.stop and all((s.hit[th] > 0).all() for th in TH): raise Done
        return v
    def scout(s, runs, vals):
        for r, v in zip(runs, vals):
            s.ev[r] += 1; s.sc[r] += 1
            for th in TH:
                if s.hit[th][r] < 0 and v <= th * s.js: s.hit[th][r] = s.ev[r]; s.schit += 1
            s.best[r] = min(s.best[r], v)
def cost_filter(T, dt): 
    f = n4["make"](100.0, T, dt); 
    def c(X): v = f(X.reshape(-1, 3)); v = np.where(np.isfinite(v), v, 1e3); return v.reshape(X.shape[:-1])
    return c
CFG = [("PSO", r"$c_1{=}c_2{=}2$", lambda f, r: nr["pso"](f, 50, 300, r)), ("DE", r"$F{=}0.5$", lambda f, r: nr["de"](f, 50, 300, r)), ("DE", r"$F{=}0.02$", lambda f, r: nr["de"](f, 50, 300, r, F=0.02)),
       ("ABC", "colony 50", lambda f, r: nr["abc"](f, 50, 300, r)), ("ABC", "colony 20", lambda f, r: nr["abc"](f, 20, 300, r))]
out = {"main": [], "inst": {}}
def cellset(hits, budget):      # budget: 各次运行的总评估次数
    c, rec = [], {}
    for th in TH:
        h = np.array(hits[th]); ok = h > 0; n = int(ok.sum()); ert = (h[ok].sum() + np.array(budget)[~ok].sum()) / max(n, 1); lo = hi = None
        if 0 < n:
            rng = np.random.default_rng(0); e = []
            for _ in range(10000):
                i = rng.integers(0, len(h), len(h)); o = h[i] > 0
                e.append((h[i][o].sum() + np.array(budget)[i][~o].sum()) / o.sum() if o.any() else np.inf)
            lo, hi = (float(x) for x in np.quantile(e, [.025, .975], method="nearest"))
        rec[str(th)] = dict(succ=n, n=len(h), median=float(np.median(h[ok])) if n else None, ert=float(ert), ci=[lo, hi], hits=h.tolist()); c += [f"{n}/{len(h)}", f"{np.median(h[ok]):.1f}", f"{ert:.0f}"]
    return c, rec
def run(i, fn, base, js, stop):
    hits = {th: [] for th in TH}; bud = []; fin = []; sc = []; sh = 0
    for rep in range(2):
        f = Track(base, js, stop)
        try: bx, bf, _ = fn(f, np.random.default_rng(4000 + i + 100 * rep)); fin += bx.tolist()
        except Done: pass
        bud += f.ev.tolist(); sc += f.sc.tolist(); sh += f.schit
        for th in TH: hits[th] += f.hit[th].tolist()
    return hits, bud, fin, sc, sh
base = nr["make_cost"](2.0); i2 = Jd["T"].index(2.0); js = Jd["opt"][i2][3]; opt = np.array(Jd["opt"][i2][:3]); rows = []
for i, (a, p, fn) in enumerate(CFG):
    hits, bud, fin, sc, sh = run(i, fn, base, js, False); c, rec = cellset(hits, bud); dev = np.abs(np.array(fin) - opt).max(1)
    rec.update(alg=a, param=p, budget=[int(min(bud)), int(max(bud))], scouts=[int(min(sc)), int(max(sc))], scout_first_hits=sh, coord_dev_max=float(dev.max()), runs_within_1e4=int((dev <= 1e-4).sum())); out["main"].append(rec); rows.append(f"{a} & {p} & " + " & ".join(c) + "\\\\")
    print(a, p, c, "预算", rec["budget"], "侦察蜂", rec["scouts"], "由侦察蜂首次命中", sh, "CI", rec["1.01"]["ci"], rec["1.001"]["ci"], "| 终点坐标最大偏差", f"{dev.max():.2e}", "≤1e-4 的运行", rec["runs_within_1e4"], flush=True)
open(f"{HERE}/data/tab_conv.tex", "w").write("\n".join(rows) + "\n"); json.dump(out, open(f"{HERE}/data/checks_19.json", "w"), indent=1)
rows = []
for nm, key, b in (("A", "AVR-ITSE-ideal-T10", lambda: nr["make_cost"](10.0, 1e-3)), ("B", "AVR-ITSE-ideal-T2", lambda: nr["make_cost"](2.0, 1e-3)), ("C", "AVR-ITSE-filtN100-T10", lambda: cost_filter(10.0, 1e-3))):
    base = b(); js = v13[key]["J"]; out["inst"][nm] = []
    for i, (a, p, fn) in enumerate(CFG):
        if "0.02" in p: continue
        hits, bud, fin, sc, sh = run(i, fn, base, js, True); c, rec = cellset(hits, bud); rec.update(alg=a, param=p); out["inst"][nm].append(rec); rows.append(f"{nm} & {a} & {p} & " + " & ".join(c) + "\\\\"); print(nm, a, p, c, "侦察蜂", max(sc), sh, flush=True)
    if nm != "C": rows.append(r"\addlinespace")
    open(f"{HERE}/data/tab_conv_inst.tex", "w").write("\n".join(rows) + "\n"); json.dump(out, open(f"{HERE}/data/checks_19.json", "w"), indent=1)
