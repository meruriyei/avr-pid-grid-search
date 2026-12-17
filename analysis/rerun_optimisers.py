"""重跑标准 PSO、DE、ABC：ITSE（误差取机端电压），界 [0.2,2]^3，每种配置 30 次独立运行。
目的：看在原文报告的规模下，标准实现离网格搜索最优有多远、各次运行散布多大。
这些是教科书式的标准实现，不是任何一篇原文的代码。在项目根目录运行。"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
LO, HI, R = 0.2, 2.0, 30
PEN = 1e3  # 不稳定增益的罚值

def make_cost(T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt)
    def f(X):  # X: (..., 3) -> (...)
        g = X.reshape(-1, 3); o = np.empty(len(g))
        for i in range(0, len(g), 600):
            y, st = P.responses(g[i:i + 600], t); e = 1 - y
            j = np.trapezoid(t * e * e, dx=dt, axis=1); j[~st | ~np.isfinite(j)] = PEN; o[i:i + 600] = j
        return o.reshape(X.shape[:-1])
    return f

def pso(f, pop, iters, rng, c1=2.0, c2=2.0, w0=0.9, w1=0.4):
    x = rng.uniform(LO, HI, (R, pop, 3)); v = rng.uniform(-1, 1, (R, pop, 3)) * 0.1 * (HI - LO)
    fx = f(x); pb, pf = x.copy(), fx.copy(); ar = np.arange(R)
    for k in range(iters):
        w = w0 + (w1 - w0) * k / max(iters - 1, 1); gi = pf.argmin(1); gb = pb[ar, gi][:, None, :]
        v = w * v + c1 * rng.random(x.shape) * (pb - x) + c2 * rng.random(x.shape) * (gb - x)
        v = np.clip(v, -0.5 * (HI - LO), 0.5 * (HI - LO)); x = np.clip(x + v, LO, HI); fx = f(x)
        m = fx < pf; pb[m], pf[m] = x[m], fx[m]
    gi = pf.argmin(1); return pb[ar, gi], pf[ar, gi], pop * (iters + 1)

def de(f, pop, iters, rng, F=0.5, CR=0.9):
    x = rng.uniform(LO, HI, (R, pop, 3)); fx = f(x); ar = np.arange(R)
    for k in range(iters):
        idx = np.argsort(rng.random((R, pop, pop)), 2)[:, :, :4]  # 每个个体取 3 个互异且不等于自身的下标
        own = np.arange(pop)[None, :, None]; keep = np.argsort(idx == own, 2, kind="stable")[:, :, :3]
        sel = np.take_along_axis(idx, keep, 2)
        a, b, c = (x[ar[:, None], sel[:, :, i]] for i in range(3))
        mu = np.clip(a + F * (b - c), LO, HI)
        cr = rng.random(x.shape) < CR; jr = rng.integers(0, 3, (R, pop)); cr[ar[:, None], np.arange(pop)[None, :], jr] = True
        u = np.where(cr, mu, x); fu = f(u); m = fu <= fx; x[m], fx[m] = u[m], fu[m]
    gi = fx.argmin(1); return x[ar, gi], fx[ar, gi], pop * (iters + 1)

def abc(f, colony, iters, rng, limit=100):
    sn = colony // 2; x = rng.uniform(LO, HI, (R, sn, 3)); fx = f(x); trial = np.zeros((R, sn), int)
    ar = np.arange(R); bx = x[ar, fx.argmin(1)].copy(); bf = fx.min(1).copy()
    def step(src):  # src: (R, m) 食物源下标
        nonlocal x, fx, trial
        m = src.shape[1]; xi = x[ar[:, None], src]
        k = rng.integers(0, sn - 1, (R, m)); k = k + (k >= src); xk = x[ar[:, None], k]
        d = rng.integers(0, 3, (R, m)); cand = xi.copy()
        rr, cc = np.meshgrid(ar, np.arange(m), indexing="ij")
        cand[rr, cc, d] = np.clip(xi[rr, cc, d] + rng.uniform(-1, 1, (R, m)) * (xi[rr, cc, d] - xk[rr, cc, d]), LO, HI)
        fc = f(cand)
        for j in range(m):  # 逐列贪婪更新，避免同一食物源在一拍内被并行覆盖
            s = src[:, j]; better = fc[:, j] < fx[ar, s]
            x[ar[better], s[better]] = cand[better, j]; fx[ar[better], s[better]] = fc[better, j]
            trial[ar[better], s[better]] = 0; trial[ar[~better], s[~better]] += 1
    for it in range(iters):
        step(np.tile(np.arange(sn), (R, 1)))
        fit = np.where(fx < PEN, 1 / (1 + fx), 1e-12); pr = fit / fit.sum(1, keepdims=True)
        cum = np.cumsum(pr, 1); src = (rng.random((R, sn, 1)) > cum[:, None, :]).sum(2).clip(0, sn - 1)
        step(src)
        cur = fx.min(1); ci = fx.argmin(1); m = cur < bf; bx[m], bf[m] = x[ar[m], ci[m]], cur[m]
        ex = trial > limit
        if ex.any():
            x[ex] = rng.uniform(LO, HI, (int(ex.sum()), 3)); fx[ex] = f(x[ex][None])[0]; trial[ex] = 0
            if hasattr(f, "scout"): f.scout(np.nonzero(ex)[0], fx[ex])   # 计数用：侦察蜂重置点也算一次评估
    cur = fx.min(1); ci = fx.argmin(1); m = cur < bf; bx[m], bf[m] = x[ar[m], ci[m]], cur[m]
    return bx, bf, sn + 2 * sn * iters

d = json.load(open(os.path.join(HERE, "data", "itse_vs_horizon.json")))
JS = {T: d["opt"][d["T"].index(T)][3] for T in (2.0, 10.0)}
CFG = [("PSO", "c1=c2=2, w 0.9→0.4", lambda f, p, n, r: pso(f, p, n, r), 50, 300),
       ("DE", "rand/1/bin, F=0.5, CR=0.9", lambda f, p, n, r: de(f, p, n, r), 50, 300),
       ("DE", "rand/1/bin, F=0.02, CR=0.9", lambda f, p, n, r: de(f, p, n, r, F=0.02), 50, 300),
       ("ABC", "colony 50, limit 100", lambda f, p, n, r: abc(f, p, n, r), 50, 300),
       ("ABC", "colony 20, limit 100", lambda f, p, n, r: abc(f, p, n, r), 20, 300),
       ("PSO", "c1=c2=2, w 0.9→0.4", lambda f, p, n, r: pso(f, p, n, r), 20, 30),
       ("DE", "rand/1/bin, F=0.5, CR=0.9", lambda f, p, n, r: de(f, p, n, r), 20, 30),
       ("ABC", "colony 20, limit 100", lambda f, p, n, r: abc(f, p, n, r), 20, 30)]
res = []
for T in (2.0, 10.0):
    f = make_cost(T)
    for ci, (name, par, fn, pop, iters) in enumerate(CFG):
        t0 = time.time(); rng = np.random.default_rng(1000 * int(T) + ci)
        bx, bf, nev = fn(f, pop, iters, rng); ratio = bf / JS[T]; b = int(bf.argmin())
        r = {"T": T, "alg": name, "param": par, "pop": pop, "iters": iters, "evals": int(nev), "runs": R,
             "ratio_min": float(ratio.min()), "ratio_median": float(np.median(ratio)), "ratio_max": float(ratio.max()),
             "within_1pct": int((ratio <= 1.01).sum()), "within_10pct": int((ratio <= 1.10).sum()),
             "best_gains": bx[b].tolist(), "worst_gains": bx[int(bf.argmax())].tolist(), "ratios": np.sort(ratio).tolist()}
        res.append(r)
        print(f"T={T:g} {name:<4}{par:<28} pop {pop:>2} it {iters:>3} | J/J* min {r['ratio_min']:.4f} med {r['ratio_median']:.4f} max {r['ratio_max']:.4f} | ≤1%: {r['within_1pct']}/30 ≤10%: {r['within_10pct']}/30 | 最好 {np.round(bx[b], 4)} | {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(os.path.join(HERE, "data", "rerun.json"), "w"), indent=1, ensure_ascii=False)
print("done")
