"""PI-D 读法的稳健性：(1) 微分取自机端电压而非传感器输出；(2) 搜索界放宽到 [0.2,4]^3 时最优点是否仍在 Kp 上界；
(3) PI-D 加并联滤波 N=100。T=2、10 s。项目根目录运行。"""
import json, os, numpy as np
np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
P3 = np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1, 1]); S = [0.01, 1]; P4 = np.polymul(P3, S)
TRIO = {"ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427)}; G = np.array(list(TRIO.values()))
def pad(c, n): return np.concatenate([np.zeros(n - len(c)), c])
def tf(g, form):
    num, den = [], []
    for kp, ki, kd in g:
        pi = np.array([kp, ki])                       # (Kp s + Ki), over s
        if form == "ys":      # derivative on sensor output
            n = 10 * np.polymul(pi, S); d = np.polymul([1, 0], P4) + pad(10 * np.array([kd, kp, ki]), 6)
        elif form == "yt":    # derivative on terminal voltage
            n = 10 * np.polymul(pi, S); d = np.polymul([1, 0], P4) + pad(10 * pi, 6) + pad(10 * kd * np.polymul([1, 0, 0], S), 6)
        else:                 # ys with parallel filter N=100 on the derivative path
            N = 100.0; n = 10 * np.polymul(np.polymul(pi, S), [1, N]); d = np.polymul(np.polymul([1, 0], P4), [1, N]) + pad(10 * np.polymul(pi, [1, N]), 7) + pad(10 * kd * N * np.array([1, 0, 0]), 7)
        num.append(n); den.append(d)
    return np.array(num), np.array(den)
def resp(g, t, form):
    num, den = tf(g, form); n, k = den.shape[0], den.shape[1] - 1
    comp = np.zeros((n, k, k)); comp[:, 0, :] = -den[:, 1:] / den[:, :1]; comp[:, 1:, :-1] = np.eye(k - 1)
    p = np.linalg.eigvals(comp); st = p.real.max(1) < 0; m = num.shape[1]
    Np = sum(num[:, i, None] * p ** (m - 1 - i) for i in range(m)); dD = sum((k - i) * den[:, i, None] * p ** (k - 1 - i) for i in range(k))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
def make(T, form, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt)
    def f(g):
        o = []
        for i in range(0, len(g), 600):
            y, st = resp(g[i:i + 600], t, form); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo, hi):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(6):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 11) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
out = []
for form in ("ys", "yt", "ysN100"):
    for T in (2.0, 10.0):
        for hi in ((2.0, 4.0) if form == "ys" else (2.0,)):
            f = make(T, form); b, j = search(f, 0.2, hi); r = f(G) / j
            out.append({"form": form, "T": T, "hi": hi, "opt": b.tolist(), "ratio": dict(zip(TRIO, r.tolist()))})
            print(f"{form:<7} T={T:<4} 上界 {hi} 最小点 {np.round(b, 3)} | " + " ".join(f"{k} {x:.3f}" for k, x in zip(TRIO, r)), flush=True)
json.dump(out, open(os.path.join(HERE, "data", "pid_structure_robust.json"), "w"), indent=1)
