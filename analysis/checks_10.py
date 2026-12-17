"""微分作用在测量值上的两种接法（PI-D：u=Kp e+Ki∫e−Kd·d(ys)/dt；I-PD：比例也作用在测量值上）。
闭环分母与理想 PID 相同，分子分别为 10(Kp s+Ki)(0.01s+1) 与 10 Ki (0.01s+1)。
求 ITSE 网格最优与十组增益的比值、随机增益对照、峰值。项目根目录运行。"""
import json, os, numpy as np
np.seterr(all="ignore"); HERE = os.path.dirname(os.path.abspath(__file__))
P4 = np.polymul(np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1, 1]), [0.01, 1]); SP4 = np.polymul([1, 0], P4)
SETS = {"ABC": (1.6524, 0.4083, 0.3654), "PSO": (1.7774, 0.3827, 0.3184), "DE": (1.9499, 0.4430, 0.3427), "MOL": (0.9877, 0.7780, 0.5014),
        "LUS": (1.2012, 0.9096, 0.4593), "BBO": (1.2464, 0.5893, 0.4596), "TSA": (1.1281, 0.9567, 0.5671), "IKA": (1.0426, 1.0093, 0.5999),
        "GSA": (1.4379, 1.2208, 0.7363), "SFS": (1.2837, 1.3392, 0.7780)}
G = np.array(list(SETS.values()))
def resp(g, t, form):
    kp, ki, kd = g.T; n = len(g); z = np.zeros(n)
    c = {"PID": np.stack([kd, kp, ki], 1), "PI-D": np.stack([z, kp, ki], 1), "I-PD": np.stack([z, z, ki], 1)}[form]
    num = 10 * np.stack([0.01 * c[:, 0], c[:, 0] + 0.01 * c[:, 1], c[:, 1] + 0.01 * c[:, 2], c[:, 2]], 1)
    den = np.tile(SP4, (n, 1)).astype(float); den[:, 3] += 10 * kd; den[:, 4] += 10 * kp; den[:, 5] += 10 * ki
    comp = np.zeros((n, 5, 5)); comp[:, 0, :] = -den[:, 1:] / den[:, :1]; comp[:, 1:, :-1] = np.eye(4)
    p = np.linalg.eigvals(comp); st = p.real.max(1) < 0
    Np = sum(num[:, i, None] * p ** (3 - i) for i in range(4)); dD = sum((5 - i) * den[:, i, None] * p ** (4 - i) for i in range(5))
    return 1 + np.einsum("ni,nit->nt", Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real, st
def make(T, form, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt)
    def f(g):
        o = []
        for i in range(0, len(g), 800):
            y, st = resp(g[i:i + 800], t, form); j = np.trapezoid(t * (1 - y) ** 2, dx=dt, axis=1); j[~st | ~np.isfinite(j)] = np.inf; o.append(j)
        return np.concatenate(o)
    return f
def search(f, lo=0.2, hi=2.0):
    X = np.stack(np.meshgrid(*[np.linspace(lo, hi, 21)] * 3, indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w = np.full(3, (hi - lo) / 10)
    for _ in range(6):
        a, c = np.maximum(lo, b - w), np.minimum(hi, b + w)
        X = np.stack(np.meshgrid(*[np.linspace(a[k], c[k], 13) for k in range(3)], indexing="ij"), -1).reshape(-1, 3); b = X[np.argmin(f(X))]; w /= 3
    return b, float(f(b[None])[0])
out = {"scan": []}; rng = np.random.default_rng(11); RX = rng.uniform(0.2, 2.0, (4000, 3))
# 自检：PID 形式应回到 1.4381/1.2204/0.7361
print("自检 PID T=10:", np.round(search(make(10.0, "PID"))[0], 4), flush=True)
for form in ("PI-D", "I-PD"):
    for T in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0):
        f = make(T, form); b, j = search(f); r = f(G) / j; rr = f(RX) / j; rr = rr[np.isfinite(rr)]
        out["scan"].append({"form": form, "T": T, "opt": b.tolist(), "J": j, "ratio": dict(zip(SETS, r.tolist())), "rand_within5": float((rr <= 1.05).mean()), "rand_within25": float((rr <= 1.25).mean())})
        print(f"{form} T={T:<4} 最小点 {np.round(b, 4)} | " + " ".join(f"{k} {x:.3f}" for k, x in zip(SETS, r)) + f" | 随机≤5%: {(rr <= 1.05).mean():.4f} ≤25%: {(rr <= 1.25).mean():.3f}", flush=True)
t = np.arange(0, 30, 1e-4); out["peaks"] = {}
for k in ("ABC", "PSO", "DE"):
    row = {}
    for form in ("PID", "PI-D"):
        y = resp(np.array([SETS[k]]), t, form)[0][0]; o5 = np.abs(y - 1) > 0.05
        row[form] = [float(y.max()), float(t[np.nonzero(o5)[0][-1] + 1]), float(t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)])]
    out["peaks"][k] = row; print("峰值/ts5%/tr", k, {a: [round(x, 3) for x in v] for a, v in row.items()})
json.dump(out, open(os.path.join(HERE, "data", "pid_structure.json"), "w"), indent=1)
