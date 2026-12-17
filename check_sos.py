"""SOS 原文（Çelik & Durgut 2018）：J = 0.71·ITAE + 0.2·a + 0.09/b，
a=复极点个数，b=复极点阻尼比之和；搜索界 [0.01,2]；tsim 原文未写。
无复极点时 b=0，原文未说明如何处理：这里分两种约定都算（记为 inf / 只取前两项）。"""
import numpy as np
import avr_model as P
P.KA = 10.0
LO, HI = 0.01, 2.0

def J(g, T, noc="inf", dt=2e-3):
    g = np.atleast_2d(g)
    t = np.arange(0, T + dt / 2, dt)
    out = []
    for i in range(0, len(g), 800):
        gg = g[i:i + 800]; n = len(gg)
        y, st = P.responses(gg, t)
        itae = np.trapezoid(t * np.abs(1 - y), dx=dt, axis=1)
        D = np.tile(P.OPEN_S, (n, 1)); D[:, 3] += 10 * gg[:, 2]; D[:, 4] += 10 * gg[:, 0]; D[:, 5] += 10 * gg[:, 1]
        comp = np.zeros((n, 5, 5)); comp[:, 0, :] = -D[:, 1:] / D[:, :1]; comp[:, 1:, :-1] = np.eye(4)
        p = np.linalg.eigvals(comp)
        cx = np.abs(p.imag) > 1e-7
        a = cx.sum(1)
        b = np.where(cx, -p.real / np.abs(p), 0).sum(1)
        third = np.where(a > 0, 0.09 / np.where(b > 0, b, 1), np.inf if noc == "inf" else 0.0)
        j = 0.71 * itae + 0.2 * a + third
        j[~st] = np.inf
        out.append(np.stack([j, itae, a, b], 1))
    return np.concatenate(out)

def optimum(T, noc):
    ax = [np.linspace(LO, HI, 41)] * 3
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    best = G[np.argmin(J(G, T, noc)[:, 0])]
    w = np.full(3, (HI - LO) / 20)
    for _ in range(6):
        a, b = np.maximum(LO, best - w), np.minimum(HI, best + w)
        G = np.stack(np.meshgrid(*[np.linspace(a[k], b[k], 15) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        best = G[np.argmin(J(G, T, noc)[:, 0])]
        w /= 4
    return best

def m5(g):
    t = np.arange(0, 20, 1e-4); y = P.responses(g[None], t)[0][0]
    out = np.abs(y - 1) > 0.05
    return y.max(), (t[np.nonzero(out)[0][-1] + 1] if out.any() else 0), t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]

np.seterr(all="ignore")
pub = {"SOS": (0.5693, 0.4097, 0.1750, 1.013, 0.485, 0.353), "MOL[2]": (0.5857, 0.4189, 0.1772, 1.020, 0.471, 0.343),
       "ABC[1]": (1.6524, 0.4083, 0.3654, 1.250, 0.920, 0.156), "BBO[5]": (1.2464, 0.5893, 0.4596, 1.160, 0.766, 0.149)}
print("一、表1 指标复现（最大值 Mp、5% 带 Ts、Tr）")
for k, r in pub.items():
    m = m5(np.array(r[:3]))
    print(f"  {k:<7} 重算 {m[0]:.3f} {m[1]:.3f} {m[2]:.3f} | 原文 {r[3]:.3f} {r[4]:.3f} {r[5]:.3f}")
print("\n二、J 值与穷举最优")
for T in (2.0, 5.0, 10.0):
    for noc in ("inf", "zero"):
        g = optimum(T, noc); jo = J(g, T, noc)[0]
        js = J(np.array(pub["SOS"][:3]), T, noc)[0]
        m = m5(g)
        print(f"  T={T:>4} 无复极点→{noc:<4} 穷举 Kp={g[0]:.4f} Ki={g[1]:.4f} Kd={g[2]:.4f} J={jo[0]:.4f} (ITAE={jo[1]:.4f} a={jo[2]:.0f} b={jo[3]:.3f}) Mp={m[0]:.3f} Ts={m[1]:.3f} Tr={m[2]:.3f}"
              f" | SOS原文增益 J={js[0]:.4f} (ITAE={js[1]:.4f} a={js[2]:.0f} b={js[3]:.3f}) 比值 {js[0]/jo[0]:.3f}", flush=True)
