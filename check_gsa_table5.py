"""GSA 原文（Duman 等 2016）表5：4 个 Kg × 4 种目标函数共 16 组"最优"增益，搜索界 [0.2,2]。
对每组用穷举（逐级加密网格）求真最优，比较增益和目标值。仿真时长原文未写，取 T=10 s（Kg=1 另算 T=5 s）。"""
import numpy as np
import avr_model as P

NAMES = ["IAE", "ISE", "ITAE", "ITSE"]

def crit(g, T, dt=2e-3):
    t = np.arange(0, T + dt / 2, dt)
    out = []
    for i in range(0, len(g), 800):
        y, st = P.responses(g[i:i + 800], t)
        e = 1 - y
        c = np.stack([np.trapezoid(np.abs(e), dx=dt, axis=1), np.trapezoid(e * e, dx=dt, axis=1),
                      np.trapezoid(t * np.abs(e), dx=dt, axis=1), np.trapezoid(t * e * e, dx=dt, axis=1)], 1)
        c[~st] = np.inf
        out.append(c)
    return np.concatenate(out)

def optimum_all(T, lo=0.2, hi=2.0):
    """四个目标共用第一轮粗网格，之后各自加密。"""
    res = []
    ax = [np.linspace(lo, hi, 21)] * 3
    G0 = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    C0 = crit(G0, T)
    for col in range(4):
        best = G0[np.argmin(C0[:, col])]
        w = np.full(3, (hi - lo) / 10)
        for _ in range(6):
            a, b = np.maximum(lo, best - w), np.minimum(hi, best + w)
            G = np.stack(np.meshgrid(*[np.linspace(a[k], b[k], 15) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
            c = crit(G, T)[:, col]
            best = G[np.argmin(c)]
            w = w / 4
        res.append((best, crit(best[None], T)[0, col]))
    return res

def m5(g):  # 超调%、5% 带调节时间、上升时间
    t = np.arange(0, 20, 1e-4)
    y = P.responses(g[None], t)[0][0]
    out = np.abs(y - 1) > 0.05
    return max(0, (y.max() - 1) * 100), (t[np.nonzero(out)[0][-1] + 1] if out.any() else 0), t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]

PUB = {  # Kg: [IAE, ISE, ITAE, ITSE] 各 (Kp,Ki,Kd, 超调%, ts5%, tr)
    0.7: [(2.0000, 1.4668, 0.8639, 20.6, 0.650, 0.1219), (1.6889, 2.0000, 1.9785, 36.4, 0.769, 0.0702), (1.9656, 1.3511, 0.6335, 19.3, 0.699, 0.1475), (1.9398, 1.7845, 1.0851, 23.1, 0.591, 0.1050)],
    0.8: [(2.0000, 1.4206, 0.8825, 24.9, 0.608, 0.1082), (1.4473, 2.0000, 1.7424, 36.6, 0.761, 0.0700), (1.8063, 1.2567, 0.6446, 20.5, 0.682, 0.1338), (1.8031, 1.8250, 1.0181, 25.4, 0.567, 0.0995)],
    0.9: [(2.0000, 1.5909, 1.1247, 32.5, 0.512, 0.0849), (0.8296, 2.0000, 1.6192, 35.8, 0.757, 0.0685), (1.9334, 1.3627, 0.6536, 25.9, 0.649, 0.1195), (1.4250, 1.4025, 0.8732, 22.9, 0.585, 0.1032)],
    1.0: [(1.9105, 1.3435, 0.8359, 30.4, 0.559, 0.0952), (1.1383, 2.0000, 1.4091, 36.8, 0.747, 0.0694), (1.3029, 0.9045, 0.4269, 17.8, 0.687, 0.1530), (1.4379, 1.2208, 0.7363, 23.5, 0.597, 0.1070)],
}
np.seterr(all="ignore")
print("Kg  目标  T  | 原文 Kp Ki Kd            | 穷举 Kp Ki Kd            | J原文/J穷举 | 重算(超调% ts5% tr) | 原文(超调% ts5% tr)")
for Kg, rows in PUB.items():
    P.KA = 10.0 * Kg
    for T in ((10.0, 5.0) if Kg == 1.0 else (10.0,)):
        opt = optimum_all(T)
        for col, r in enumerate(rows):
            g = np.array(r[:3])
            jp = crit(g[None], T)[0, col]
            m = m5(g)
            print(f"{Kg:.1f} {NAMES[col]:<5}{T:>3.0f} | {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} | {opt[col][0][0]:.4f} {opt[col][0][1]:.4f} {opt[col][0][2]:.4f} | {jp / opt[col][1]:9.4f} | {m[0]:5.1f} {m[1]:.3f} {m[2]:.4f} | {r[3]:5.1f} {r[4]:.3f} {r[5]:.4f}", flush=True)
