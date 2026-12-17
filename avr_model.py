"""AVR-PID 文献复核的avr_model。
对象：标准 AVR（KA=10,TA=0.1; KE=1,TE=0.4; KG=1,TG=1; KS=1,TS=0.01），理想 PID，单位阶跃。
做两件事：(1) 把综述 arXiv:2409.00538 表4 里已发表的增益重算一遍；
          (2) 在 [0.2,2]^3 上用网格+逐级加密求 ITSE、ITAE 的全局最优，看已发表的“最优”离它多远。
增益数值是从综述转录的二手数据，正式做时要逐篇回原文核对。
"""
import numpy as np

TA, TE, TG, TS, KA = 0.1, 0.4, 1.0, 0.01, 10.0
OPEN = np.polymul(np.polymul(np.polymul([TA, 1], [TE, 1]), [TG, 1]), [TS, 1])  # 4 阶
OPEN_S = np.polymul(OPEN, [1, 0])  # 乘 s，5 阶


def responses(g, t):
    """g: (n,3) 的 Kp,Ki,Kd；返回 y(t) (n,len(t)) 和是否稳定。留数法，极点需互异。"""
    g = np.atleast_2d(g)
    n = len(g)
    kp, ki, kd = g[:, 0], g[:, 1], g[:, 2]
    D = np.tile(OPEN_S, (n, 1))
    D[:, 3] += KA * kd
    D[:, 4] += KA * kp
    D[:, 5] += KA * ki
    comp = np.zeros((n, 5, 5))
    comp[:, 0, :] = -D[:, 1:] / D[:, :1]
    comp[:, 1:, :-1] = np.eye(4)
    p = np.linalg.eigvals(comp)  # (n,5)
    stable = p.real.max(axis=1) < 0
    pid = np.stack([kd, kp, ki], 1)
    N = KA * np.stack([TS * pid[:, 0], TS * pid[:, 1] + pid[:, 0], TS * pid[:, 2] + pid[:, 1], pid[:, 2]], 1)
    Np = sum(N[:, k, None] * p ** (3 - k) for k in range(4))
    dD = sum((5 - k) * D[:, k, None] * p ** (4 - k) for k in range(5))
    r = Np / (p * dD)
    y = 1 + np.einsum('ni,nit->nt', r, np.exp(p[:, :, None] * t[None, None, :])).real
    return y, stable


def costs(g, T, dt=1e-3):
    t = np.arange(0, T + dt / 2, dt)
    out = []
    for i in range(0, len(g), 2000):
        y, st = responses(g[i:i + 2000], t)
        e = 1 - y
        itse = np.trapezoid(t * e * e, dx=dt, axis=1)
        itae = np.trapezoid(t * np.abs(e), dx=dt, axis=1)
        itse[~st] = itae[~st] = np.inf
        out.append(np.stack([itse, itae], 1))
    return np.concatenate(out)


def metrics(g, T=20.0, dt=1e-4):
    t = np.arange(0, T, dt)
    y = responses(g, t)[0][0]
    os_ = max(0.0, (y.max() - 1) * 100)
    tr = t[np.argmax(y >= 0.9)] - t[np.argmax(y >= 0.1)]
    out2 = np.abs(y - 1) > 0.02
    ts = t[np.nonzero(out2)[0][-1] + 1] if out2.any() else 0.0
    return os_, tr, ts


def optimum(col, T, lo=0.2, hi=2.0):
    a, b = np.full(3, lo), np.full(3, hi)
    best = None
    for _ in range(7):  # 每轮 21^3 网格，围绕最优点把范围缩到 1/5
        ax = [np.linspace(a[k], b[k], 21) for k in range(3)]
        G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
        c = costs(G, T)[:, col]
        best = G[np.argmin(c)]
        w = (b - a) / 10
        a, b = np.maximum(lo, best - w), np.minimum(hi, best + w)
    return best, costs(best[None], T)[0, col]


PUB = [  # 算法, 综述标注的目标, Kp, Ki, Kd, 原文报的超调%, 上升时间, 调节时间（None=综述未列）
    ("PSO", "ITSE", 1.7774, 0.3827, 0.3184, 29.92, 0.163, 3.399),
    ("ABC", "ITSE", 1.6524, 0.4083, 0.3654, 24.85, 0.157, 3.093),
    ("DE", "ITSE", 1.9499, 0.4430, 0.3427, 32.754, 0.154, 2.650),
    ("BBO", "ITSE", 1.2464, 0.5893, 0.4562, 15.52, 0.149, 1.446),
    ("MOL", "ITSE", 0.9877, 0.7780, 0.5014, 11.43, 0.1468, 0.8769),
    ("LUS", "ITSE*", 1.2012, 0.9096, 0.4593, 15.46, 0.151, 0.799),
    ("GSA", "ITSE", 1.4379, 1.2208, 0.7363, 24.0, 0.107, 0.597),
    ("GOA", "ITSE", 1.3825, 1.4608, 0.5462, 20.5, 0.130, 0.971),
    ("SFS", "ITSE", 1.2837, 1.3392, 0.7780, 22.8, 0.103, 0.584),
    ("SSA", "ITSE", 1.3381, 1.1204, 0.6361, 20.30, 0.119, 0.690),
    ("IKA", "ITSE", 1.0426, 1.0093, 0.5999, 15.00, 0.128, 0.753),
    ("TSA", "ITSE", 1.1281, 0.9567, 0.5671, 15.57, 0.131, 0.758),
    ("KA", "ITSE", 1.0685, 1.0018, 0.5103, 13.6, 0.143, 0.771),
    ("ALO", "ITSE", 0.81918, 0.24366, 0.96832, 0.0, 0.1384, 4.236),
    ("PSA", "ITAE", 1.2771, 0.8471, 0.4775, 16.84, 0.144, 0.804),
    ("CAS", "ITAE", 0.5613, 0.3670, 0.2326, None, 0.3028, 0.4434),
    ("CFA", "ITAE", 0.6610, 0.4951, 0.2561, 0.0, 0.2691, 0.3739),
    ("ASO", "ITAE", 0.9068, 0.4626, 0.3279, None, None, None),
    ("COLM", "ITAE*", 0.8870, 0.6460, 0.3090, None, None, None),
    ("ACO", "ITAE", 0.2442, 0.1423, 0.0427, 8.871, 0.838, 2.641),
]

if __name__ == "__main__":
    np.seterr(all="ignore")
    print("一、全局最优（界 [0.2,2]^3）")
    opt = {}
    for T in (1.0, 2.0, 5.0, 10.0):
        for col, nm in ((0, "ITSE"), (1, "ITAE")):
            g, c = optimum(col, T)
            opt[(nm, T)] = (g, c)
            m = metrics(g[None])
            print(f"  {nm} T={T:>4}s  Kp={g[0]:.4f} Ki={g[1]:.4f} Kd={g[2]:.4f}  J={c:.6f}  超调{m[0]:.2f}% tr={m[1]:.3f} ts={m[2]:.3f}")
    print("\n二、已发表增益重算（J 取 T=2s 与 10s；比值=J/同目标全局最优）")
    print("  算法  目标   Kp      Ki      Kd     | 重算 超调%  tr     ts    | 原文 超调%  tr     ts    | J/J*(T=2) J/J*(T=10)")
    G = np.array([r[2:5] for r in PUB])
    c2, c10 = costs(G, 2.0), costs(G, 10.0)
    for i, r in enumerate(PUB):
        col = 0 if r[1].startswith("ITSE") else 1
        nm = "ITSE" if col == 0 else "ITAE"
        m = metrics(G[i:i + 1])
        f = lambda x, w: f"{x:{w}}" if x is not None else " " * (int(w.split('.')[0]) - 1) + "-"
        print(f"  {r[0]:<5}{r[1]:<6}{r[2]:.4f}  {r[3]:.4f}  {r[4]:.4f} | {m[0]:9.2f} {m[1]:6.3f} {m[2]:6.3f} | "
              f"{f(r[5], '9.2f')} {f(r[6], '6.3f')} {f(r[7], '6.3f')} | {c2[i, col] / opt[(nm, 2.0)][1]:8.2f} {c10[i, col] / opt[(nm, 10.0)][1]:8.2f}")
