"""用 IKA 原文（IEEE Access 2019, 表2/表3）核对：原文 ITSE 定义为 e = Vref - Vs（传感器输出）。
找出哪个仿真时长能复现原文的 ITSE 列，并和穷举最优比较。"""
import numpy as np
import avr_model as P

def resp_vs(g, t):
    g = np.atleast_2d(g); n = len(g)
    kp, ki, kd = g[:, 0], g[:, 1], g[:, 2]
    D = np.tile(P.OPEN_S, (n, 1)); D[:, 3] += P.KA * kd; D[:, 4] += P.KA * kp; D[:, 5] += P.KA * ki
    comp = np.zeros((n, 5, 5)); comp[:, 0, :] = -D[:, 1:] / D[:, :1]; comp[:, 1:, :-1] = np.eye(4)
    p = np.linalg.eigvals(comp)
    N = P.KA * np.stack([kd, kp, ki], 1)
    Np = sum(N[:, k, None] * p ** (2 - k) for k in range(3))
    dD = sum((5 - k) * D[:, k, None] * p ** (4 - k) for k in range(5))
    return 1 + np.einsum('ni,nit->nt', Np / (p * dD), np.exp(p[:, :, None] * t[None, None, :])).real

ROWS = [  # 原文表2 增益、表3 的 Mp% ts tr tp ITSE
    ("IKA", 1.0426, 1.0093, 0.5999, 15.00, 0.753, 0.128, 0.269, 6.161e-3),
    ("PSO[39]", 1.3541, 0.9266, 0.4378, 18.82, 0.815, 0.149, 0.328, 7.172e-3),
    ("DE", 1.9499, 0.4430, 0.3427, 32.85, 2.649, 0.152, 0.360, 2.235e-2),
    ("ABC", 1.6524, 0.4083, 0.3654, 25.01, 3.094, 0.156, 0.360, 1.803e-2),
    ("LUS", 1.2012, 0.9096, 0.4593, 15.56, 0.800, 0.149, 0.322, 6.408e-3),
    ("PSA", 1.2771, 0.8471, 0.4775, 16.84, 0.804, 0.144, 0.316, 6.421e-3),
    ("BBO", 1.2464, 0.5893, 0.4596, 15.52, 1.446, 0.149, 0.317, 7.773e-3),
    ("GOA", 1.3825, 1.4608, 0.5462, 20.53, 0.971, 0.130, 0.286, 6.332e-3),
]
G = np.array([r[1:4] for r in ROWS])
dt = 1e-4
print("ITSE×1e3（e=Vref-Vs / e=Vref-Vt），各仿真时长；最后一列为原文")
print("  方案      " + "".join(f"T={T:<4}Vs    Vt     " for T in (1, 2, 5, 10)) + "原文")
for i, r in enumerate(ROWS):
    s = f"  {r[0]:<9}"
    for T in (1, 2, 5, 10):
        t = np.arange(0, T + dt / 2, dt)
        es, et = 1 - resp_vs(G[i:i+1], t)[0], 1 - P.responses(G[i:i+1], t)[0][0]
        s += f"{np.trapezoid(t*es*es, dx=dt)*1e3:8.3f}{np.trapezoid(t*et*et, dx=dt)*1e3:8.3f}   "
    print(s + f"{r[8]*1e3:7.3f}")
print("\n重算瞬态指标 vs 原文（Mp% ts tr）")
for i, r in enumerate(ROWS):
    m = P.metrics(G[i:i+1])
    print(f"  {r[0]:<9} 重算 {m[0]:6.2f} {m[2]:6.3f} {m[1]:6.3f} | 原文 {r[4]:6.2f} {r[5]:6.3f} {r[6]:6.3f}")
