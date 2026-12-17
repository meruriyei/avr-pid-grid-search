"""第二、三档八篇来源中可重算的四组增益：SCA（Hekimoğlu 2019）、MBO（Sambariya 2017）、TLBO（Chatterjee 2016）、
ACO–NM（Blondin 2018）。重算峰值、调节时间（2%、5%）、上升时间，并计算 Gaing 准则 W 的两种读法。项目根目录运行。"""
import numpy as np, avr_model as P
P.KA = 10.0
def met(g, T=30.0, dt=1e-4):
    t = np.arange(0, T, dt); y = P.responses(np.array([g]), t)[0][0]; pk = y.max()
    tr = t[np.argmax(y >= 0.9)] - t[np.argmax(y >= 0.1)]
    ts = {b: (t[np.nonzero(np.abs(y - 1) > b)[0][-1] + 1] if (np.abs(y - 1) > b).any() else 0.0) for b in (0.02, 0.05)}
    ise = np.trapezoid((1 - y) ** 2, dx=dt); itse = np.trapezoid(t * (1 - y) ** 2, dx=dt)
    return pk, ts[0.02], ts[0.05], tr, ise, itse
def W(pk, ts, tr, beta, form): return (1 - np.exp(-beta)) * (pk if form == "peak" else pk - 1) + np.exp(-beta) * (ts - tr)
for name, g, note in (("SCA 2019", (0.9826, 0.8337, 0.4982), "印 Mp 1.114, ts 0.724, tr 0.148；J=0.2844（β=1）"),
                      ("MBO 2017", (1.2454, 0.7516, 0.4821), "印 调节时间 4.995, 峰值 1.116；目标 ISE"),
                      ("TLBO 2016", (0.5302, 0.4001, 0.1787), "印 MP 0.0100 pu（阶跃 0.01）, TR 0.3537, TS 0.5603, FOD 0.0246"),
                      ("ACO-NM 2018 β=1, 2%", (0.67387, 0.59506, 0.262173), "印 超调 1.67%, ts 0.3860, tr 0.2580, J=0.6898"),
                      ("ACO-NM 2018 β=1.5, 2%", (0.63475, 0.48005, 0.22665), "印 超调 0.61%, ts 0.4451, tr 0.2918, J=0.8159"),
                      ("Gaing 2004 β=1", (0.6570, 0.5389, 0.2458), "ACO-NM 文中按 2% 带重算：ts 0.4114, tr 0.2723, J=0.6906"),
                      ("Gaing 2004 β=1.5", (0.6254, 0.4577, 0.2187), "ACO-NM 文中按 2% 带重算：ts 0.4609, tr 0.3007, J=0.8160")):
    pk, t2, t5, tr, ise, itse = met(g); b = 1.5 if "1.5" in name else 1.0
    print(f"{name:22s} 峰值 {pk:.4f} ts2% {t2:.4f} ts5% {t5:.4f} tr {tr:.4f} ISE {ise:.4f} ITSE {itse:.5f} | W峰值式 {W(pk, t2, tr, b, 'peak'):.4f} W超调式 {W(pk, t2, tr, b, 'os'):.4f} | {note}")
