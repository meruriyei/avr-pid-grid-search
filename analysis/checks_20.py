"""两项小核对，项目根目录运行：(1) ALO 2025（W4406717599）印刷的 ITAE 值对应哪个时长；(2) Ki=0 面（及 0<Ki<0.01）上的最小 ITSE 与参考值之比。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore"); dt = 1e-3; t = np.arange(0, 20 + dt / 2, dt); out = {}
for n, g, pr in (("ALO", (0.33856, 0.21424, 0.039368), 0.37403), ("BA", (0.99597, 1.2979, 0.12533), 0.45416), ("GWO", (0.4865, 0.27191, 0.046298), 0.38289)):
    f = t * np.abs(1 - P.responses(np.array([g]), t)[0][0]); c = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2) * dt]); k = int(np.argmax(c >= pr))
    out[n] = {"printed": pr, "T_match": float(t[k]) if c[-1] >= pr else None, "itae": {T: float(c[int(T * 1000)]) for T in (2, 5, 10, 20)}}; print(n, out[n])
J = json.load(open("analysis/data/itse_vs_horizon.json")); tt = None
for T in (2.0, 10.0):
    js = J["opt"][J["T"].index(T)][3]; s = np.arange(0, T + 1e-3, 2e-3); kp, kd = np.meshgrid(np.linspace(0.01, 2, 60), np.linspace(0, 2, 60)); r = {}
    for ki in (1e-7, 0.005, 0.01, 0.05):
        G = np.stack([kp.ravel(), np.full(kp.size, ki), kd.ravel()], 1); y, st = P.responses(G, s); j = np.trapezoid(s * (1 - y) ** 2, dx=2e-3, axis=1); j[~st | ~np.isfinite(j)] = np.inf; r[ki] = float(j.min() / js)
    out[f"Ki0_T{T}"] = r; print("T", T, "各 Ki 面上最小比值", r)
json.dump(out, open("analysis/data/checks_20.json", "w"), indent=1)
