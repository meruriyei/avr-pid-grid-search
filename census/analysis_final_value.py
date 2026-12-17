"""对普查中不复现的各组试"有限仿真时长 + 以末值为终值"的读法（MATLAB stepinfo 的默认做法）：
仿真到 T_end 为止，终值取 y(T_end)；超调 = (峰值 − 终值)/终值；调节时间按终值的 ±2%（及 1%、5%）带；上升时间按终值的 10%–90%。
对 T_end 从 0.5 s 到 20 s 扫描，报告与印刷的超调、调节时间、上升时间最接近的 T_end。项目根目录运行。"""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd()); import avr_model as P
P.KA = 10.0; np.seterr(all="ignore")
RV = json.load(open("census/readings_test.json")); bad = [r for r in RV if r["class"] != "ideal"]
dt = 1e-4; t = np.arange(0, 20 + dt / 2, dt); Tends = np.round(np.concatenate([np.arange(0.5, 3.01, 0.05), np.arange(3.25, 20.01, 0.25)]), 2); out = []
for r in bad:
    y = P.responses(np.array([r["g"]]), t)[0][0]; ppk, pts, ptr = r["printed"]; pos = (ppk - 1) * 100; best = None
    for Te in Tends:
        n = int(round(Te / dt)) + 1; yy = y[:n]; tt = t[:n]; yf = yy[-1]; os_ = (yy.max() - yf) / yf * 100
        tr = tt[np.argmax(yy >= 0.9 * yf)] - tt[np.argmax(yy >= 0.1 * yf)]
        ts = [tt[min(np.nonzero(np.abs(yy - yf) > b * abs(yf))[0][-1] + 1, n - 1)] if (np.abs(yy - yf) > b * abs(yf)).any() else 0.0 for b in (0.01, 0.02, 0.05)]
        dts = min(abs(x - pts) for x in ts); sc = max(abs(os_ - pos) / 100, dts) if ptr is None else max(abs(os_ - pos) / 100, dts, abs(tr - ptr))
        if best is None or sc < best[0]: best = (sc, Te, os_, ts, tr, yf)
    sc, Te, os_, ts, tr, yf = best; ok = abs(os_ - pos) / 100 <= 0.01 and min(abs(x - pts) for x in ts) <= 0.01; ok3 = ok and (ptr is None or abs(tr - ptr) <= 0.01)
    out.append(dict(id=r["id"], alg=r["alg"], g=r["g"], printed=dict(os=round(pos, 3), ts=pts, tr=ptr), T_end=float(Te), y_end=round(float(yf), 4), os=round(float(os_), 3), ts=[round(float(x), 4) for x in ts], tr=round(float(tr), 4), repro=bool(ok), repro3=bool(ok3)))
    print(f'{r["alg"][:16]:16s} 印 超调 {pos:6.3f}% ts {pts} tr {ptr} | 最佳 T_end={Te:5.2f} s 末值 {yf:.4f} → 超调 {os_:6.3f}% ts {[round(float(x),3) for x in ts]} tr {tr:.4f} | {"三项全对" if ok3 else "峰值与调节时间对" if ok else ""}', flush=True)
json.dump(out, open("census/analysis_final_value.json", "w"), ensure_ascii=False, indent=1)
print("峰值与调节时间复现:", sum(o["repro"] for o in out), "/", len(out), "；连上升时间也对:", sum(o["repro3"] for o in out))
