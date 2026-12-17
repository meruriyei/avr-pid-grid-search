"""用重算核对 Gemini 的提取结果：对每组抄出的三增益 PID，按标准对象理想 PID 重算峰值、调节时间（2%、5%）、上升时间，
与抄出的印刷指标比较。两者在 0.01 以内记为"复现"——这同时说明增益和指标都抄对了。运行（普查目录）：python check_extraction.py"""
import json, glob, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import avr_model as P
P.KA = 10.0
C = json.load(open("candidates.json")); C = {k.split("/")[-1]: v for k, v in C.items()}
def num(x):
    try: return float(str(x).replace("%", "").strip())
    except Exception: return None
t = np.arange(0, 30, 1e-4); rows = []
for f in sorted(glob.glob("extraction/batch*-result.json")):
    for r in json.load(open(f)):
        wid = r.get("id"); meta = C.get(wid)
        if meta is None: continue                      # 题名规则修正后已排除
        pl = r.get("plant") or {}; std = all(abs((num(pl.get(k)) or -9) - v) < 1e-9 for k, v in dict(Ka=10, Ta=0.1, Ke=1, Te=0.4, Kg=1, Tg=1, Ks=1, Ts=0.01).items()) if pl else None
        for s in (r.get("pid_sets") or []):
            g = [num(s.get(k)) for k in ("Kp", "Ki", "Kd")]
            if None in g: continue
            y, st = P.responses(np.array([g]), t); y = y[0]; pk = y.max(); tr = t[np.argmax(y >= .9)] - t[np.argmax(y >= .1)]
            ts = [t[min(np.nonzero(np.abs(y - 1) > b)[0][-1] + 1, len(t) - 1)] if (np.abs(y - 1) > b).any() else 0.0 for b in (.02, .05)]
            ppk = num(s.get("peak_value")); os_ = num(s.get("overshoot_percent")); pts = num(s.get("settling_time")); ptr = num(s.get("rise_time"))
            if ppk is None and os_ is not None: ppk = 1 + os_ / 100
            okp = ppk is not None and abs(ppk - pk) <= 0.01; okt = pts is not None and min(abs(pts - ts[0]), abs(pts - ts[1])) <= 0.01
            rows.append(dict(id=wid, year=meta["year"], title=meta["title"][:60], alg=str(s.get("algorithm"))[:22], g=g, std=std, stable=bool(st[0]),
                             printed=[ppk, pts, ptr], calc=[round(float(pk), 4), round(float(ts[0]), 4), round(float(ts[1]), 4), round(float(tr), 4)], repro=bool(okp and okt), peak_ok=bool(okp), ts_ok=bool(okt)))
json.dump(rows, open("extraction/recomputation_check.json", "w"), ensure_ascii=False, indent=1)
for r in rows:
    print(f'{r["id"]} {r["year"]} {r["alg"]:22s} {r["g"]} 标准对象={r["std"]} | 印 峰值/ts/tr {r["printed"]} | 算 峰值/ts2/ts5/tr {r["calc"]} | {"复现" if r["repro"] else ("峰值对" if r["peak_ok"] else "") + ("ts对" if r["ts_ok"] else "") or "不符"}')
print("组数", len(rows), "复现", sum(r["repro"] for r in rows), "| 涉及论文", len({r["id"] for r in rows}), "其中至少一组复现的", len({r["id"] for r in rows if r["repro"]}))
