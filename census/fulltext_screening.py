"""由提取结果生成fulltext_screening结论（F1–F4），人工覆盖项写在 OVERRIDE 里并注明理由。输出 fulltext_screening.json 与 fulltext_screening.md。"""
import json, glob
STD = dict(Ka=10, Ta=0.1, Ke=1, Te=0.4, Kg=1, Tg=1, Ks=1, Ts=0.01)
def num(x):
    try: return float(str(x).replace("%", "").strip())
    except Exception: return None
C = {k.split("/")[-1]: v for k, v in json.load(open("candidates.json")).items()}
R = {}
for f in sorted(glob.glob("extraction/batch*-result.json")):
    if "batch10" in f: continue
    for r in json.load(open(f)):
        if r.get("id") in C and (r["id"] not in R or r.get("fulltext_read")): R[r["id"]] = r      # 同一篇有多条时取读到全文的那条
# 人工覆盖：键为 id，值为 (字段, 结论, 理由)。依据是提取结果的 notes、批10 的复核和我对原文的核对。
OVERRIDE = json.load(open("fulltext_screening_manual.json")) if __import__("os").path.exists("fulltext_screening_manual.json") else {}
out = {}
for k, w in C.items():
    r = R.get(k); d = {"year": w["year"], "title": w["title"], "doi": w["doi"]}
    if not r or not r.get("fulltext_read"): d.update(F1=False, decision="未取得全文"); out[k] = d; continue
    pl = r.get("plant") or {}; vals = {a: num(pl.get(a)) for a in STD}
    f2 = None if any(v is None for v in vals.values()) else all(abs(vals[a] - STD[a]) < 1e-9 for a in STD)
    sets = [s for s in (r.get("pid_sets") or []) if None not in [num(s.get(a)) for a in ("Kp", "Ki", "Kd")]]
    f3 = len(sets) > 0
    f4 = any((num(s.get("peak_value")) is not None or num(s.get("overshoot_percent")) is not None) and num(s.get("settling_time")) is not None for s in sets)
    d.update(F1=True, F2=f2, F3=f3, F4=f4, n_sets=len(sets), plant=pl)
    for fld, val, why in OVERRIDE.get(k, []): d[fld] = val; d.setdefault("override", []).append(f"{fld}={val}: {why}")
    d["decision"] = "纳入" if (d["F2"] is True and d["F3"] and d["F4"]) else "待定" if d["F2"] is None and d["F3"] else "排除"
    d["reason"] = "" if d["decision"] == "纳入" else "F2 对象待核" if d["decision"] == "待定" else "；".join(x for x, ok in (("F2 对象不是标准 AVR", d["F2"] is not False), ("F3 无三增益 PID 结果", d["F3"]), ("F4 未印峰值和调节时间", d["F4"] or not d["F3"])) if not ok)
    out[k] = d
json.dump(out, open("fulltext_screening.json", "w"), ensure_ascii=False, indent=1)
import collections; print(dict(collections.Counter(d["decision"] for d in out.values())))
for k, d in sorted(out.items(), key=lambda kv: (kv[1]["decision"], kv[1]["year"])):
    print(f'{d["decision"]:5s} {k} {d["year"]} {d["title"][:58]:58s} | {d.get("reason","")} {"; ".join(d.get("override",[]))[:90]}')
