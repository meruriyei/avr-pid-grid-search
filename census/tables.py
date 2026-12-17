"""由 fulltext_screening.json、readings_test.json 生成补充材料用的两张表（纳入 22 篇的结论；排除与未取得的 21 篇及理由）和汇总数字。项目根目录运行。"""
import json, collections, re
D = json.load(open("census/fulltext_screening.json")); RV = json.load(open("census/readings_test.json"))
def tex(s): return re.sub(r"([&%_#$])", r"\\\1", re.sub(r"[^\x20-\x7e]", "", s.replace("é", "\\'e").replace("—", "---").replace("–", "--")))
by = collections.defaultdict(list)
for r in RV: by[r["id"]].append(r)
rows = []; summ = collections.Counter()
for k, d in sorted(D.items(), key=lambda kv: (kv[1]["year"], kv[1]["title"])):
    if d["decision"] != "纳入": continue
    v = by.get(k, []); n = len(v); ni = sum(r["class"] == "ideal" for r in v); other = [r for r in v if r["class"] != "ideal"]
    note = []
    for r in other:
        if r["class"] == "PI-D": note.append("one set reproduced by the PI-D loop")
        elif r["peak_only"] == "PI-D": note.append("peak of one set matches the PI-D loop")
        elif r["peak_only"] == "N100": note.append("peak of one set matches the filtered loop")
    NOTE = {"W4400812627": "one set: reproduced with a derivative filter, N=200", "W4286202979": "one set: peak and rise time agree with a filter, N=130",
            "W4404128639": "one set: reproduced with the derivative on the output", "W4392468475": "two sets: peak agrees with the derivative on the output",
            "W4408635124": "one set: reproduced if simulated for 0.85 s with the last sample taken as final value",
            "W7212134445": "four sets not reproduced; read by its own Eq. (8), another one of the five is",
            "W4406717599": "one set: reproduced with a derivative filter, N=250; one set not reproduced"}
    note = NOTE.get(k, "" if not other else f"{len(other)} set{'s' if len(other) > 1 else ''} not reproduced by either reading")
    cls = "all" if n and ni == n else "some" if ni else "none"; summ[cls] += 1
    rows.append(f'{d["year"]} & {tex(d["title"][:62])}{"..." if len(d["title"]) > 62 else ""} & \\url{{{d["doi"].replace("https://doi.org/", "")}}} & {ni}/{n} & {note}\\\\')
open("analysis/data/tab_census_inc.tex", "w").write("\n".join(rows) + "\n")
rows = []; why = collections.Counter()
EN = {"F2 对象不是标准 AVR": "plant or loop not the standard one", "F3 无三增益 PID 结果": "no three-gain PID result", "F4 未印峰值和调节时间": "peak value and settling time not both printed"}
for k, d in sorted(D.items(), key=lambda kv: (kv[1]["decision"], kv[1]["year"], kv[1]["title"])):
    if d["decision"] == "纳入": continue
    if d["decision"] == "未取得全文": r = "full text not obtained"
    else: r = "; ".join(EN[x.split(" F2=")[0].strip()] for x in d["reason"].split("；") if x.split(" F2=")[0].strip() in EN) or EN["F2 对象不是标准 AVR"]
    why[r] += 1; rows.append(f'{d["year"]} & {tex(d["title"][:70])}{"..." if len(d["title"]) > 70 else ""} & \\url{{{d["doi"].replace("https://doi.org/", "")}}} & {r}\\\\')
open("analysis/data/tab_census_exc.tex", "w").write("\n".join(rows) + "\n")
print("纳入论文按复现情况:", dict(summ)); print("排除/未取得理由:", dict(why))
print("组数", len(RV), "理想回路复现", sum(r["class"] == "ideal" for r in RV), "PI-D 复现", sum(r["class"] == "PI-D" for r in RV), "仅峰值 PI-D", sum(r["peak_only"] == "PI-D" for r in RV), "仅峰值 N100", sum(r["peak_only"] == "N100" for r in RV))

# 不复现各组的滤波系数扫描与 PI-D 读法（来自 analysis_filter_scan.json）
S = json.load(open("census/analysis_filter_scan.json"))["scan"]; rows = []
for r in S:
    d = D[r["id"]]; pr = r["printed"]; f = r["filt"]; q = r["pid"]
    def near(ts, x): return min(ts, key=lambda v: abs(v - x))
    rows.append(f'{d["year"]} & {tex(re.sub(r"\s*\(.*$", "", r["alg"])[:16])} & {pr[0]:.4g} & {pr[1]:.4g} & {"--" if pr[2] is None else format(pr[2], ".3g")} & {f["N"]} & {f["peak"]:.3f} & {near(f["ts"], pr[1]):.3f} & {f["tr"]:.3f} & {q["peak"]:.3f} & {near(q["ts"], pr[1]):.3f} & {q["tr"]:.3f}\\\\')
open("analysis/data/tab_census_scan.tex", "w").write("\n".join(rows) + "\n")
