"""题名筛选（规则写死，可重复）。输入 query_result.json，输出 candidates.json 和统计。
T1：题名含 AVR 或 voltage regulat（不分大小写）。
T2：题名不含表明控制器不是三增益整数阶 PID 的词（分数阶、PIDA、PIDD2、TID、FOPID、模糊、神经网络、滑模、状态反馈、LQR、MPC、级联等）。
T3：题名不表明是综述。
T4：题名不表明是另一个问题或另一类控制器（AVR–LFC 联合、PSS、微电网、观测器、解析鲁棒设计、带滤波或附加项的 PID 变体、新对象模型等），且语言为英语。
通过 T1–T3 的进入fulltext_screening。运行：python3 title_screening.py"""
import json, re, collections
W = json.load(open("query_result.json"))["works"]
t1 = re.compile(r"\bAVR\b|voltage regulat", re.I)
t2 = re.compile(r"fraction|FOPID|FO-PID|PI.?D.?[µμ]|PI\^|PIDA\b|PID-A|accelerat|PIDD|PIDND|second.order derivative|double derivative|\bTID\b|tilt|fuzzy|neural|neuro|sliding|state.feedback|\bLQR\b|\bMPC\b|predictive|cascad|2-?DOF|two.degree|reinforcement|deep|sigmoid|nonlinear PID|non-linear PID|\bFOPI\b|PIλ|real PID|PIDF\b|PID plus|multi.term|high.order|higher.order|adaptive", re.I)
t4 = re.compile(r"LFC|PSS|multi-area|microgrid|DOBC|observer|CRONE|emotional|variable structure|ANN\b|test kit|DC-DC|PI controller|PI/PID|time.delayed|FPID|four-parameter|PIDC|PID-F|TIλ|mathrm|Gudermannian|saturation-based|WGC|Hurwitz|D-Decomposition|6ISO|master/slave|frequency design|thermal power|multivariable|transient stability|excitation voltage limit", re.I)
t3 = re.compile(r"\breview\b|survey|overview|state.of.the.art|bibliometric", re.I)
st = collections.Counter(); cand = {}
for k, w in W.items():
    t = w["title"] or ""
    if not t1.search(t): st["T1 不含 AVR"] += 1; continue
    if t3.search(t): st["T3 综述"] += 1; continue
    if t2.search(t): st["T2 非三增益 PID"] += 1; continue
    if t4.search(t) or (w.get("lang") not in (None, "en")): st["T4 其他问题或控制器、非英语"] += 1; continue
    st["通过"] += 1; cand[k] = w
print(dict(st), "| 总数", len(W))
json.dump(cand, open("candidates.json", "w"), ensure_ascii=False, indent=1)
oa = collections.Counter((w["oa"] or "?") for w in cand.values()); print("开放获取状态:", dict(oa)); print("年份:", dict(sorted(collections.Counter(w["year"] for w in cand.values()).items())))
for k, w in sorted(cand.items(), key=lambda kv: (kv[1]["year"], kv[1]["title"])):
    print(f'{w["year"]} [{(w["oa"] or "?")[:6]:6s}] {(w["title"] or "")[:105]} | {(w["venue"] or "")[:38]}')
