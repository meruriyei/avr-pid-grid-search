"""把同一抽样框（引用 Gaing 2004 或 Gozde 2011）用于 2004–2020 年，只做到题名筛选，用来报告已读 28 篇的覆盖率。
输出 query_result_2004-2020.json。运行：python3 query_2004_2020.py"""
import json, time, subprocess, urllib.parse
SRC = {"W2122250135": "gaing2004", "W2017510047": "gozde2011"}; out = {}
for wid, tag in SRC.items():
    n = 0
    for year in range(2004, 2021):
        page = 1
        while True:
            q = urllib.parse.urlencode({"filter": f"cites:{wid},publication_year:{year}", "per-page": 200, "page": page, "select": "id,doi,title,publication_year,type,primary_location,open_access,language"})
            for attempt in range(5):
                try:
                    raw = subprocess.run(["curl", "-s", "-m", "60", "https://api.openalex.org/works?" + q], capture_output=True, text=True).stdout; r = json.loads(raw); r["results"]; break
                except Exception as e: print("重试", year, attempt, raw[:120]); time.sleep(6)
            else: raise SystemExit("检索失败")
            for w in r["results"]:
                e = out.setdefault(w["id"], {"doi": w.get("doi"), "title": w.get("title"), "year": w.get("publication_year"), "lang": w.get("language"), "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"), "oa": (w.get("open_access") or {}).get("oa_status"), "cites": []}); e["cites"].append(tag); n += 1
            if page * 200 >= r["meta"]["count"]: break
            page += 1; time.sleep(0.4)
        time.sleep(0.3)
    print(tag, "被引（2004–2020）", n, flush=True)
json.dump({"retrieved": time.strftime("%Y-%m-%d"), "works": out}, open("query_result_2004-2020.json", "w"), ensure_ascii=False, indent=0); print("合并去重后", len(out))
