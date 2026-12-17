"""普查的抽样框：OpenAlex 上引用 Gaing 2004（W2122250135）或 Gozde 2011（W2017510047）、发表于 2021–2026 年的全部文献。
把原始结果存成 query_result.json（含题名、年份、期刊、DOI、开放获取状态、引用了哪一篇）。只用标准库；不带任何个人信息。
运行：python3 query.py"""
import json, time, subprocess, urllib.parse
SRC = {"W2122250135": "gaing2004", "W2017510047": "gozde2011"}
out = {}
for wid, tag in SRC.items():
    n = 0
    for year in range(2021, 2027):
        page = 1
        while True:
            q = urllib.parse.urlencode({"filter": f"cites:{wid},publication_year:{year}", "per-page": 200, "page": page,
                                        "select": "id,doi,title,publication_year,type,primary_location,open_access,cited_by_count,language"})
            for attempt in range(4):        # 用 curl 取，不带密钥；按年份分片，避免游标翻页
                try:
                    raw = subprocess.run(["curl", "-s", "-m", "60", "https://api.openalex.org/works?" + q], capture_output=True, text=True).stdout; r = json.loads(raw); r["results"]; break
                except Exception as e:
                    print("重试", attempt, str(e)[:60], raw[:160]); time.sleep(5)
            else: raise SystemExit("检索失败")
            for w in r["results"]:
                e = out.setdefault(w["id"], {"doi": w.get("doi"), "title": w.get("title"), "year": w.get("publication_year"), "type": w.get("type"), "lang": w.get("language"),
                                             "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"), "oa": (w.get("open_access") or {}).get("oa_status"),
                                             "oa_url": (w.get("open_access") or {}).get("oa_url"), "cited_by": w.get("cited_by_count"), "cites": []})
                e["cites"].append(tag); n += 1
            print(tag, year, "第", page, "页", len(r["results"]), "/", r["meta"]["count"], flush=True)
            if page * 200 >= r["meta"]["count"]: break
            page += 1; time.sleep(0.5)
    print(tag, "被引（2021–2026）", n, flush=True)
json.dump({"retrieved": time.strftime("%Y-%m-%d"), "works": out}, open("query_result.json", "w"), ensure_ascii=False, indent=0)
print("合并去重后", len(out))
