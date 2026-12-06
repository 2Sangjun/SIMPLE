"""입력 계약 폴더 -> 분석이 읽는 기초 파일 (map_data.json · bodies.json) + 주제 등록.
예전에는 수집 실행기가 하던 일이다. 수집기를 뺀 공개판에서는 이 파일이 계약과 분석 사이를 잇는다.

    python pipeline/build_base.py <계약 폴더> <주제 이름> <키워드>[,<키워드>...]

    map_data.json   {"issue": {keyword, t0, span_h, n_articles, n_reaction}, "articles": [{h, r, ti, s, j, u}]}
                    h = 첫 기사부터 시간 (시), r = 기사 댓글 수 (recount.jsonl 의 total, 없으면 full_comments 에서 센다)
    bodies.json     임베딩에 넣을 글 (D149: 본문 있으면 제목 + 본문 앞 512 토큰 (D01), 없으면 제목만). bodies.jsonl 은 없어도 된다
                    발행 시각 = 본문 줄의 published, 없으면 search.json 의 pubDate
    cache/topics/<이름>/topic.json   d = 계약 폴더 (임베딩 캐시 · 결과가 그 옆에 쌓인다)
먼저 validate_input.py 가 통과해야 한다. 키워드 = 제목에 들면 '키워드 기사' (분석의 중심 o 가 된다)."""
import json, os, sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def when(s):
    """발행 시각 글 -> datetime. 'YYYY-MM-DD HH:MM:SS' · RFC 822 · 'YYYY-MM-DD' (날짜만이면 그날 0 시)"""
    from email.utils import parsedate_to_datetime
    s = (s or "").strip()
    for f in (lambda x: datetime.strptime(x[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S"),
              lambda x: parsedate_to_datetime(x).replace(tzinfo=None),
              lambda x: datetime.strptime(x[:10], "%Y-%m-%d")):
        try: return f(s)
        except Exception: pass
    return None


def main(d, name, kws):
    import export_bodies, topics, text_basis
    arts = {a["link"]: a for a in json.load(open(f"{d}/search.json", encoding="utf-8"))["articles"]}
    bod = {}
    if os.path.exists(f"{d}/bodies.jsonl"):
        for ln in open(f"{d}/bodies.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            if "error" not in r and r.get("url"): bod[r["url"]] = r
    # 시각: 본문 줄의 published (정확한 시각) -> 없으면 search.json 의 pubDate
    pub = {u: when((bod.get(u) or {}).get("published")) or when(a.get("pubDate")) for u, a in arts.items()}
    cnt = {}
    if os.path.exists(f"{d}/recount.jsonl"):
        for ln in open(f"{d}/recount.jsonl", encoding="utf-8"):
            r = json.loads(ln); cnt[r["url"]] = r["total"]
    elif os.path.exists(f"{d}/full_comments.jsonl"):
        for ln in open(f"{d}/full_comments.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            if "error" not in r: cnt[r["u"]] = len(r["comments"])
    urls = [u for u in arts if pub[u]]
    if not urls: sys.exit("발행 시각을 읽을 수 있는 기사가 없다")
    t0 = min(pub[u] for u in urls)
    rows = [dict(h=round((pub[u] - t0).total_seconds() / 3600, 2), r=int(cnt.get(u, 0)), ti=arts[u]["title"], s=arts[u].get("source", ""), j="", u=u) for u in urls]
    rows.sort(key=lambda a: a["h"])
    issue = dict(keyword=kws[0], t0=t0.strftime("%Y-%m-%dT%H:%M"), span_h=rows[-1]["h"], n_articles=len(rows), n_reaction=sum(a["r"] for a in rows))
    json.dump(dict(issue=issue, articles=rows), open(f"{d}/map_data.json", "w", encoding="utf-8"), ensure_ascii=False)
    # 임베딩 글 (D149): 본문이 있으면 제목 + 본문 앞 512 토큰 (D01), 없으면 제목만 - 같은 compose 로 만든다
    out, nb = [], 0
    for u in urls:
        a, body = arts[u], ((bod.get(u) or {}).get("body") or "")
        nb += bool(body.strip())
        out.append(dict(url=u, title=a["title"], source=a.get("source", ""), journalist=(bod.get(u) or {}).get("journalist"), pubDate=a.get("pubDate", ""),
                        n_chars=len(body), short=len(body) < export_bodies.MIN_CHARS, text=export_bodies.compose(a["title"], body)))
    json.dump(out, open(f"{d}/bodies.json", "w", encoding="utf-8"), ensure_ascii=False)
    tb = text_basis.summarize(nb, len(urls) - nb)
    topics.save(name, dict(query=kws[0], kws=kws, d=d, pool=False, order=99, text_basis=tb,
                           **{"from": t0.strftime("%Y-%m-%d"), "to": (t0 + timedelta(hours=rows[-1]["h"])).strftime("%Y-%m-%d")}))
    print(f"기사 {len(rows)} (본문 {tb['n_body']} · 제목만 {tb['n_title']} -> 글 기준 {tb['basis']}) · 댓글 {issue['n_reaction']} · t0 {issue['t0']}"
          f" -> {d}/map_data.json · bodies.json · cache/topics/{name}/topic.json")
    if tb["basis"] != "본문":
        for k, v in text_basis.labels(name).items(): print(f"  [{k}] {v}")


if __name__ == "__main__":
    if len(sys.argv) != 4: sys.exit(__doc__)
    main(sys.argv[1].rstrip("/\\"), sys.argv[2], [k for k in sys.argv[3].split(",") if k])
