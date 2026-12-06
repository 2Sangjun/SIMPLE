"""입력 계약 검사 (docs/data_schema.md). 사용: python pipeline/validate_input.py <주제 폴더>
끝 코드 0 = 통과 (경고만 있어도 통과), 1 = 오류 있음. 파이프라인을 돌리기 전에 먼저 부른다."""
import json, os, re, sys
from datetime import datetime

TS = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}")


def rows(path, errs):
    out = []
    for i, ln in enumerate(open(path, encoding="utf-8"), 1):
        if not ln.strip(): continue
        try: out.append(json.loads(ln))
        except Exception: errs.append(f"{os.path.basename(path)}:{i} JSON 아님")
    return out


def check(d):
    errs, warns = [], []
    p = lambda n: os.path.join(d, n)
    # 1 search.json
    keys = set()
    if not os.path.exists(p("search.json")): errs.append("search.json 없음")
    else:
        try: arts = json.load(open(p("search.json"), encoding="utf-8"))["articles"]
        except Exception as e: arts = []; errs.append(f"search.json 읽기 실패: {e}")
        for i, a in enumerate(arts):
            for k in ("title", "link", "pubDate"):
                if not a.get(k): errs.append(f"search.json articles[{i}].{k} 없음")
            if a.get("link"): keys.add(a["link"])
        if len(keys) < len(arts): warns.append(f"search.json 링크 중복 {len(arts) - len(keys)}건")
    # 2 bodies.jsonl (선택, D149 - 본문이 없는 기사는 제목만으로 임베딩)
    bod = set()
    if not os.path.exists(p("bodies.jsonl")): warns.append("bodies.jsonl 없음 → 모든 기사를 제목만으로 임베딩 (파급력 · 복잡도에 '제목 기반' 표시, text_basis.py)")
    else:
        for r in rows(p("bodies.jsonl"), errs):
            if "error" in r: continue
            if not r.get("url"): errs.append(f"bodies.jsonl url 없음: {str(r)[:60]}"); continue
            if r.get("published") and not TS.match(r["published"]): warns.append(f"published 형식 아님 (pubDate 로 대신): {r['url']}")
            if r.get("body"): bod.add(r["url"])
        miss = keys - bod
        if miss and bod: warns.append(f"본문 없는 기사 {len(miss)}건 → 제목만 (한 주제에 본문 · 제목이 섞임)")
        elif miss: warns.append("본문 있는 기사 없음 → 모든 기사를 제목만으로 임베딩")
        if bod - keys: errs.append(f"search.json 에 없는 본문 url {len(bod - keys)}건")
    # 3 recount.jsonl (선택)
    if os.path.exists(p("recount.jsonl")):
        for r in rows(p("recount.jsonl"), errs):
            if "url" not in r or "total" not in r: errs.append(f"recount.jsonl url/total 없음: {str(r)[:60]}")
    # 4 full_comments.jsonl (선택)
    nos = set()
    if os.path.exists(p("full_comments.jsonl")):
        opt = {"likes": 0, "dislikes": 0, "reply_count": 0}; absent = dict.fromkeys(opt, 0); n = 0
        for r in rows(p("full_comments.jsonl"), errs):
            if "error" in r: continue
            if r.get("u") not in keys: errs.append(f"full_comments 의 u 가 search.json 에 없음: {r.get('u')}"); continue
            for c in r.get("comments", []):
                n += 1
                for k in ("text", "date", "comment_no"):
                    if k not in c: errs.append(f"full_comments {r['u']} 댓글에 {k} 없음"); break
                else:
                    if not TS.match(c["date"]): errs.append(f"댓글 date 형식 아님: {c['date']}")
                    nos.add((r["u"], str(c["comment_no"])))
                for k in opt:
                    if k not in c: absent[k] += 1
        for k, v in absent.items():
            if n and v: warns.append(f"댓글 {v}/{n} 에 {k} 없음 → 0 으로 읽음 (관련 지수 꺼짐)")
    else: warns.append("full_comments.jsonl 없음 → 댓글 단계 안 돈다")
    # 5 full_replies.jsonl (선택)
    if os.path.exists(p("full_replies.jsonl")):
        for r in rows(p("full_replies.jsonl"), errs):
            if "error" in r: continue
            for k in ("u", "parent", "replies"):
                if k not in r: errs.append(f"full_replies {k} 없음: {str(r)[:60]}")
            if nos and (r.get("u"), str(r.get("parent"))) not in nos: warns.append(f"부모 댓글을 못 찾음: {r.get('u')} {r.get('parent')}")
            for x in r.get("replies", []):
                if "text" not in x or "date" not in x: errs.append(f"답글에 text/date 없음: {r.get('u')}")
    return errs, warns


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    e, w = check(sys.argv[1])
    for x in w[:30]: print("경고:", x)
    for x in e[:30]: print("오류:", x)
    print(f"오류 {len(e)} · 경고 {len(w)}")
    sys.exit(1 if e else 0)
