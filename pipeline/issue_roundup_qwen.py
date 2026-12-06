# -*- coding: utf-8 -*-
"""
이슈 코퍼스 거르기 - 모음 기사 판정을 Jev 대신 자체 서버 Qwen 으로 (12/01 개발자 'Jev 가 안되면 Qwen 으로', D113, 결과 전 커밋)
article_filter.judge 와 같은 질문 · 같은 보기: 모음 기사에서 이슈 사건 낱말이 든 꼭지만 떼어 (article_filter.piece_of) 'about' 0 (이름만 스침) · 1 (같은 사건에 이어짐) · 2 (그 이야기) 를 고르게 함.
0 이면 뺌, 판정을 못 받으면 남김 (빼는 쪽만 조심 - article_filter 와 같음). 글은 안 지음.
-> cache/landscape/issue_roundup.json (url -> {issue, about})  · 답마다 저장, 다시 돌려도 이어서
python pipeline/issue_roundup_qwen.py
"""
import json, os, re, sys, threading
import concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import topics
from article_filter import piece_of
from issue_keywords import SRC
from support_targets import llm

OUT = "cache/landscape/issue_roundup.json"; _L = threading.Lock()


def ask(ti, piece, kw):
    p = f"""'{kw}' 키워드로 모은 뉴스 기사 '{ti[:90]}' 에서 '{kw}'가 나온 부분만 떼어 온 것
{piece[:3000]}

떼어 온 이 부분은 '{kw}'와 어떤 관계인가? 하나만 골라라.
2 = '{kw}' 이야기다
1 = 다른 이야기지만 '{kw}'와 같은 사건 · 수사 · 재판 · 인물 · 장소 · 현상에 직접 이어진 내용이다
0 = '{kw}'가 이름만 스치듯 나올 뿐 이어진 내용이 없다
출력은 JSON 하나만: {{"about": 0 또는 1 또는 2}}"""
    r = llm(p)
    try: return int(r["about"]) if r else None
    except (KeyError, ValueError, TypeError): return None


def main():
    F = json.load(open("cache/landscape/issue_filter.json", encoding="utf-8")); done = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    jobs = []
    for name, ts, EV, d0, d1 in SRC:
        body = {}; title = {}
        for T in ts:
            d = topics.load()[T]["d"]
            for b in json.load(open(f"{d}/bodies.json", encoding="utf-8")): title.setdefault(b["url"].split("?")[0], b["title"])
            for ln in open(f"{d}/bodies.jsonl", encoding="utf-8"):
                r = json.loads(ln)
                if r.get("body"): body.setdefault(r["url"].split("?")[0], r["body"])
        for i, v in F[name].items():
            words = sorted({w for ws in EV[i].values() for x in ws for w in x.split("/")}, key=len, reverse=True); kre = re.compile("|".join(map(re.escape, words)))
            for u in v["roundup"]:
                k = f"{i}|{u}"
                if k in done: continue
                pc = piece_of(body.get(u) or "", kre)
                if not pc: done[k] = dict(issue=i, about=None, note="꼭지 못 뗌"); continue        # article_filter 는 이 경우 뺌 (잴 것이 없다)
                jobs.append((k, i, title[u], pc, " · ".join(EV[i].keys())))
    print("판정할 모음 기사", len(jobs), flush=True)

    def one(j):
        k, i, ti, pc, kw = j; a = ask(ti, pc, kw)
        with _L: done[k] = dict(issue=i, about=a); json.dump(done, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    with cf.ThreadPoolExecutor(3) as ex: list(ex.map(one, jobs))
    from collections import Counter
    c = Counter((v["issue"], v["about"]) for v in done.values()); print(dict(c))


if __name__ == "__main__":
    main()
