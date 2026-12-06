# -*- coding: utf-8 -*-
"""
주제 설정 한 곳 (L1) - cache/topics/{주제}/topic.json. 파일마다 박혀 있던 TOPICS 를 대신한다.

    {"name": "선관위특검", "query": "\"선관위 특검\"", "kws": ["선관위 특검", "선관위특검"],
     "from": "2026-09-21", "to": "2026-09-30", "d": "cache/topics/선관위특검", "pool": false, "order": 4}

    query  네이버 검색어 (따옴표 = 구절 검색, D08 10/28)
    kws    제목에 들면 '키워드 기사' - o (키워드 중심) 와 거르기 (article_filter) 가 쓴다
    d      원자료 폴더. 새 주제는 topic.json 옆 (live.py), 예전 세 주제는 원래 자리
    base · com · bod   기사 메타 · 인기 댓글 · 임베딩 글 (없으면 d 아래 map_data.json · comments.json · bodies.json)
    pool   바구니 주제 - ONLY 없이 구울 때 함께 굽는 주제. 기준 말뭉치가 없는 렌즈(명사 · 감정 · 전문)의 눈금이 이 주제들에서 나온다.
           새 주제는 false - 넣으면 그 렌즈들의 예전 눈금이 움직인다

    python pipeline/topics.py          주제 목록
"""
import json, os

ROOT = "cache/topics"
SEED = {      # 처음 한 번 topic.json 으로 쓰는 예전 세 주제 (10/28 까지 파일마다 박혀 있던 값)
    "지방선거": dict(query="지방 선거", kws=["지방선거", "지선", "지방 선거"], d="cache/지방_선거", base="map_data.json",
                 com="export/C1_지방선거_comments.json", bod="export/C1_지방선거_bodies.json", pool=True, order=1),
    # 예전 표본 (검색 API 최신순, 댓글 있는 기사만). 새 표본 (Apify · 끊김 이어 받기) 은 cache/topics/지방선거_새표본 - 하루 2,800 넘는 날 한낮이 빈다, 정한 뒤 바꾼다
    "특검": dict(query="특검", kws=["특검"], d="cache/e2e/특검_0921_0930", **{"from": "2026-09-21", "to": "2026-09-30"}, pool=True, order=2),
    "부캉이": dict(query="부캉이", kws=["부캉이"], d="cache/e2e/부캉이_0927_1006", **{"from": "2026-09-27", "to": "2026-10-06"}, pool=True, order=3),
}


def path(name): return f"{ROOT}/{name}/topic.json"


def save(name, cfg):
    os.makedirs(f"{ROOT}/{name}", exist_ok=True)
    json.dump(dict(cfg, name=name), open(path(name), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def load():
    """{주제: 설정} - order 순. base · com · bod 는 기본값을 채운다"""
    for n, c in SEED.items():
        if not os.path.exists(path(n)) and os.path.isdir(c["d"]): save(n, c)      # 개발 자료 폴더가 있을 때만
    out = []
    for n in os.listdir(ROOT) if os.path.isdir(ROOT) else []:
        if os.path.exists(path(n)):
            c = json.load(open(path(n), encoding="utf-8")); c.setdefault("d", f"{ROOT}/{n}")
            c.setdefault("base", f"{c['d']}/map_data.json"); c.setdefault("com", f"{c['d']}/comments.json"); c.setdefault("bod", f"{c['d']}/bodies.json")
            out.append((c.get("order", 99), n, c))
    return {n: c for _, n, c in sorted(out)}


def pool(): return {n: c for n, c in load().items() if c.get("pool")}


def add(name, query, kws, d0, d1, d=None, aspects=None):
    """새 주제 - 이미 있으면 그대로 돌려준다 (기간 · 검색어가 다르면 멈춘다: 다른 주제다)"""
    T = load()
    if name in T:
        c = T[name]
        if (c.get("query"), c.get("from"), c.get("to")) != (query, d0, d1): raise ValueError(f"{name} 은 다른 검색어 · 기간으로 이미 있다: {c.get('query')} {c.get('from')}~{c.get('to')}")
        return c
    save(name, dict(query=query, kws=kws, d=d or f"{ROOT}/{name}", pool=False, aspects=list(aspects or []), order=max([c.get("order", 0) for c in T.values()] + [0]) + 1,
                    **{"from": d0, "to": d1}))
    return load()[name]


if __name__ == "__main__":
    for n, c in load().items():
        print(f"{c.get('order', '?'):>3} {n:10s} {c.get('query', ''):18s} {c.get('from', '')}~{c.get('to', '')}  kws={c['kws']}  {c['d']}{'  (바구니)' if c.get('pool') else ''}")
