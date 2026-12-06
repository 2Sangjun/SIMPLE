# -*- coding: utf-8 -*-
"""
한 사안, 여러 관점.

앞선 판은 기사를 제목 유사도 0.45 로 묶어 '사건'을 만들었다. 그런데 그렇게
묶으면 사건 안에는 거의 같은 기사만 남는다 - 관점 차이를 손으로 지워버린
셈이었다. 실제로 그 안에서 주목은 8배씩 갈리지만, 갈린 이유가 관점이 아니라
플랫폼 노출이었다. 제목이 글자까지 같은 기사가 1,345 대 2 로 갈린다.

그래서 층을 하나 되돌린다.

    사안(토픽)   질의(키워드)가 준다. 느슨하다. 예: 투표용지 부족 사태
    기사         그 사안을 저마다 다르게 접근한다
    관점         그 기사에 달린 댓글이 사안 '너머로' 무엇을 끌어왔는가
    주목         그 기사가 실제로 받은 댓글 수(참값)

관점을 기사 본문이 아니라 '불러낸 반응'으로 정의하는 것이 요점이다. 기사가
어떤 말을 썼는지가 아니라, 사람들이 그 기사를 무엇에 관한 이야기로 읽었는지를
본다. C1 의 투표용지 사태에서는 이렇게 갈렸다.

    재선거 요구      기사 13건  반응 3,823  기사당 294
    이재명·현정부    기사 24건  반응 6,977  기사당 291
    윤석열·전정부    기사  8건  반응 1,629  기사당 204
    부정선거론       기사 26건  반응 4,017  기사당 154

언론이 부정선거론 쪽으로 가장 많은 기사(26건)를 썼지만 기사당 주목은 절반이다.

그리고 시간에 따라 교대한다. 사전투표 무렵엔 부정선거론이 32~46% 였고,
재선거 요구는 0% 였다. 6월 3일 사태가 터진 구간에 재선거 요구가 17% 로
생겨나 이후 18~20% 로 유지되고, 이재명·현정부가 25 -> 39% 로 올라간다.
사건이 없던 관점을 만들어 냈다.

읽을 때 주의할 것 둘.

    기사 하나의 주목은 믿지 않는다. 같은 제목 기사가 1,345 대 2 로 갈리는
    만큼 네이버 노출이 지배한다. 관점 단위로 합쳐야 그 잡음이 상쇄된다.

    CANON 의 표면형 통합('선거관리위원회' -> '선관위')은 손으로 만든 것이다.
    다만 축을 세운 것이 아니라 같은 말을 합친 것이고, 관점의 목록 자체는
    데이터가 준다.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

# 같은 것을 가리키는 여러 표면형을 하나로. 순서가 곧 우선순위다.
CANON = [
    ("선거관리", "선관위"), ("선관위", "선관위"), ("노태악", "선관위"),
    ("투표용지", "투표 관리"), ("투표지", "투표 관리"),
    ("투표함", "투표 관리"), ("기표", "투표 관리"),
    ("부정선거", "부정선거론"),
    ("재투표", "재선거 요구"), ("재선거", "재선거 요구"), ("무효", "재선거 요구"),
    ("이재명", "이재명·현정부"), ("대통령", "이재명·현정부"),
    ("윤석열", "윤석열·전정부"), ("계엄", "윤석열·전정부"), ("내란", "윤석열·전정부"),
    ("민주당", "민주당"),
    ("국민의힘", "국민의힘"), ("장동혁", "국민의힘"), ("한동훈", "국민의힘"),
    ("사전투표", "사전투표제"), ("문재인", "문재인"),
]

# 질의가 준 사안 자체. 관점이 아니므로 빼고 센다 - 선관위 기사에서 댓글이
# 선관위를 말하는 것은 관점이 아니라 동어반복이다.
SUBJECT = {"선관위", "투표 관리"}

TOPIC_KEYWORDS = ["투표용지", "투표지", "투표함", "기표", "선관위", "노태악", "부정선거"]

# 사안 등록부. 사안마다 "사안 자체"가 다르므로 subject 를 따로 들고 다닌다 -
# 사전투표 기사에서 댓글이 사전투표제를 말하는 것은 관점이 아니라 동어반복이다.
# keywords 는 제목에 걸리는 말, subject 는 관점에서 뺄 것.
TOPICS = [
    {"id": "ballot", "name": "투표용지 부족 사태",
     "blurb": "투표 마감 직전 투표용지가 모자란 투표소가 67곳 나왔다.",
     "keywords": ["투표용지", "투표지", "투표함", "기표", "선관위", "노태악"],
     "subject": ["선관위", "투표 관리"]},
    {"id": "early", "name": "사전투표",
     "blurb": "사전투표율이 역대 최고치를 새로 썼다.",
     "keywords": ["사전투표", "사전 투표", "관외", "거소투표"],
     "subject": ["사전투표제", "투표 관리"]},
    {"id": "count", "name": "개표와 승패",
     "blurb": "광역단체장 17곳의 승패가 갈렸다.",
     "keywords": ["개표", "당선", "득표", "출구조사", "승리", "패배", "석권"],
     "subject": ["투표 관리"]},
    {"id": "seoul", "name": "서울시장 초박빙",
     "blurb": "오세훈과 정원오가 1.15%p 차로 갈렸다.",
     "keywords": ["오세훈", "서울시장", "정원오"],
     "subject": ["투표 관리"]},
    {"id": "fraud", "name": "부정선거 논란",
     "blurb": "부정선거론자의 입국과 투표소 현장 충돌.",
     "keywords": ["부정선거", "모스 탄", "모스탄", "무효소송", "재검표"],
     "subject": ["부정선거론"]},
]


def canon(target):
    for key, name in CANON:
        if key in target:
            return name
    return None


def select_topic(articles, keywords=TOPIC_KEYWORDS):
    """사안에 해당하는 기사를 고른다. 느슨하게 - 제목 유사도가 아니다."""
    return [a for a in articles
            if a.get("url") and any(k in (a.get("title") or "") for k in keywords)]


def label_articles(topic_articles, comments, llm_records, true_counts,
                   subject=SUBJECT, min_beyond=5):
    """기사마다 관점을 붙인다 - 댓글이 사안 너머로 가장 많이 끌어온 것."""
    llm_by_cid = {r["cid"]: r for r in llm_records}
    urls = {a["url"] for a in topic_articles}
    by_url = defaultdict(list)
    for c in comments:
        if c.get("article_url") in urls:
            by_url[c["article_url"]].append(c)

    out = []
    for a in topic_articles:
        pulled = Counter()
        n_sampled = 0
        for c in by_url.get(a["url"], []):
            rec = llm_by_cid.get(c.get("cid"))
            if not rec:
                continue
            n_sampled += 1
            for s in rec.get("stances", []):
                if not s.get("evidence_verified"):
                    continue
                k = canon(s.get("target") or "")
                if k and k not in subject:
                    pulled[k] += 1
        if sum(pulled.values()) < min_beyond:
            continue
        out.append({
            "url": a["url"],
            "title": a.get("title", ""),
            "source": a.get("source", ""),
            "pubDate": a.get("pubDate", ""),
            "reaction": true_counts.get(a["url"], 0),
            "n_sampled": n_sampled,
            "perspective": pulled.most_common(1)[0][0],
            "pulled": dict(pulled.most_common(5)),
        })
    return out


def summarize(labeled):
    """관점별로 합친다.

    기사 하나의 주목은 노출 운에 좌우되므로 믿지 않는다. 관점 단위로 합쳐야
    그 잡음이 상쇄된다. 그래서 기사 수가 적은 관점은 기사당 값을 크게 믿지
    않는 편이 낫고, n_articles 를 같이 내보낸다.
    """
    g = defaultdict(list)
    for r in labeled:
        g[r["perspective"]].append(r)
    rows = []
    for name, items in g.items():
        total = sum(r["reaction"] for r in items)
        rows.append({
            "perspective": name,
            "n_articles": len(items),
            "reaction": total,
            "per_article": round(total / len(items)),
            "top": sorted(items, key=lambda r: -r["reaction"])[:4],
        })
    rows.sort(key=lambda r: -r["reaction"])
    return rows


def flow(topic_articles, comments, llm_records, subject=SUBJECT,
         bucket_h=12, min_n=25):
    """관점 점유율의 시간 흐름.

    시각은 기사 발행이 아니라 댓글 작성 시각을 쓴다 - 관점은 댓글에서 나오기
    때문이다. 표본이 min_n 미만인 구간은 비율이 튀므로 내보내지 않는다.
    """
    llm_by_cid = {r["cid"]: r for r in llm_records}
    urls = {a["url"] for a in topic_articles}
    buckets = defaultdict(Counter)
    for c in comments:
        if c.get("article_url") not in urls:
            continue
        d = c.get("date")
        if not d or len(d) < 13:
            continue
        key = f"{d[:10]}T{(int(d[11:13]) // bucket_h) * bucket_h:02d}:00"
        rec = llm_by_cid.get(c.get("cid"))
        if not rec:
            continue
        for s in rec.get("stances", []):
            if not s.get("evidence_verified"):
                continue
            k = canon(s.get("target") or "")
            if k and k not in subject:
                buckets[key][k] += 1

    out = []
    for key in sorted(buckets):
        c = buckets[key]
        n = sum(c.values())
        if n < min_n:
            continue
        out.append({"t": key, "n": n,
                    "share": {k: round(v / n, 4) for k, v in c.items()}})
    return out


def analyze_topic(spec, articles, comments, llm, true_counts):
    """사안 하나를 분석한다. spec 은 TOPICS 의 한 항목."""
    subject = set(spec.get("subject") or SUBJECT)
    sel = select_topic(articles, spec["keywords"])
    labeled = label_articles(sel, comments, llm, true_counts, subject=subject)
    rows = summarize(labeled)
    return {
        "id": spec["id"], "name": spec["name"], "blurb": spec.get("blurb", ""),
        "keywords": spec["keywords"], "subject": sorted(subject),
        "n_topic_articles": len(sel),
        "n_labeled": len(labeled),
        "topic_reaction": sum(true_counts.get(a["url"], 0) for a in sel),
        "labeled_reaction": sum(r["reaction"] for r in labeled),
        "perspectives": rows,
        "order": [r["perspective"] for r in rows],
        "flow": flow(sel, comments, llm, subject=subject),
        "_articles": labeled,
    }


def build(data_path, comments_path, llm_path, recount_path,
          keywords=TOPIC_KEYWORDS):
    from pipeline.events import load_true_counts

    with open(data_path, encoding="utf-8") as f:
        articles = json.load(f)["articles"]
    with open(comments_path, encoding="utf-8") as f:
        comments = json.load(f)
    with open(llm_path, encoding="utf-8") as f:
        llm = json.load(f)
    true_counts = load_true_counts(recount_path)

    topic = select_topic(articles, keywords)
    labeled = label_articles(topic, comments, llm, true_counts)
    rows = summarize(labeled)
    fl = flow(topic, comments, llm)
    order = [r["perspective"] for r in rows]

    return {
        "keywords": keywords,
        "n_topic_articles": len(topic),
        "n_labeled": len(labeled),
        "topic_reaction": sum(true_counts.get(a["url"], 0) for a in topic),
        "labeled_reaction": sum(r["reaction"] for r in labeled),
        "perspectives": rows,
        "order": order,
        "flow": fl,
    }


if __name__ == "__main__":
    res = build("cache/지방_선거/all_now_naver/data.json",
                "export/C1_지방선거_comments.json",
                "export/C1_지방선거_llm.json",
                "cache/recount/C1_지방선거.jsonl")
    print(f"사안 기사 {res['n_topic_articles']} · 관점 붙은 기사 {res['n_labeled']}"
          f" · 반응 {res['labeled_reaction']:,}/{res['topic_reaction']:,}")
    for r in res["perspectives"]:
        print(f"  {r['perspective']:14s} 기사{r['n_articles']:3d} "
              f"반응{r['reaction']:7,} 기사당{r['per_article']:5d}")
    print(f"구간 {len(res['flow'])}")
