# -*- coding: utf-8 -*-
"""
이슈 -> 사건 -> 반응.

낱 기사는 사건이 아니다. 6·3 지방선거 하루에 기사가 562건 들어왔지만 그날
사건이 562개였을 리 없다. 완전히 같은 제목만 59건이고, 투표율 속보를 네 개
언론사가 한 시간마다 다시 쓴다. 기사를 세면 사건이 아니라 언론사 물량을 센다.

그래서 기사를 사건으로 묶고(제목 글자 n-gram + 시간 근접), 사건을 단위로 잰다.

    점화 ignition      사건이 낳은 기사 수 · 언론사 수
    증폭 amplification 기사량에서 기대되는 것보다 반응이 얼마나 넘쳤나
    이탈 drift         기사가 말한 것과 댓글이 말한 것이 얼마나 다른가
    감쇠 decay         반응이 꺼지는 데 걸린 시간

그리고 세 겹의 관계를 만든다.

    기사 - 기사   사건화 그 자체
    기사 - 댓글   증폭(양)과 의제 이탈(질)
    댓글 - 댓글   공감 구조, 그리고 작성자로 이은 사건 사이의 다리

두 개의 표본을 섞어 쓰므로 무엇이 무엇에서 나왔는지 구분해 둔다.

    크기(reaction)  recount.py 가 API 에서 센 참값. 기사 전량.
    내용(입장·공감·작성자)  2026-05~06 수집분. 기사당 상위 60건에서 잘렸고
        정렬이 FAVORITE 이라 공감 높은 쪽으로 쏠려 있다. 무작위 표본이 아니라
        "실제로 독자에게 보인 댓글"로 읽어야 하고, 소수의견은 과소평가된다.

임베딩을 쓰지 않는다. 제목 글자·타임스탬프·공감 수·작성자 식별자만 쓴다.
"""

from __future__ import annotations

import email.utils
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

TAU_HOURS = 6.0          # 사건화 시간 창
SIM_THRESHOLD = 0.45     # 제목 유사도 문턱
COLLECT_CAP = 55         # 이 이상 수집됐으면 옛 수집기의 상한에 닿은 것

_BRACKET = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_NONWORD = re.compile(r"[^가-힣A-Za-z0-9 ]")
_WORD = re.compile(r"[가-힣A-Za-z0-9]{2,}")


def normalize_title(title):
    """[속보] (종합2보) 같은 머리표를 떼고 글자만 남긴다."""
    return _NONWORD.sub(" ", _BRACKET.sub(" ", title or "")).strip()


def parse_dt(value):
    """pubDate(RFC822)와 댓글 date(ISO) 둘 다 받는다."""
    if not value:
        return None
    try:
        return email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


# ------------------------------------------------- 기사 - 기사 : 사건화

def build_events(articles, tau_hours=TAU_HOURS, threshold=SIM_THRESHOLD):
    """제목이 닮고 시간이 가까운 기사끼리 묶어 사건으로 만든다.

    단일 연결이라 사슬이 생긴다 - 투표율 중계처럼 몇 분 간격으로 이어지는
    기사 275건이 한 덩어리가 된다. 기사 사이 간격의 중앙값이 3분이고 두
    시간 넘는 공백은 두 곳뿐이므로 이것은 사슬 오류가 아니라 실제로 하나의
    진행형 사건이다. 쪼개지 않고 duration_h 를 속성으로 남긴다.
    """
    arts = [a for a in articles if a.get("url")]
    for a in arts:
        a["_dt"] = parse_dt(a.get("pubDate"))
    arts = [a for a in arts if a["_dt"]]
    arts.sort(key=lambda a: a["_dt"])
    if not arts:
        return []

    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                        sublinear_tf=True).fit_transform(
        [normalize_title(a.get("title", "")) for a in arts])
    X = csr_matrix(X.multiply(1.0 / (np.sqrt(X.multiply(X).sum(axis=1)) + 1e-9)))

    ts = np.array([a["_dt"].timestamp() for a in arts]) / 3600.0
    rows, cols = [], []
    for i in range(len(arts)):
        lo = np.searchsorted(ts, ts[i] - tau_hours)
        hi = np.searchsorted(ts, ts[i] + tau_hours)
        sims = (X[i] @ X[lo:hi].T).toarray().ravel()
        for k, s in enumerate(sims):
            if lo + k != i and s >= threshold:
                rows.append(i)
                cols.append(lo + k)

    _, labels = connected_components(
        csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(arts),) * 2),
        directed=False)

    grouped = defaultdict(list)
    for i, lab in enumerate(labels):
        grouped[lab].append(i)

    events = []
    for members in grouped.values():
        members.sort(key=lambda i: ts[i])
        group = [arts[i] for i in members]
        t0, t1 = group[0]["_dt"], group[-1]["_dt"]
        events.append({
            "event_id": None,
            "title": group[0].get("title", ""),
            "t_start": t0.isoformat(),
            "t_end": t1.isoformat(),
            "duration_h": round((t1 - t0).total_seconds() / 3600.0, 2),
            "n_articles": len(group),
            "n_sources": len({a.get("source") for a in group}),
            "sources": [s for s, _ in Counter(
                a.get("source") for a in group).most_common(5)],
            "urls": [a["url"] for a in group],
            "titles": [a.get("title", "") for a in group],
        })
    events.sort(key=lambda e: e["t_start"])
    for k, e in enumerate(events):
        e["event_id"] = k
    return events


# --------------------------------------- 기사 - 댓글 (양) : 반응과 증폭

def attach_reactions(events, comments, true_counts=None):
    """사건에 반응을 붙인다.

    크기는 재계수 참값을 쓴다. 수집분은 기사당 상위 60건에서 잘려 있어서
    반응의 크기가 아니라 상한에 걸린 값이기 때문이다 - C1 에서 참값
    102,163건 중 27,965건(27.4%)만 들어와 있었고, 반응이 큰 기사일수록
    심하게 잘렸다(참값 1,345건인 기사에서 1건).
    """
    by_url = defaultdict(list)
    for c in comments:
        by_url[c.get("article_url")].append(c)
    true_counts = true_counts or {}

    for e in events:
        cs = [c for u in e["urls"] for c in by_url.get(u, [])]
        e["n_sampled"] = len(cs)

        known = [true_counts[u] for u in e["urls"] if u in true_counts]
        e["reaction"] = sum(known) if known else e["n_sampled"]
        e["reaction_is_true"] = bool(known)
        e["count_coverage"] = round(len(known) / max(1, len(e["urls"])), 2)
        e["sample_rate"] = (round(e["n_sampled"] / e["reaction"], 3)
                            if e["reaction"] else None)
        e["truncated"] = any(len(by_url.get(u, [])) >= COLLECT_CAP
                             for u in e["urls"])

        # 공감 구조 - 자발적 승인. 설문 응답보다 강한 신호다.
        likes = np.array([c.get("likes", 0) for c in cs], dtype=float)
        dislikes = np.array([c.get("dislikes", 0) for c in cs], dtype=float)
        e["likes_total"] = int(likes.sum())
        e["likes_top"] = int(likes.max()) if len(likes) else 0
        if likes.sum() > 0:
            top = np.sort(likes)[::-1][:max(1, len(likes) // 10)]
            e["approval_concentration"] = round(float(top.sum() / likes.sum()), 3)
        else:
            e["approval_concentration"] = None
        tot = likes.sum() + dislikes.sum()
        e["approval_ratio"] = round(float(likes.sum() / tot), 3) if tot else None

        # 감쇠 - 첫 기사 이후 얼마나 오래 반응이 이어졌나
        t0 = parse_dt(e["t_start"])
        lags = []
        for c in cs:
            dt = parse_dt(c.get("date"))
            if dt and t0:
                lags.append((dt - t0).total_seconds() / 3600.0)
        lags = np.array([x for x in lags if -1 <= x <= 24 * 14])
        e["median_lag_h"] = round(float(np.median(lags)), 2) if len(lags) >= 10 else None
        e["p90_lag_h"] = round(float(np.quantile(lags, 0.9)), 2) if len(lags) >= 10 else None
    return events


def fit_amplification(events):
    """기사량에서 기대되는 반응 대비 실제 반응의 초과분.

    log(반응) = a + b*log(기사 수) 를 맞추고 잔차를 본다. b > 1 이면 기사가
    늘수록 기사당 반응이 더 늘어난다 - 초선형 증폭이고, 전염병 곡선과 같은
    모양이다. 잔차가 양이면 언론이 쓴 양에 비해 사회가 더 반응한 사건이다.
    """
    use = [e for e in events if e.get("reaction", 0) > 0 and e["n_articles"] > 0]
    if len(use) < 20:
        for e in events:
            e["amplification"] = None
        return {"slope": None, "n": len(use)}

    x = np.log([e["n_articles"] for e in use])
    y = np.log([e["reaction"] for e in use])
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    for e, r in zip(use, resid):
        e["amplification"] = round(float(r), 3)
    for e in events:
        e.setdefault("amplification", None)
    return {
        "slope": round(float(slope), 3),
        "intercept": round(float(intercept), 3),
        "resid_sd": round(float(resid.std()), 3),
        "log_r": round(float(np.corrcoef(x, y)[0, 1]), 3),
        "n": len(use),
    }


# ------------------------------------- 기사 - 댓글 (질) : 의제 이탈

def measure_drift(events, comments, llm_records):
    """기사가 말한 것과 댓글이 말한 것이 얼마나 다른가.

    기사 제목의 어휘와 댓글에서 뽑힌 입장 대상 어휘를 맞춰 본다. 겹치는
    비중이 낮으면 대중이 언론의 의제를 버리고 자기 의제로 간 것이다.
    여론조사는 조사자가 의제를 정하므로 구조적으로 볼 수 없는 값이다.

    한계: 어휘 겹침으로만 재므로 같은 것을 다르게 부르면("선관위" 대
    "중앙선거관리위원장") 이탈로 잡힌다. 절대값이 아니라 사건 사이의
    순위를 믿는다.
    """
    llm_by_cid = {r["cid"]: r for r in llm_records}
    by_url = defaultdict(list)
    for c in comments:
        by_url[c.get("article_url")].append(c)

    for e in events:
        vocab = set()
        for t in e["titles"]:
            vocab |= set(_WORD.findall(_BRACKET.sub(" ", t)))

        targets, stance = Counter(), Counter()
        for u in e["urls"]:
            for c in by_url.get(u, []):
                rec = llm_by_cid.get(c.get("cid"))
                if not rec:
                    continue
                for s in rec.get("stances", []):
                    if s.get("evidence_verified") and s.get("target"):
                        targets[s["target"]] += 1
                        stance[s.get("valence")] += 1

        e["news_agenda"] = sorted(vocab, key=len, reverse=True)[:6]
        e["comment_agenda"] = [t for t, _ in targets.most_common(6)]
        n_st = sum(stance.values())
        e["stance_mix"] = ({k: round(v / n_st, 3) for k, v in stance.items()}
                           if n_st else None)

        total = sum(targets.values())
        if total < 10:
            e["drift"] = e["agenda_match"] = None
            continue
        hit = sum(v for t, v in targets.items()
                  if any(t in w or w in t for w in vocab))
        e["agenda_match"] = round(hit / total, 3)
        e["drift"] = round(1.0 - hit / total, 3)
    return events


# --------------------------- 댓글 - 댓글 : 작성자로 이은 사건 사이의 다리

def link_by_authors(events, comments, authors, min_shared=2, max_span=60):
    """사건과 사건을 작성자로 잇는다.

    사건 A 에 댓글을 단 사람들이 사건 B 에도 나타났다면 엣지를 놓는다.
    굵기는 공유한 사람 수다. 같은 사람들이 사건을 따라 옮겨 다닌 흔적 -
    이것이 이 프로젝트가 말하는 "전파"다. 여론조사는 한 사람에게 한 번
    묻고 끝나므로 이 궤적을 볼 수 없다.

    주의 둘. 작성자 식별자는 마스킹돼 앞 네 글자만 남는다("heal****") -
    서로 다른 사람이 같은 값을 가질 수 있으므로 동일인을 단정하지 않고
    "겹침의 정도"로 읽는다. 그리고 표본이 공감 상위 쪽으로 쏠려 있으므로
    여기 보이는 사람들은 "눈에 띈 댓글을 쓴 사람"에 가깝다.
    """
    cid_author = {}
    for r in authors:
        key = (r.get("author_masked_id") or "").strip()
        if key:
            cid_author[r["cid"]] = key

    by_url = defaultdict(list)
    for c in comments:
        by_url[c.get("article_url")].append(c)

    ev_authors = {}
    for e in events:
        s = {cid_author[c["cid"]] for u in e["urls"] for c in by_url.get(u, [])
             if c.get("cid") in cid_author}
        ev_authors[e["event_id"]] = s
        e["n_authors"] = len(s)

    author_events = defaultdict(set)
    for eid, s in ev_authors.items():
        for a in s:
            author_events[a].add(eid)

    spans = [len(v) for v in author_events.values()]
    pair = Counter()
    for a, eids in author_events.items():
        if not (2 <= len(eids) <= max_span):   # 전방위 상주자는 신호가 아니다
            continue
        eids = sorted(eids)
        for i in range(len(eids)):
            for j in range(i + 1, len(eids)):
                pair[(eids[i], eids[j])] += 1

    links = []
    for (a, b), w in pair.items():
        if w < min_shared:
            continue
        na, nb = len(ev_authors[a]), len(ev_authors[b])
        if na and nb:
            links.append({"source": a, "target": b, "shared": w,
                          "jaccard": round(w / (na + nb - w), 4)})
    links.sort(key=lambda d: -d["shared"])

    stats = {
        "n_authors": len(author_events),
        "n_multi_event": int(sum(1 for v in spans if v > 1)),
        "max_span": int(max(spans)) if spans else 0,
        "n_links": len(links),
    }
    return links, stats


# ------------------------------------------------------------------ 진입점

def load_true_counts(path):
    counts = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" not in r and r.get("url"):
                    counts[r["url"]] = r.get("total", 0)
    except FileNotFoundError:
        pass
    return counts


def build(data_path, llm_path=None, authors_path=None, recount_path=None,
          comments_path=None, tau_hours=TAU_HOURS, threshold=SIM_THRESHOLD):
    """기사는 cache 원본에서, 댓글은 export 에서 읽는다.

    두 파일의 댓글 수가 다르다 - cache 원본 27,965건, export 23,118건. export
    는 중복을 지운 판이고 cid 가 붙어 있으며, llm/authors 파일이 그 cid 로
    맞춰져 있다. 그래서 순번으로 cid 를 붙이면 라벨이 엉뚱한 댓글에 붙는다.
    입장·작성자를 쓸 때는 반드시 comments_path 로 export 를 넘긴다.
    """
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    articles = data["articles"]

    if comments_path:
        with open(comments_path, encoding="utf-8") as f:
            comments = json.load(f)
    else:
        comments = data["comments"]
        if comments and "cid" not in comments[0]:
            for i, c in enumerate(comments):
                c["cid"] = i

    llm = json.load(open(llm_path, encoding="utf-8")) if llm_path else []
    authors = json.load(open(authors_path, encoding="utf-8")) if authors_path else []
    true_counts = load_true_counts(recount_path) if recount_path else {}

    events = build_events(articles, tau_hours, threshold)
    attach_reactions(events, comments, true_counts)
    fit = fit_amplification(events)
    if llm:
        measure_drift(events, comments, llm)
    links, astats = link_by_authors(events, comments, authors) if authors else ([], {})

    return {
        "keyword": data.get("keyword"),
        "n_articles": len(articles),
        "n_comments_sampled": len(comments),
        "n_comments_true": sum(true_counts.values()) or None,
        "true_count_coverage": round(len(true_counts) / max(1, len(articles)), 3),
        "n_events": len(events),
        "amplification_fit": fit,
        "author_stats": astats,
        "events": events,
        "author_links": links,
    }
