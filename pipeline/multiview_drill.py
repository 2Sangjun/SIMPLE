# -*- coding: utf-8 -*-
"""Multi-View 열어보기 (12/03): 이슈 · 시각 창 하나에 든 기사 · 댓글 원문을 돌려줌. 읽기만 함 (수집 · LLM 없음).
화면 (multiview_ui.py) 의 /drill?i=<이슈 키>&a=<창 시작 ISO>&b=<창 끝 ISO>&kind=art|com&sort=react|time|rand&n=30&tg=<지지도 대상>
기사 = 이슈 소속 (제목에 사건 낱말, issue_keywords.members main) 중 기사 시각이 창 안인 것. 댓글 = 소속 기사의 1 단 댓글 (지워지지 않음) 중 작성 시각이 창 안인 것.
창은 시간 줄 점과 같은 규칙 (기사 줄 = 기사 시각, 댓글 줄 = 댓글 작성 시각). 같은 URL 은 처음 본 주제 것만 (multiview_issue_time 과 같음).
표시 라벨 (사전 근사) = 지지도 · 보편성 줄 값이 어떤 댓글에서 나왔는지 그대로 보이게: 사회 전체 말 (LX.ALL_RE) · 대상 언급 방향 (LX.direction)."""
import json, os, sys, random, threading
from datetime import datetime
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from email.utils import parsedate_to_datetime

_LK = threading.Lock(); _C = {}   # 이슈 묶음 이름 -> {"A": url -> 기사, "M": 이슈 -> url 목록, "C": 이슈 -> 댓글 목록}


def _ms(iso):
    return int(datetime.fromisoformat(iso[:19]).timestamp() * 1000)   # 이 컴퓨터 시각 (화면 · 시간 줄과 같은 읽기)


def _naive(s):
    return datetime.fromisoformat(s[:19])


def _load(name):
    with _LK:
        return _load0(name)


def _load0(name):
    if name in _C:
        return _C[name]
    os.chdir(ROOT)   # issue_keywords · topics 가 상대 경로로 읽음
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    F = members("main"); src = [x for x in SRC_ALL if x[0][:2] == name][0]; ts = src[1]; tp = topics.load()
    A = {}; base = {}
    for T in ts:   # 기사: 제목 · 언론사 · 시각 · 주소 (같은 URL 은 처음 본 주제)
        if T == "지방선거":
            L = [(b["url"], b["title"], b.get("source"), b["pubDate"]) for b in json.load(open("cache/지방_선거/all_now_naver/data.json", encoding="utf-8"))["articles"]]
        else:
            L = [(b["url"], b["title"], b.get("source"), b["pubDate"]) for b in json.load(open(f"{tp[T]['d']}/bodies.json", encoding="utf-8"))]
        for u, ti, s, pd in L:
            k = u.split("?")[0]
            if k in A: continue
            A[k] = dict(u=k, ti=" ".join((ti or "").split()), s=s or "", t=parsedate_to_datetime(pd).replace(tzinfo=None))
    cm = {}   # url -> 댓글 목록
    for T in ts:
        for x in rows(f"{tp[T]['d']}/full_comments.jsonl"):
            k = (x.get("u") or "").split("?")[0]
            if k in cm: continue
            cm[k] = [dict(t=_naive(c["date"]), l=int(c.get("likes") or 0), d=int(c.get("dislikes") or 0), x=" ".join(c["text"].split()), r=int(c.get("reply_count") or 0))
                     for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c) and c.get("date")]
    for k, a in A.items():
        a["nc"] = len(cm.get(k, []))
    _C[name] = dict(A=A, M={i: [u for u in v if u in A] for i, v in F[src[0]].items()}, CM=cm)
    return _C[name]


def issue_parts(key):
    pre, _, iss = key.partition(" · ")
    return pre, iss


def drill(key, a, b, kind="art", sort="react", n=30, tg=None, sg=None):
    """sort 에 '값에 기여한 글' 순이 있음 (12/03): wc = 기사 (창 안 댓글이 많이 달린 순, 댓글 흐름) · dir = 댓글 (창 전체 방향 sg=+1/-1 쪽으로 반응 차가 큰 순, 갈등 공감 방향) ·
    all = 사회 전체 말이 든 댓글 (반응 많은 순, 보편성 전체 말) · dirs = 대상 언급 중 긍정 · 부정 말이 든 댓글 (반응 많은 순, 지지도)."""
    import lexicon_approx as LX
    pre, iss = issue_parts(key); S = _load(pre); urls = S["M"].get(iss)
    if urls is None:
        return {"error": "이슈 없음: " + key}
    t0, t1 = _naive(a), _naive(b); n = max(1, min(int(n), 100)); out = {"kind": kind, "a": a, "b": b, "issue": key}
    if kind == "art":
        if sort == "wc":   # 댓글 줄: 창 안에 달린 댓글이 많은 기사 순 (기사 시각은 창 밖이어도 됨)
            L = []
            for u in urls:
                w = sum(1 for c in S["CM"].get(u, []) if t0 <= c["t"] < t1)
                if w: L.append(dict(S["A"][u], w=w))
            L.sort(key=lambda x: (-x["w"], x["t"])); out["total"] = len(L); out["n_com"] = sum(x["w"] for x in L)
            out["items"] = [dict(u=x["u"], ti=x["ti"], s=x["s"], t=x["t"].strftime("%Y-%m-%dT%H:%M"), nc=x["w"]) for x in L[:n]]
            return out
        L = [S["A"][u] for u in urls if t0 <= S["A"][u]["t"] < t1]
        L.sort(key=lambda x: (-x["nc"], x["t"]) if sort == "react" else x["t"])
        if sort == "rand": random.Random(7).shuffle(L)
        out["total"] = len(L); out["n_com"] = sum(x["nc"] for x in L)
        out["items"] = [dict(u=x["u"], ti=x["ti"], s=x["s"], t=x["t"].strftime("%Y-%m-%dT%H:%M"), nc=x["nc"]) for x in L[:n]]
        return out
    ids = set(urls); L = []
    for u in urls:
        ar = S["A"][u]
        for c in S["CM"].get(u, []):
            if t0 <= c["t"] < t1:
                L.append((c, ar))
    ws = [tg] + LX.ALIAS.get(tg, []) if tg else None
    if ws:   # 지지도 줄: 그 대상을 언급한 댓글만 (값이 센 것과 같은 고르기)
        L = [(c, ar) for c, ar in L if any(w in c["x"] for w in ws)]
    if sort in ("lose", "win"):   # 갈등 줄: 비공감이 이긴 댓글 (갈등 한 표가 센 것) 대 공감이 이긴 댓글. 반응 1 이상만
        L = [(c, ar) for c, ar in L if c["l"] + c["d"] >= 1 and ((c["d"] > c["l"]) == (sort == "lose"))]
        L.sort(key=lambda p: (-(p[0]["l"] + p[0]["d"]), p[0]["t"]))
    elif sort == "dir":   # 공감 방향 줄: 창 전체가 공감 쪽 (+1) 이면 공감이 이긴 댓글, 비공감 쪽 (-1) 이면 비공감이 이긴 댓글 중 반응 차가 큰 순
        s = -1 if sg in ("-1", "-") else 1
        L = [(c, ar) for c, ar in L if s * (c["l"] - c["d"]) > 0]; L.sort(key=lambda p: (-abs(p[0]["l"] - p[0]["d"]), p[0]["t"]))
    elif sort == "all":
        L = [(c, ar) for c, ar in L if LX.ALL_RE.search(c["x"])]; L.sort(key=lambda p: (-(p[0]["l"] + p[0]["d"]), p[0]["t"]))
    elif sort == "dirs":
        L = [(c, ar) for c, ar in L if LX.direction(c["x"]) != "0"]; L.sort(key=lambda p: (-(p[0]["l"] + p[0]["d"]), p[0]["t"]))
    elif sort == "react": L.sort(key=lambda p: (-(p[0]["l"] + p[0]["d"]), p[0]["t"]))
    elif sort == "time": L.sort(key=lambda p: p[0]["t"])
    else: random.Random(7).shuffle(L)   # 고정 씨앗 = 같은 창은 늘 같은 20 개 (고른 것이 아님을 보이기 위한 무작위)
    out["total"] = len(L); out["n_react"] = sum(1 for c, _ in L if c["l"] + c["d"] >= 1)
    out["items"] = [dict(x=c["x"][:600], l=c["l"], d=c["d"], r=c["r"], t=c["t"].strftime("%Y-%m-%dT%H:%M"), at=ar["ti"], au=ar["u"], all=bool(LX.ALL_RE.search(c["x"])),
                         dir=(LX.direction(c["x"]) if ws else None)) for c, ar in L[:n]]
    return out


_EC = {}   # 이슈 묶음 이름 -> (임베딩 D, row)


def _emb(name):
    with _LK:
        if name not in _EC:
            os.chdir(ROOT)
            import multiview_issue as MI
            src = [x for x in MI.SRC_ALL if x[0][:2] == name][0]; D, row, _ = MI.combine(src[1]); _EC[name] = (D, row)
        return _EC[name]


def shape(key, mode="topics"):
    """이슈 전체 값 (파급력 주제 수 · 복잡도 쌍거리) 이 어떤 기사들에서 나왔는지. 읽기만 (저장된 임베딩으로 같은 군집 · 거리를 다시 셈).
    topics = 기사 24건 한 번 뽑아 (고정 씨앗) 평균 연결 군집 (코사인 거리 0.3) 으로 묶은 덩어리, 크기순, 덩어리마다 중심에 가까운 기사 3건.
    pairs = 이슈 기사 쌍 중 가장 가까운 · 중간 · 가장 먼 쌍 (1 - cos) 각 5쌍."""
    import numpy as np
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import pdist
    pre, iss = issue_parts(key); S = _load(pre); D, row = _emb(pre); urls = [u for u in S["M"].get(iss, []) if u in row]
    if not urls:
        return {"error": "이슈 없음: " + key}
    X = np.asarray(D["X"])[[row[u] for u in urls]]; X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    ti = lambda j: dict(ti=S["A"][urls[j]]["ti"], s=S["A"][urls[j]]["s"], u=urls[j], t=S["A"][urls[j]]["t"].strftime("%Y-%m-%d"))
    out = {"kind": mode, "issue": key, "n": len(urls)}
    if mode == "pairs":
        n = len(urls)
        if n < 2: return {"error": "기사가 모자람"}
        sel = np.arange(n) if n <= 1500 else np.random.default_rng(7).choice(n, 1500, replace=False)   # 쌍 수 폭발 막기 (고정 씨앗)
        Y = X[sel]; d = 1 - Y @ Y.T; iu = np.triu_indices(len(sel), 1); v = d[iu]; o = np.argsort(v)
        pick = lambda ks: [dict(d=round(float(v[k]), 3), a=ti(int(sel[iu[0][k]])), b=ti(int(sel[iu[1][k]]))) for k in ks]
        m = len(o) // 2
        same = np.array([S["A"][urls[int(sel[iu[0][k]])]]["ti"] == S["A"][urls[int(sel[iu[1][k]])]]["ti"] for k in o[:2000]])   # 가까운 쪽만 봄 (제목 같은 중복은 보여 주기에서만 건너뜀, 평균 값은 그대로 - 12/03 결정)
        near = [k for k, s in zip(o[:2000], same) if not s][:5]
        out.update(mean=round(float(v.mean()), 3), n_used=int(len(sel)), near=pick(near), mid=pick(o[m - 2:m + 3]), far=pick(o[-5:][::-1]), n_same_title_near=int(same.sum()))
        return out
    k = 24
    if len(urls) < k: return {"error": "기사가 24건 미만이라 값을 못 냄"}
    idx = np.random.default_rng(140).choice(len(urls), k, replace=False); Y = X[idx]
    lab = fcluster(linkage(np.nan_to_num(pdist(Y, "cosine"), nan=1.0), "average"), 0.3, "distance"); cl = []
    for g in sorted(set(lab), key=lambda g: -(lab == g).sum()):
        mem = idx[lab == g]; c = X[mem].mean(0); r = np.argsort(-(X[mem] @ c))[:3]
        cl.append(dict(size=int((lab == g).sum()), items=[ti(int(mem[j])) for j in r]))
    p = np.array([c["size"] for c in cl], float) / k
    out.update(k=k, eff=round(float(np.exp(-(p * np.log(p)).sum())), 2), clusters=cl)
    return out


if __name__ == "__main__":
    k = sys.argv[1] if len(sys.argv) > 1 else "특검 · 부캉이"
    r = drill(k, sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "art")
    print(json.dumps(r, ensure_ascii=False)[:1500])
