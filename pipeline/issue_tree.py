# -*- coding: utf-8 -*-
"""
쟁점 트리 - 쟁점 수 k 를 손으로 고르지 않고, 기사 떠난 방향을 Ward 로 나누며 갈라짐마다 '진짜인가'를 검정해 남긴다.
issues.py 의 k-평균(k = 5~8 · 특검 10 · 부캉이 8 손으로)을 대신한다 (10/26 결정). 시험: experiments/issues/tree_prune.py · tree_check.py

    단위   기사가 아니라 **사건** - 같은 사건 받아쓰기(제목 글자 n-gram + 6시간 안, events.py 와 같은 규칙)를 하나로.
           투표율 속보가 '오전 9시 · 오후 3시 · 첫날 · 최종'으로 잘게 갈라지던 것을 막는다. 사건 벡터 = 기사 떠난 방향 평균, 크기 = 기사 수
    노드   그 노드 사건들만으로 Ward 를 다시 걸어 k = 2 ~ KMAX 갈래
           잔가지   둘로 잘라 한쪽이 MIN 기사 밑이면 떼어 두고 나머지로 (세 번까지)
           안정     사건 80% 표본 B 번, 갈래끼리 짝 맞춰 (헝가리안) Jaccard 평균 >= STAB      (Hennig 2007: 0.75 이상 '안정')
           무리     실루엣(cos) > 같은 공분산 가우스 가짜 F 개의 실루엣 최댓값              (가짜 = 무리 없는 같은 퍼짐)
           크기     갈래마다 기사 MIN 이상 · 사건 3 이상
           넘는 k 가 여럿이면 실루엣이 가짜를 가장 크게 넘는 것. 넘는 k 가 없으면 잎 - 크기 탓이 아니면 '갈래 없음' (안에 뚜렷한 경계가 없는 덩어리)
    맨 위 층 (화면 부채꼴 = 쟁점) = 잎 전부 (TOP 0, 10/26 - 개수를 손으로 정하지 않는다). 둘레 차례 = 트리 차례 (닮은 갈래가 이웃)

    갈래마다 stab = 부모를 80% 표본으로 다시 잘랐을 때 이 갈래와 짝지은 Jaccard 평균 - 판정(issue_audit)이 k-평균 되묶기 대신 쓴다 (10/26)
    장부 D19 (검정 문턱) · D20 (맨 위 층 수) - docs/pipeline_gates.md. 문턱을 바꿔도 남는 가지인지는 sensitivity() 로 잰다.
"""
import os
from collections import Counter

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score

P = dict(MIN=int(os.getenv("TREE_MIN", 15)), STAB=float(os.getenv("TREE_STAB", 0.75)), B=int(os.getenv("TREE_B", 6)),
         F=int(os.getenv("TREE_F", 6)), KMAX=int(os.getenv("TREE_KMAX", 5)), TOP=int(os.getenv("TREE_TOP", 0)),
         NULL=float(os.getenv("TREE_NULL", 1.0)))      # 가짜 실루엣의 몇 분위를 넘어야 하나 - 1.0 = 최댓값 (가짜 6개면 대략 p < 1/7), 0.95 = 95% (가짜 20개 이상일 때)
unit = lambda V: V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def event_units(titles, hours):
    """events.build_events 와 같은 규칙 (제목 글자 2~4-gram cos >= SIM_THRESHOLD, TAU_HOURS 안, 단일 연결) -> 기사마다 사건 번호"""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer
    from events import normalize_title, TAU_HOURS, SIM_THRESHOLD
    n = len(titles); h = np.array([x if x is not None else -1e9 for x in hours], float); order = np.argsort(h); hs = h[order]
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True).fit_transform([normalize_title(t) for t in titles])
    X = csr_matrix(X.multiply(1.0 / (np.sqrt(X.multiply(X).sum(axis=1)) + 1e-9))).tocsr()
    rows, cols = [], []
    for a, i in enumerate(order):
        if h[i] < -1e8: continue
        lo, hi = np.searchsorted(hs, hs[a] - TAU_HOURS), np.searchsorted(hs, hs[a] + TAU_HOURS)
        js = order[lo:hi]; s = (X[i] @ X[js].T).toarray().ravel()
        for j, v in zip(js, s):
            if j != i and v >= SIM_THRESHOLD: rows.append(i); cols.append(j)
    return connected_components(csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)[1]


def _cut(V, k): return fcluster(linkage(V, "ward"), k, "maxclust") - 1


def _fake(V, seed):
    mu = V.mean(0); _, S, Vt = np.linalg.svd(V - mu, full_matrices=False)
    r = np.random.default_rng(seed).standard_normal((len(V), len(S)))
    return unit(mu + (r * S / np.sqrt(max(len(V) - 1, 1))) @ Vt)


def _test(V, w, idx, rng, p):
    """idx = 노드 사건 번호, w = 사건마다 기사 수 -> (갈래들 | None, 잔가지 사건, 점수)"""
    rest, twig = np.array(idx), []
    for _ in range(3):
        if w[rest].sum() < 2 * p["MIN"] or len(rest) < 6: return None, twig, {"why": "작음"}
        lb = _cut(V[rest], 2); s0, s1 = w[rest][lb == 0].sum(), w[rest][lb == 1].sum()
        if min(s0, s1) >= p["MIN"] and min((lb == 0).sum(), (lb == 1).sum()) >= 3: break
        small = 0 if s0 < s1 else 1; twig += rest[lb == small].tolist(); rest = rest[lb != small]
    else:
        return None, twig, {"why": "잔가지만"}
    best, tried = None, []
    for k in range(2, p["KMAX"] + 1):
        if len(rest) < 3 * k: break
        lb = _cut(V[rest], k)
        if min(w[rest][lb == c].sum() for c in range(k)) < p["MIN"] or np.bincount(lb, minlength=k).min() < 3: tried.append({"k": k, "why": "작음"}); continue
        full = [set(rest[lb == c]) for c in range(k)]; js, je = [], []
        for _ in range(p["B"]):
            sub = rng.choice(rest, int(.8 * len(rest)), replace=False); ss = set(sub); l2 = _cut(V[sub], k); S2 = [set(sub[l2 == c]) for c in range(k)]
            J = np.array([[len((f & ss) & t) / max(len((f & ss) | t), 1) for t in S2] for f in full])
            r_, c_ = linear_sum_assignment(-J); js.append(J[r_, c_].mean()); je.append(J[r_, c_])      # r_ = 0 .. k-1 차례 - 갈래마다 값
        stab = float(np.mean(js)); each = np.mean(je, 0).round(3).tolist(); sil = float(silhouette_score(V[rest], lb, metric="cosine"))
        fk = float(np.quantile([silhouette_score(Fv, _cut(Fv, k), metric="cosine") for Fv in (_fake(V[rest], 100 + f) for f in range(p["F"]))], p["NULL"]))
        sc = {"k": k, "stab": round(stab, 3), "each": each, "sil": round(sil, 4), "fake": round(fk, 4)}; tried.append(sc)
        if stab >= p["STAB"] and sil > fk and (best is None or sil - fk > best[1]["sil"] - best[1]["fake"]): best = (lb, sc)
    if best is None: return None, twig, {"why": "넘는 k 없음", "tried": tried}
    lb, sc = best; sc = dict(sc, tried=[dict(t) for t in tried])      # 고른 것이 tried 안에도 있다 - 복사해야 순환 참조가 안 생긴다
    return [rest[lb == c].tolist() for c in range(sc["k"])], twig, sc


def build(U, titles, hours, p=None, seed=0):
    """U = 기사 떠난 방향 (단위), titles · hours = 기사 제목 · 시각
    -> {"nodes": [...], "leaf": 기사마다 잎 노드 번호, "top": 맨 위 층 노드 번호들 (둘레 차례), "g": 기사마다 맨 위 층 차례 번호, "unit": 기사마다 사건 번호}"""
    p = dict(P, **(p or {})); rng = np.random.default_rng(seed)
    ev = event_units(titles, hours); ne = ev.max() + 1
    w = np.bincount(ev, minlength=ne); V = unit(np.array([U[ev == e].mean(0) for e in range(ne)]))
    nodes = []

    def rec(idx, depth, parent):
        me = len(nodes); nodes.append({"id": me, "parent": parent, "depth": depth, "units": list(idx)})
        kids, twig, sc = _test(V, w, idx, rng, p)
        nodes[me].update(n=int(w[idx].sum()), score=sc, twig=[int(t) for t in twig])
        if kids is None:
            nodes[me]["leaf"] = True; nodes[me]["nosplit"] = sc.get("why") == "넘는 k 없음"; return
        nodes[me]["kids"] = []
        for j, kd in enumerate(kids):
            nodes[me]["kids"].append(len(nodes)); rec(kd, depth + 1, me); nodes[nodes[me]["kids"][-1]]["stab"] = sc["each"][j]      # 이 갈래가 다시 자를 때 얼마나 그대로 나오나 (판정이 쓴다)
        # 잔가지 사건은 가장 가까운 갈래로 붙인다 (기사를 버리지 않는다)
        if twig:
            C = unit(np.array([V[nodes[c]["units"]].mean(0) for c in nodes[me]["kids"]]))
            for t in twig:
                c = nodes[me]["kids"][int(np.argmax(C @ V[t]))]; _attach(nodes, c, t, V)

    rec(list(range(ne)), 0, None)
    for nd in nodes: nd["n"] = int(w[nd["units"]].sum())
    leaf_of_unit = np.zeros(ne, int)
    for nd in nodes:
        if nd.get("leaf"):
            for u in nd["units"]: leaf_of_unit[u] = nd["id"]
    top = frontier(nodes, p["TOP"]); top_of_unit = np.zeros(ne, int)
    for j, t in enumerate(top):
        for u in nodes[t]["units"]: top_of_unit[u] = j
    return {"nodes": nodes, "leaf": leaf_of_unit[ev], "top": top, "g": top_of_unit[ev], "unit": ev, "params": p, "n_units": int(ne)}


def _attach(nodes, c, t, V):
    """잔가지 사건 t 를 노드 c 와 그 아래 가장 가까운 잎까지 붙인다"""
    while True:
        nodes[c]["units"].append(t)
        if nodes[c].get("leaf"): return
        ks = nodes[c]["kids"]; C = unit(np.array([V[nodes[k]["units"]].mean(0) for k in ks])); c = ks[int(np.argmax(C @ V[t]))]


def frontier(nodes, cap):
    """맨 위 층 - cap 0 (기본, 10/26) = 잎 전부 (쟁점 수는 검정 D19 만 정한다). 차례는 트리 차례 (형제끼리 붙어 있다)
    cap > 0 = 예전 방식 - 뿌리에서 큰 갈래부터 펼쳐 cap 개를 넘기 직전까지"""
    if cap <= 0:
        out = []
        def walk(i):
            if nodes[i].get("leaf"): out.append(i)
            else:
                for c in nodes[i]["kids"]: walk(c)
        walk(0); return out
    F = [0]
    while True:
        cand = sorted([x for x in F if not nodes[x].get("leaf")], key=lambda x: -nodes[x]["n"])
        if not cand or len(F) - 1 + len(nodes[cand[0]]["kids"]) > cap: return F
        x = cand[0]; i = F.index(x); F = F[:i] + nodes[x]["kids"] + F[i + 1:]


def describe(tree, A, nouns, kw, k=4):
    """노드마다 유독 많은 제목 말 k 개 (c-TF-IDF) - 잎 · 중간 노드 이름 (LLM 없이)"""
    ev = tree["unit"]; tw = [set(w for w in nouns(a["ti"]) if w not in kw) for a in A]; df = Counter(w for t in tw for w in t); n = len(A)
    for nd in tree["nodes"]:
        us = set(nd["units"]); idx = [i for i in range(n) if ev[i] in us]; c = Counter(w for i in idx for w in tw[i])
        nd["words"] = [w for w, m in sorted(c.items(), key=lambda x: -x[1] * np.log(n / (1 + df[x[0]]))) if m >= 2][:k]
        nd["n_articles"] = len(idx)
    return tree


WIN = dict(W=float(os.getenv("TREE_WIN", 48)), S=float(os.getenv("TREE_STEP", 24)))      # D27 창 너비 · 이동 (시간). D28 매끄럽게 하지 않음 - 창마다 따로 자른다


def over_time(U, hours, tree, p=None, win=None, seed=0):
    """창마다 전체 트리를 어디서 자르나 (TextFlow · RoseRiver 의 tree cut, docs/dynamic_topics_design.md).
    tree = build 결과 또는 캐시 (nodes 의 parent · kids, 기사마다 leaf · unit). 노드 · 이름은 전체 그대로, 창은 자를 자리만 고른다.
    노드마다 그 창 기사만으로 전체 갈래를 다시 본다 (D19 검정을 고정 갈래에 맞춘 것):
           크기     갈래마다 그 창 기사 MIN 이상 · 사건 3 이상인 갈래가 둘 이상 (못 넘으면 '작음' = 가를 수 없었다)
           무리     전체 갈래 표시의 실루엣(cos) > 가짜 실루엣 (가짜는 Ward 로 가장 좋게 자른 것 - 진짜 쪽에 불리한 비교)
                    못 넘으면 '갈래 없음' = 이 창에선 한 덩어리
           다시 찾기 (판정에 안 씀, 기록만) 그 창 사건만으로 Ward k = 갈래 수 → 전체 갈래와 짝 맞춘 Jaccard. 낮으면 그 창의 가장 큰 갈림이
                    전체 갈래와 다르다 (11/03 특검: 뿌리 실루엣 0.16 ~ 0.20 > 가짜 0.10 ~ 0.16 인데 Jaccard 0.35 ~ 0.53 - 이걸 문턱으로 쓰면
                    큰 창일수록 한 덩어리로 깜빡였다). 창마다 따로 묶어 보는 확인 (설계안 6) 의 단서
    자른 자리 = 뿌리에서 열린 노드만 내려간다. 열린 노드 아래 작은 갈래는 그대로 한 칸 (더 가르지 않음)
    -> {"W", "S", "win": [{"t0", "t1", "n", "cut": [노드], "cnt": [기사 수], "why": {노드: 까닭}, "again": {노드: Jaccard}, "ev": [[사건, 노드들]]}]}"""
    p = dict(P, **(p or {})); win = dict(WIN, **(win or {}))
    N = tree["nodes"]; leaf = np.asarray(tree["leaf"]); ev = np.asarray(tree["unit"])
    h = np.array([x if x is not None else np.nan for x in hours], float)
    # 기사마다 각 노드 안인가 - 잎에서 뿌리까지
    up = {}
    for nd in N:
        if nd.get("leaf") or not nd.get("kids"):
            x, path = nd["id"], []
            while x is not None: path.append(x); x = N[x]["parent"]
            up[nd["id"]] = path
    anc = [set(up.get(int(l), [int(l)])) for l in leaf]
    span = float(np.nanmax(h)) if np.isfinite(h).any() else 0.0
    starts = [0.0]
    while starts[-1] + win["W"] < span: starts.append(starts[-1] + win["S"])
    out = []
    for t0 in starts:
        t1 = t0 + win["W"]; inw = np.where((h >= t0) & (h < t1))[0]
        cut, why, again = [], {}, {}

        def kid_of(i, nid):
            for c in N[nid]["kids"]:
                if c in anc[i]: return c

        def walk(nid, arts):
            nd = N[nid]
            if nd.get("leaf") or not nd.get("kids"): cut.append(nid); return
            by = {}
            for i in arts: by.setdefault(kid_of(i, nid), []).append(i)
            big = [c for c in nd["kids"] if len(by.get(c, [])) >= p["MIN"] and len(set(ev[by[c]])) >= 3]
            if len(big) < 2: why[nid] = "작음"; cut.append(nid); return
            # 사건 단위 벡터 (그 창 기사만) · 갈래 표시
            sub = [i for c in big for i in by[c]]; us = sorted(set(ev[sub]))
            V = unit(np.array([U[[i for i in sub if ev[i] == u]].mean(0) for u in us]))
            lab = np.array([big.index(kid_of(next(i for i in sub if ev[i] == u), nid)) for u in us])
            k = len(big); lb = _cut(V, k)
            J = np.array([[((lab == a) & (lb == b)).sum() / max(((lab == a) | (lb == b)).sum(), 1) for b in range(k)] for a in range(k)])
            r_, c_ = linear_sum_assignment(-J); again[str(nid)] = round(float(J[r_, c_].mean()), 2)
            sil = float(silhouette_score(V, lab, metric="cosine")) if len(us) > k else -1.0
            fk = float(np.quantile([silhouette_score(Fv, _cut(Fv, k), metric="cosine") for Fv in (_fake(V, 100 + f) for f in range(p["F"]))], p["NULL"]))
            if sil <= fk: why[nid] = "갈래 없음"; cut.append(nid); return
            for c in nd["kids"]:
                if c in big: walk(c, by[c])
                elif by.get(c): cut.append(c)          # 열린 노드 아래 작은 갈래 - 한 칸으로
        walk(N[0]["id"] if N[0]["parent"] is None else next(x["id"] for x in N if x["parent"] is None), inw.tolist())
        cnt = [sum(1 for i in inw if c in anc[i]) for c in cut]
        out.append({"t0": t0, "t1": t1, "n": int(len(inw)), "cut": cut, "cnt": cnt, "why": {str(k): v for k, v in why.items()}, "again": again})
    # 사건 이름 - 이웃 창의 자른 자리를 견준다
    def under(a, b):                       # a 가 b 아래 (b 자신 포함)
        while a is not None:
            if a == b: return True
            a = N[a]["parent"]
        return False
    for j, w in enumerate(out):
        evs = []
        if j:
            pv = [c for c, n in zip(out[j - 1]["cut"], out[j - 1]["cnt"]) if n]; cur = [c for c, n in zip(w["cut"], w["cnt"]) if n]
            for c in cur:
                if c in pv: continue
                a = [x for x in pv if under(c, x) and x != c]; d = [x for x in pv if under(x, c) and x != c]
                # 앞 창이 기사가 적어 못 가른 것 (작음) 이면 '다시 보임', 이 창이 적어 못 가르면 '못 가름' - 진짜 갈라짐 · 합쳐짐과 가른다
                if a: evs.append(["다시 보임" if out[j - 1]["why"].get(str(a[0])) == "작음" else "갈라짐", a[0], c])
                elif d: evs.append(["못 가름" if w["why"].get(str(c)) == "작음" else "합쳐짐", c] + d)
                else: evs.append(["생김", c])
            for x in pv:
                if not any(under(c, x) or under(x, c) for c in cur): evs.append(["사라짐", x])
            # 같은 갈라짐을 갈래마다 적지 않는다
            seen, ev2 = set(), []
            for e in evs:
                if e[0] in ("갈라짐", "다시 보임"):
                    if e[1] in seen: ev2[[x[1] if x[0] in ("갈라짐", "다시 보임") else None for x in ev2].index(e[1])].append(e[2]); continue
                    seen.add(e[1])
                ev2.append(e)
            evs = ev2
        w["ev"] = evs
    return {"W": win["W"], "S": win["S"], "win": out}


def compact(tree):
    """화면 · 캐시용 - 사건 목록을 빼고 줄인다"""
    return {"nodes": [{k: v for k, v in nd.items() if k not in ("units",)} | {"n_units": len(nd["units"])} for nd in tree["nodes"]],
            "top": tree["top"], "params": tree["params"], "n_units": tree["n_units"]}
