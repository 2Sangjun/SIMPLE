# -*- coding: utf-8 -*-
"""요구 유형 자동 추출 (12/07 개발자 요청: 낱말 사전 7 유형이 정치에 치우쳐 → 이슈마다 TF-IDF 로 요구 내용을 찾는다).
 - 요구 댓글 = 요구 문형 (emotion_cats.DEMAND_CUES) 이 든 문장이 하나라도 있는 댓글 (demand_free.clauses). 유형 낱말 사전은 안 씀.
 - IDF = 전체 이슈의 요구 절로 한 번 학습 (이슈 하나에서만 흔한 말이 높게 나오도록).
 - 이슈마다 요구 댓글을 (행위, 대상) 낱말 TF-IDF (12/07: 문형 바로 앞 낱말 = 행위 ×2, 그 앞 낱말 = 대상 ×1. kiwipiepy 형태소, 용언은 원형, 한 글자 · 빈 동사 제외) → KMeans, 묶음 수 k = 3..8 중 실루엣 최대 (요구 댓글이 K_MIN_N 미만이면 묶지 않고 하나).
 - 묶음 이름 = 중심의 상위 행위 낱말 (주제 낱말 '내란' 같은 것이 이름에 안 오도록 대상은 이름에서 뺌) (겹치는 조각은 건너뜀). 사람이 이름을 안 짓는다.
 고정값 (승인 필요, 초안): 낱말 TF-IDF · min_df 5 · 품사 NNG NNP VV VA XR · 빈 동사 목록, k 범위 3~8, 실루엣 표본 2000, random_state 1206, 이름 낱말 3 개, K_MIN_N 40.
 호출: multiview_issue_trend.py 가 fit_global() 한 번 + assign(V, 이슈 댓글 글) 이슈마다.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from demand_lex import SPLIT, CUE_RE

K_RANGE = range(3, 9); K_MIN_N = 40; NAME_N = 3; SEED = 1206
KEEP = {"NNG", "NNP", "VV", "VA", "XR"}
EMPTY = {"하다", "되다", "있다", "없다", "않다", "같다", "이렇다", "그렇다", "말다", "주다", "만들다", "아니다", "이다", "싶다", "보다", "나다", "때문"}   # 뜻이 비어 이름 · 묶음에 도움 안 되는 용언 (초안)
_KIWI = None


def toks(text):
    """낱말 목록: 명사 · 어근은 그대로 (2 글자 이상), 동사 · 형용사는 원형 (+다). 요구 문형 낱말은 core() 가 이미 지움."""
    global _KIWI
    if _KIWI is None:
        from kiwipiepy import Kiwi; _KIWI = Kiwi()
    out = []
    for t in _KIWI.tokenize(text):
        if t.tag not in KEEP: continue
        w = t.form + ("다" if t.tag in ("VV", "VA") else "")
        if len(w) < 2 or w in EMPTY: continue
        out.append(w)
    return out


CUE_ACT = {"밝혀": "밝히다", "내놔": "내놓다", "내놓": "내놓다", "멈춰": "멈추다"}


def doc(text):
    """댓글의 요구 절마다 (행위, 대상) 낱말 표시 목록. 행위 = 요구 문형 바로 앞 낱말 (처벌하라 → 처벌) 또는 문형 안의 행위 (사과해 → 사과),
    대상 = 그 앞 낱말. 주제 낱말이 이름을 차지하지 않게 이름 · 묶음은 행위 중심 (행위 2번, 대상 1번)."""
    out = []
    for s in SPLIT.split(text):
        s = s.strip(); m = CUE_RE.search(s)
        if len(s) < 4 or not m or "응원" in s: continue
        pre = toks(s[max(0, m.start() - 25):m.start()]); cue = m.group()
        act = CUE_ACT.get(cue) or (cue[:-1] if cue.endswith("해") and len(cue) >= 3 else None)
        if act: obj = pre[-1:]
        elif pre: act, obj = pre[-1], pre[-2:-1]
        else: continue
        out += ["A:" + act] * 2 + ["O:" + o for o in obj]
    return out


def fit_global():
    from sklearn.feature_extraction.text import TfidfVectorizer
    import demand_free as DF
    data = DF.load()
    D = [d for T in data.values() for d in (doc(t) for t in T) if d]
    V = TfidfVectorizer(analyzer=lambda d: d, min_df=5, sublinear_tf=True, max_features=60000)
    V.fit(D); print("요구 TF-IDF 학습: 요구 댓글", len(D), "· 낱말", len(V.vocabulary_), flush=True)
    return V


def _name(vec, terms):
    chosen = []
    for j in np.argsort(-vec)[:80]:
        t = terms[j]
        if vec[j] <= 0 or not t.startswith("A:"): continue
        t = t[2:]
        if any(t in c or c in t for c in chosen): continue
        chosen.append(t)
        if len(chosen) >= NAME_N: break
    return " · ".join(chosen) if chosen else "요구"


def assign(V, TX):
    """TX: 이슈 댓글 글 목록. 반환 lab (댓글마다 묶음 번호, 요구 없으면 -1, 번호 0 = 가장 큰 묶음), names, k."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    D = [doc(t) for t in TX]; idx = np.array([i for i, d in enumerate(D) if d], int)
    lab = np.full(len(TX), -1, int)
    if len(idx) == 0: return dict(lab=lab, names=[], k=0, sil=None)
    X = V.transform([D[i] for i in idx]); terms = np.array(V.get_feature_names_out())
    if len(idx) < K_MIN_N:
        lab[idx] = 0; return dict(lab=lab, names=[_name(np.asarray(X.mean(0)).ravel(), terms)], k=1, sil=None)
    best = None
    for k in K_RANGE:
        if k >= len(idx): break
        km = KMeans(k, random_state=SEED, n_init=3).fit(X)
        s = silhouette_score(X, km.labels_, sample_size=min(2000, len(idx)), random_state=SEED) if len(set(km.labels_)) > 1 else -1
        if best is None or s > best[0]: best = (s, k, km)
    s, k, km = best
    order = np.argsort(-np.bincount(km.labels_, minlength=k)); rank = {int(g): r for r, g in enumerate(order)}
    lab[idx] = [rank[int(g)] for g in km.labels_]
    mean = np.asarray(X.mean(0)).ravel()   # 이름 = 중심 − 이슈 평균 (그 묶음에서 유난히 높은 낱말, 어미 조각이 모든 묶음에 흔해서 빠짐)
    names = [_name(km.cluster_centers_[g] - mean, terms) for g in order]
    return dict(lab=lab, names=names, k=k, sil=float(s))
