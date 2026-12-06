"""첨예 = leave-out 편향 추정 (D49, 11/12 승인 - 개발자 '1,2는 승인') - Gentzkow, Shapiro & Taddy 2019 Econometrica · Demszky et al. 2019 NAACL
   π = ½ (가 편 평균 q̂ᵢ·ρ̂₋ᵢ + 나 편 평균 q̂ᵢ·(1 − ρ̂₋ᵢ))  - 댓글 i 의 낱말 하나를 무작위로 뽑아 그 낱말로 편을 맞힐 확률.
     q̂ᵢ = 댓글 i 의 낱말 몫, ρ̂₋ᵢ = 댓글 i 를 뺀 두 편 낱말 빈도로 잰 '가 편일 몫'. 0.5 = 두 편 말이 같음.
   낱말 = Kiwi 기본형 (명사 · 동사 · 형용사 · 어근 · 일반 부사 · 외국어, 동사 · 형용사는 '다' 붙임) 한 낱말 + 붙은 두 낱말.
   사전 = 주제 안에서 50 번 이상 (Demszky 와 같음) · 칸 안에서 서로 다른 댓글 둘 이상이 쓴 낱말만.
   무작위 기준 = 같은 칸에서 편 이름만 섞어 잰 π 의 평균 (20 번, Demszky 와 같음) - 칸 값 = π − 무작위 (0 = 두 편 말이 구분 안 됨).
   구간 = 편마다 따로 다시 뽑기 200 번 5 ~ 95%. 같은 댓글이 여러 번 뽑히면 빼낼 때 그 사본을 모두 뺀다 (안 빼면 제 사본을 보고 π 가 부풂 - align_check 11/12 에서 찾음).
   원 연구와 다른 점: 단위가 사람이 아니라 댓글 (네이버는 작성자 아이디를 가림)."""
import numpy as np
from scipy import sparse

KEEP = ('NNG', 'NNP', 'VV', 'VA', 'XR', 'MAG', 'SL'); VMIN = 50; NNULL = 20; NB = 200
_kw = None


def lemmas(text):
    global _kw
    if _kw is None:
        from kiwipiepy import Kiwi
        _kw = Kiwi()
    return [(t.form + '다') if t.tag in ('VV', 'VA') else t.form for t in _kw.tokenize(text) if t.tag in KEEP]


def tokens(text):
    ws = lemmas(text); return ws + [ws[j] + ' ' + ws[j + 1] for j in range(len(ws) - 1)]


def vocab(token_lists):
    import collections
    c = collections.Counter(w for tk in token_lists for w in tk); return {w: j for j, w in enumerate(w for w, n in c.items() if n >= VMIN)}


def matrix(token_lists, V):
    r, c = [], []
    for i, tk in enumerate(token_lists):
        for w in tk:
            j = V.get(w)
            if j is not None: r.append(i); c.append(j)
    return sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(token_lists), len(V)))


def pi(X, y, gid=None, w=None):
    """X = 댓글 × 낱말 개수, y = 가 편 (bool). gid = 원래 댓글 번호 (다시 뽑기), w = 댓글 무게 (공감 무게 D43 - 편 평균만 무게, 빈도는 그대로). 못 재면 None"""
    y = np.asarray(y, bool)
    if gid is None: gid = np.arange(X.shape[0])
    _, inv = np.unique(gid, return_inverse=True); inv = inv.ravel()
    S = sparse.csr_matrix((np.ones(len(inv)), (inv, np.arange(len(inv)))), shape=(inv.max() + 1, len(inv)))
    XG = (S @ X).tocsr(); used = np.asarray((XG > 0).sum(0)).ravel() >= 2
    X, XG = X[:, used].tocsr(), XG[:, used].tocsr(); m = np.asarray(X.sum(1)).ravel(); mG = np.asarray(XG.sum(1)).ravel(); ok = m > 0
    X, y, m, inv = X[ok], y[ok], m[ok], inv[ok]; w = None if w is None else np.asarray(w, float)[ok]
    if y.sum() < 2 or (~y).sum() < 2: return None
    CA = np.asarray(X[y].sum(0)).ravel(); CB = np.asarray(X[~y].sum(0)).ravel(); MA, MB = m[y].sum(), m[~y].sum()
    Xc = X.tocoo(); r, c, v = Xc.row, Xc.col, Xc.data; ga = y[r]; sv = np.asarray(XG[inv[r], c]).ravel(); sm = mG[inv[r]]
    qa = np.where(ga, (CA[c] - sv) / np.maximum(MA - sm, 1e-9), CA[c] / MA)
    qb = np.where(~ga, (CB[c] - sv) / np.maximum(MB - sm, 1e-9), CB[c] / MB)
    den = qa + qb; rho = np.where(den > 0, qa / np.maximum(den, 1e-12), 0.5)
    per = np.bincount(r, weights=v / m[r] * np.where(ga, rho, 1 - rho), minlength=X.shape[0])
    if w is None: return float(0.5 * (per[y].mean() + per[~y].mean()))
    return float(0.5 * (np.average(per[y], weights=w[y]) + np.average(per[~y], weights=w[~y])))


def cell(X, y, rng, w=None):
    """칸 하나 -> {'gap': π − 무작위, 'lo', 'hi' (같은 무작위 기준을 뺀 구간), 'pi', 'null'} 또는 None"""
    y = np.asarray(y, bool); p = pi(X, y, w=w)
    if p is None: return None
    nl = [v for v in (pi(X, rng.permutation(y), w=w) for _ in range(NNULL)) if v is not None]; null = float(np.mean(nl)) if nl else 0.5
    ia, ib = np.flatnonzero(y), np.flatnonzero(~y); bs = []
    for _ in range(NB):
        J = np.r_[rng.choice(ia, len(ia)), rng.choice(ib, len(ib))]; v = pi(X[J], y[J], J, None if w is None else np.asarray(w)[J])
        if v is not None: bs.append(v)
    lo, hi = np.quantile(bs, [0.05, 0.95]) if bs else (None, None)
    r4 = lambda x: None if x is None else round(float(x), 4)
    return {'gap': r4(p - null), 'lo': r4(None if lo is None else lo - null), 'hi': r4(None if hi is None else hi - null), 'pi': r4(p), 'null': r4(null)}
