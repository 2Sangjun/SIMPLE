# -*- coding: utf-8 -*-
"""
파급력 · 복잡도를 '덩어리 몇 개' 로 센 값 점검 (12/03, 개발용 - 규칙 안 바꿈). multiview_spread_cx_check.py 의 쌍거리와 견준다.
 파급력 (기사): 이슈마다 기사 NA 개를 뽑아 (복원 없음) 제목 명사 (base.json tn) TF-IDF 로 묶음 (평균 연결, 코사인 거리 문턱 3 개) -> 실효 덩어리 수 = exp(엔트로피).
   비교: 같은 기사 임베딩 (bge) 으로 묶은 실효 덩어리 수 · 기사 임베딩 평균 쌍거리. 이슈 기사 절반 이상에 든 낱말은 TF-IDF 에서 뺌 (사건 이름 자체가 거리를 줄이지 않게).
 복잡도 (댓글): 이슈마다 댓글 N 개 (20 자 이상) 뽑아 자기 기사 방향을 뺀 임베딩으로 묶음 (평균 연결, 문턱 3 개) -> 실효 덩어리 수. 비교: 쌍거리 (기사 방향 뺌).
   덩어리마다 대표 낱말 (kiwi 명사, 덩어리끼리 TF-IDF) 을 뽑아 사람이 '정말 다른 관점인가' 보게 함.
점검: 문턱 바꿔도 순위 유지 · 반분 신뢰도 (기사 반으로) · 쌍거리와 순위상관 · 크기 의존
python pipeline/multiview_topic_count_check.py -> docs/topic_count_check_report.md
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import sparse
from collections import Counter
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer
import axes as AX
import topics
import multiview_issue as MI
from multiview_raw import rows, ok
from multiview_spread_cx_check import sp, pdist_mean

NA = 24; N = 150; DRAWS = 10; NSPLIT = 30; TT = [0.80, 0.90, 0.95]; TE = [0.25, 0.30, 0.35]; TC = [0.60, 0.65, 0.70]
rg = np.random.default_rng(12032)


def eff(lab):
    c = np.bincount(lab)[1:] if lab.min() == 1 else np.bincount(lab); c = c[c > 0] / len(lab); return float(np.exp(-(c * np.log(c)).sum()))


def clus(M, t, metric="cosine"):
    if len(M) < 3: return None
    return eff(fcluster(linkage(np.nan_to_num(pdist(M, metric), nan=1.0), "average"), t, "distance"))   # 빈 제목 (낱말 모두 빠짐) = 누구와도 거리 1


def load_comments(ts, rowmap):
    """row -> (임베딩 정규화 (n,d), 글 목록). 20 자 이상 · 1 단"""
    CE = {}
    for T in ts:
        d = topics.load()[T]["d"]; p = f"{d}/bge_comment_full.npz"
        if not os.path.exists(p): continue
        z = np.load(p, allow_pickle=True); E = {str(k): j for j, k in enumerate(z["keys"])}; Z = z["emb"]
        for x in rows(f"{d}/full_comments.jsonl"):
            i = rowmap.get(x.get("u", "").split("?")[0])
            if i is None or i in CE: continue
            V = []; Tx = []
            for c in x.get("comments", []):
                if (c.get("level") or 1) not in (1, "1") or not ok(c) or len(c["text"]) < 20: continue
                j = E.get(c["text"])
                if j is None: continue
                v = Z[j].astype("float32"); V.append(v / np.linalg.norm(v)); Tx.append(c["text"])
            if V: CE[i] = (np.array(V), Tx)
    return CE


def kiwi_nouns():
    from kiwipiepy import Kiwi
    k = Kiwi(); return lambda t: [x.form for x in k.tokenize(t) if x.tag in ("NNG", "NNP") and len(x.form) >= 2]


def art_metrics(pos, tf, X, r):
    """pos = 이슈 안 기사 위치. tf = 이슈 기사 TF-IDF (n,V) 밀집 · X = 기사 임베딩"""
    if len(pos) < NA: return None
    o = {f"t{t}": [] for t in TT}; o.update({f"e{t}": [] for t in TE}); o["pair"] = []
    for _ in range(DRAWS):
        s = r.choice(pos, NA, replace=False)
        for t in TT:
            v = clus(tf[s], t); o[f"t{t}"].append(v)
        for t in TE: o[f"e{t}"].append(clus(X[s], t))
        o["pair"].append(pdist_mean(X[s]))
    return {k: (None if any(x is None for x in v) else float(np.mean(v))) for k, v in o.items()}


def com_metrics(rws, CE, X, r, keep=False):
    have = [i for i in rws if i in CE]; tot = sum(len(CE[i][0]) for i in have)
    if tot < N: return None
    A = np.concatenate([CE[i][0] for i in have]); Ar = np.concatenate([np.repeat(X[i][None], len(CE[i][0]), 0) for i in have]); Tx = sum([CE[i][1] for i in have], [])
    o = {f"c{t}": [] for t in TC}; o["pair"] = []; last = None
    for _ in range(DRAWS):
        s = r.choice(len(A), N, replace=False); V = A[s]; R = V - (V * Ar[s]).sum(1, keepdims=True) * Ar[s]; R /= np.linalg.norm(R, axis=1, keepdims=True)
        for t in TC: o[f"c{t}"].append(clus(R, t))
        o["pair"].append(pdist_mean(R)); last = (R, [Tx[j] for j in s])
    out = {k: float(np.mean(v)) for k, v in o.items()}
    if keep: out["_last"] = last
    return out


def labels(R, tx, t, nn, top=4, ncl=5):
    lab = fcluster(linkage(pdist(R, "cosine"), "average"), t, "distance"); cnt = Counter(lab); big = [c for c, _ in cnt.most_common(ncl)]
    docs = [" ".join(sum([nn(tx[j]) for j in np.where(lab == c)[0]], [])) for c in big]
    cv = CountVectorizer(token_pattern=r"\S+"); M = cv.fit_transform(docs); W = TfidfTransformer(sublinear_tf=True).fit_transform(M).toarray(); vo = np.array(cv.get_feature_names_out())
    return [(cnt[c], " · ".join(vo[np.argsort(-W[k])[:top]])) for k, c in enumerate(big)], len(cnt)


def main():
    F = MI.members("main"); data = []; TN = {}
    for name, ts, EV, d0, d1 in MI.SRC_ALL:
        D, row, day = MI.combine(ts); data.append((name, ts, D, row))
        for T in ts:
            try: B = AX.J(T, "base")["articles"]
            except KeyError: continue
            for a in B: TN.setdefault(a["u"].split("?")[0], a.get("tn") or [])
    cvz = CountVectorizer(analyzer=lambda x: x); allt = [TN[u] for _, _, _, row in data for u in row if u in TN]; cvz.fit(allt)
    tfi = TfidfTransformer(sublinear_tf=True).fit(cvz.transform(allt)); nn = kiwi_nouns()
    RES = {}; PART = {}; LAB = {}
    for name, ts, D, row in data:
        CE = load_comments(ts, row)
        for i, v in F[name].items():
            key = f"{name[:2]} · {i}"; us = [u for u in v if u in row]; idx = np.array([row[u] for u in us]); n = len(idx)
            Cn = cvz.transform([TN.get(u.split("?")[0], []) for u in us]); df = np.asarray((Cn > 0).sum(0)).ravel() / n; Cn = (Cn @ sparse.diags((df <= 0.5).astype(float))).tocsr()
            tf = tfi.transform(Cn).toarray(); tf = tf / np.maximum(np.linalg.norm(tf, axis=1, keepdims=True), 1e-9); X = D["X"][idx]
            full = {("sp", k): x for k, x in (art_metrics(np.arange(n), tf, X, rg) or {}).items()}
            cm = com_metrics(list(idx), CE, D["X"], rg, keep=True) or {}; last = cm.pop("_last", None)
            full.update({("cx", k): x for k, x in cm.items()}); full["n"] = n; full["top"] = name[:2]
            if last: LAB[key] = last
            halves = []
            for _ in range(NSPLIT):
                p = rg.permutation(n); h = []
                for q in (p[: n // 2], p[n // 2:]):
                    o = {("sp", k): x for k, x in (art_metrics(q, tf, X, rg) or {}).items()}
                    o.update({("cx", k): x for k, x in (com_metrics(list(idx[q]), CE, D["X"], rg) or {}).items()}); h.append(o)
                halves.append(h)
            RES[key] = full; PART[key] = halves; print(key, n, flush=True)
    ks = list(RES); col = lambda m: np.array([np.nan if RES[k].get(m) is None else RES[k][m] for k in ks], float)
    SP = [("sp", f"t{t}") for t in TT] + [("sp", f"e{t}") for t in TE] + [("sp", "pair")]; CX = [("cx", f"c{t}") for t in TC] + [("cx", "pair")]
    nm = {**{("sp", f"t{t}"): f"주제 수 TF-IDF (거리 {t})" for t in TT}, **{("sp", f"e{t}"): f"주제 수 임베딩 (거리 {t})" for t in TE}, ("sp", "pair"): "기사 쌍거리",
          **{("cx", f"c{t}"): f"관점 덩어리 수 (거리 {t})" for t in TC}, ("cx", "pair"): "댓글 쌍거리 (기사 방향 뺌)"}
    L = ["# 덩어리 수로 센 파급력 · 복잡도 점검 (12/03, 개발용)", "", f"`python pipeline/multiview_topic_count_check.py`. 이슈 16개 · 규칙 안 바꿈. 파급력 = 기사 {NA} 개 뽑아 {DRAWS} 번 평균 · 복잡도 = 댓글 {N} 개 (20자+) 뽑아 {DRAWS} 번 평균 · 덩어리 수 = 실효 수 exp(엔트로피) · 반분 {NSPLIT} 번.", "",
         "## 이슈별 값", "", "| 이슈 | 기사 | " + " | ".join(nm[m] for m in SP + CX) + " |", "|---|---|" + "---|" * len(SP + CX)]
    for k in ks: L.append(f"| {k} | {RES[k]['n']} | " + " | ".join("-" if RES[k].get(m) is None else f"{RES[k][m]:.2f}" for m in SP + CX) + " |")
    for title, M in (("파급력 후보", SP), ("복잡도 후보", CX)):
        L += ["", f"## {title} - 서로 순위상관 (Spearman)", "", "| | " + " | ".join(nm[m] for m in M) + " | 기사 수 |", "|---|" + "---|" * (len(M) + 1)]
        for a in M: L.append(f"| {nm[a]} | " + " | ".join(f"{sp(col(a), col(b)):+.2f}" for b in M) + f" | {sp(col(a), col('n')):+.2f} |")
        L += ["", "반분 신뢰도 (기사 반 · 반 값의 이슈 간 Spearman → Spearman-Brown, 중앙값)", "", "| 후보 | 반분 r | 신뢰도 |", "|---|---|---|"]
        for m in M:
            rr = []
            for s in range(NSPLIT):
                a = np.array([np.nan if PART[k][s][0].get(m) is None else PART[k][s][0][m] for k in ks], float); b = np.array([np.nan if PART[k][s][1].get(m) is None else PART[k][s][1][m] for k in ks], float); rr.append(sp(a, b))
            r = float(np.nanmedian(rr)); L.append(f"| {nm[m]} | {r:+.2f} | {2 * r / (1 + r):+.2f} |")
    # 덩어리 이름표: 가운데 문턱 기준 덩어리 수 가장 큰 · 작은 이슈 둘씩
    mid = ("cx", f"c{TC[1]}"); ok_k = [k for k in ks if RES[k].get(mid) is not None and k in LAB]; o = sorted(ok_k, key=lambda k: -RES[k][mid]); pick = o[:2] + o[-2:]
    L += ["", f"## 관점 덩어리 이름표 (거리 {TC[1]}, 한 번 뽑은 댓글 {N} 개의 큰 덩어리 5 개 · 덩어리끼리 TF-IDF 상위 낱말) - 덩어리 수 가장 큰 · 작은 이슈 둘씩", ""]
    for k in pick:
        lb, nc = labels(LAB[k][0], LAB[k][1], TC[1], nn); L.append(f"**{k}** (실효 {RES[k][mid]:.1f}, 이번 뽑기 덩어리 {nc} 개)"); L += [f"- {c} 개: {w}" for c, w in lb]; L.append("")
    open("docs/topic_count_check_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
