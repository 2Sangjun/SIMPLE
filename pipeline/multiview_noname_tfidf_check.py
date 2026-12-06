# -*- coding: utf-8 -*-
"""
파급력 불일치 원인 점검 (12/03, 개발용 - 규칙 안 바꿈). multiview_topic_count_check.py 에서 TF-IDF 덩어리 수가 임베딩 덩어리 수 · 쌍거리와 순위가 안 맞던 원인이 고유명사인지 본다.
 제목을 kiwi 로 다시 쪼개 낱말 3 종으로 TF-IDF 덩어리 수 (거리 0.9) 를 비교: 전체 명사 (기존 tn 과 같은 설정) · 일반명사만 (NNG, 이름 뺌) · 고유명사만 (NNP).
 임베딩 덩어리 수 (거리 0.3) · 기사 쌍거리와 순위상관. python pipeline/multiview_noname_tfidf_check.py -> docs/noname_tfidf_check_report.md
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer, CountVectorizer
import axes as AX
import multiview_issue as MI
from multiview_spread_cx_check import sp, pdist_mean
from multiview_topic_count_check import clus, NA, DRAWS
from kiwipiepy import Kiwi

TT = [0.8, 0.9, 0.95]; rg = np.random.default_rng(12033)
SETS = {"전체 명사": ("NNG", "NNP"), "일반명사만 (이름 뺌)": ("NNG",), "고유명사만": ("NNP",)}


def main():
    F = MI.members("main"); data = []; TI = {}
    for name, ts, EV, d0, d1 in MI.SRC_ALL:
        D, row, day = MI.combine(ts); data.append((name, D, row))
        for T in ts:
            try: B = AX.J(T, "base")["articles"]
            except KeyError: continue
            for a in B: TI.setdefault(a["u"].split("?")[0], a.get("ti") or "")
    k = Kiwi(); TOK = {}
    for u, t in TI.items():
        TOK[u] = {s: [] for s in SETS}
        for x in k.tokenize(t):
            if len(x.form) < 2: continue
            for s, tags in SETS.items():
                if x.tag in tags: TOK[u][s].append(x.form)
    fit = {}
    for s in SETS:
        allt = [TOK[u][s] for _, _, row in data for u in row if u in TOK]; cv = CountVectorizer(analyzer=lambda x: x).fit(allt)
        fit[s] = (cv, TfidfTransformer(sublinear_tf=True).fit(cv.transform(allt)))
    RES = {}
    for name, D, row in data:
        for i, v in F[name].items():
            key = f"{name[:2]} · {i}"; us = [u for u in v if u in row]; idx = np.array([row[u] for u in us]); n = len(idx); X = D["X"][idx]
            if n < NA: continue
            tfs = {}
            for s, (cv, tfi) in fit.items():
                Cn = cv.transform([TOK.get(u.split("?")[0], {}).get(s, []) for u in us]); df = np.asarray((Cn > 0).sum(0)).ravel() / n
                Cn = (Cn @ sparse.diags((df <= 0.5).astype(float))).tocsr(); tf = tfi.transform(Cn).toarray(); tfs[s] = tf / np.maximum(np.linalg.norm(tf, axis=1, keepdims=True), 1e-9)
            o = {}; acc = {}
            for _ in range(DRAWS):
                sm = rg.choice(n, NA, replace=False)
                for s in SETS:
                    for t in TT: acc.setdefault((s, t), []).append(clus(tfs[s][sm], t))
                acc.setdefault("emb", []).append(clus(X[sm], 0.3)); acc.setdefault("pair", []).append(pdist_mean(X[sm]))
                for s in SETS: acc.setdefault((s, "empty"), []).append(float((np.linalg.norm(tfs[s][sm], axis=1) < 1e-6).mean()))
            RES[key] = {m: float(np.mean(v)) for m, v in acc.items()}; RES[key]["n"] = n; print(key, n, flush=True)
    ks = list(RES); col = lambda m: np.array([RES[x][m] for x in ks], float)
    L = ["# 이름을 뺀 TF-IDF 로 파급력 불일치 원인 점검 (12/03, 개발용)", "", f"`python pipeline/multiview_noname_tfidf_check.py`. 이슈 {len(ks)}개 (기사 {NA}+) · 기사 {NA} 개 뽑아 {DRAWS} 번 평균 · 덩어리 수 = 실효 수. 제목을 kiwi 로 다시 쪼갬 (2 자 이상). 비교 기준 = 임베딩 덩어리 수 (거리 0.3) · 기사 쌍거리.", "",
         "## 순위상관 (Spearman)", "", "| TF-IDF 낱말 | 거리 | 임베딩 덩어리 수 | 기사 쌍거리 | 기사 수 | 빈 제목 비율 (평균) |", "|---|---|---|---|---|---|"]
    for s in SETS:
        for t in TT: L.append(f"| {s} | {t} | {sp(col((s, t)), col('emb')):+.2f} | {sp(col((s, t)), col('pair')):+.2f} | {sp(col((s, t)), col('n')):+.2f} | {col((s, 'empty')).mean():.2f} |")
    L += ["", "(참고) 임베딩 덩어리 수 ↔ 쌍거리 " + f"{sp(col('emb'), col('pair')):+.2f}", "", "## 이슈별 값 (거리 0.9)", "", "| 이슈 | 기사 | " + " | ".join(SETS) + " | 임베딩 덩어리 (0.3) | 쌍거리 |", "|---|---|" + "---|" * (len(SETS) + 2)]
    for x in ks: L.append(f"| {x} | {RES[x]['n']} | " + " | ".join(f"{RES[x][(s, 0.9)]:.2f}" for s in SETS) + f" | {RES[x]['emb']:.2f} | {RES[x]['pair']:.2f} |")
    open("docs/noname_tfidf_check_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
