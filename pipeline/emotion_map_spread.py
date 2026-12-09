# -*- coding: utf-8 -*-
"""정서 지도 퍼뜨리기 (12/09, 탐색, LLM 없음): 자유 서술 라벨이 붙은 표본 댓글 (지도 위 ~2,850건, 이슈 16 개 합침) 으로 간단한 모델을 학습해
지도 점 전부의 (감정 있을 확률, 감정 있을 때 극성) 을 추정한다.
 모델 = 입력 [bge 임베딩 1024 + 글자 1~3 gram tf-idf (본문 앞 160자)] -> 로지스틱 (감정 있음) · 릿지 (극성, 감정 있는 댓글만).
 라벨 댓글 자신의 값은 5-겹 교차 예측 (자기 라벨을 안 쓴 모델).
 5-겹 교차검증 (12/09): 극성 spearman 0.57, 감정 있음 AUC 0.87 (임베딩 이웃 평균 K=25 는 0.49 · 0.76, 임베딩만 선형은 0.55 · 0.85).
python pipeline/emotion_map_spread.py  -> cache/landscape/emotion_map_est.json  {이슈: {pe: 감정확률 %, pl: 극성 x10}} (지도 점 순서)
"""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np, scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
import multiview_conflict_field as CF
import advocacy_blame as AB
import emotion_cb_issue as EI
OUT = "cache/landscape/emotion_map_est.json"; WT = .7


def feats(tv, X, tx): return sp.hstack([sp.csr_matrix(X), tv.transform(tx) * WT]).tocsr()


def fit(X, tx, em, pl):
    tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, sublinear_tf=True).fit(tx); A = feats(tv, X, tx); m = em == 1
    return tv, LogisticRegression(C=4, max_iter=3000).fit(A, em), Ridge(alpha=3).fit(A[m], pl[m])


def pred(M, X, tx):
    tv, lg, rg = M; A = feats(tv, X, tx); return lg.predict_proba(A)[:, 1], rg.predict(A)


def main():
    items = AB.load_items(); rows = EI.comment_rows()
    T = json.load(open("cache/landscape/multiview_conflict_map_text.json", encoding="utf-8"))
    PX = {}; tr = []
    for NAME in T:
        rng = np.random.default_rng(CF.SEED); lab = {CF.nz(x["text"]) for x in items if x["issue"] == NAME}
        n, TX, ART, X, LK, DL, DTT = CF.load(NAME, rng, lab)
        assert [t[:160] for t in TX] == T[NAME], "점 순서 불일치: " + NAME
        PX[NAME] = X; pos = {}
        for j, t in enumerate(TX): pos.setdefault(t[:160], []).append(j)
        used = set()
        for x, r in rows:
            if x["issue"] != NAME: continue
            c = [j for j in pos.get(CF.nz(x["text"])[:160], []) if j not in used]
            if not c: continue
            used.add(c[0]); tr.append((NAME, c[0], 0 if r["none"] else 1, 0.0 if r["none"] else r["pol"]))
    Xt = np.vstack([PX[a[0]][a[1]] for a in tr]); tt = np.array([T[a[0]][a[1]] for a in tr]); em = np.array([a[2] for a in tr]); pl = np.array([a[3] for a in tr])
    oof_e, oof_p = np.zeros(len(tr)), np.zeros(len(tr))
    for a, b in KFold(5, shuffle=True, random_state=0).split(Xt):
        oof_e[b], oof_p[b] = pred(fit(Xt[a], tt[a], em[a], pl[a]), Xt[b], tt[b])
    m = em == 1
    print(f"5-겹 교차: 극성 spearman {spearmanr(oof_p[m], pl[m])[0]:.3f} (n={m.sum()}), 감정 있음 AUC {roc_auc_score(em, oof_e):.3f} (n={len(em)}), 추정 극성 sd {oof_p[m].std():.2f} / 실제 {pl[m].std():.2f}")
    M = fit(Xt, tt, em, pl); own = {(a[0], a[1]): i for i, a in enumerate(tr)}; out = {}
    for NAME, X in PX.items():
        pe, pp = pred(M, X, np.array(T[NAME]))
        for (nm, j), i in own.items():
            if nm == NAME: pe[j], pp[j] = oof_e[i], oof_p[i]
        out[NAME] = dict(pe=[int(round(v * 100)) for v in np.clip(pe, 0, 1)], pl=[int(round(v * 10)) for v in np.clip(pp, -2, 2)])
    json.dump(out, open(OUT, "w"), separators=(",", ":")); print(OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
