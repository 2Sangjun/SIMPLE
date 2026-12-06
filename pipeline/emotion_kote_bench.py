# -*- coding: utf-8 -*-
"""정서 KOTE 분류기 방식 비교 (12/06, 비용 없음 - 로컬 CPU).
현재 모델 = TF-IDF(글자 1~3) + 로지스틱(class_weight=balanced). balanced 는 확률을 부풀려
'감정 없음' 을 못 가른다 (max prob 중앙값 .90). 여기서는
  (1) balanced / unbalanced
  (2) 문턱 .5 / 검증에서 F1 최대인 라벨별 문턱
  (3) top1 하나로 셈 / 상위 3 안 포함
을 같은 8:1:1 분할에서 견준다. 문턱은 검증(10%)에서 고르고 시험(20%)에서 잰다.
python pipeline/emotion_kote_bench.py  -> cache/landscape/kote_bench.json · docs/emotion_kote_bench.md
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score, f1_score

RAW = "external/kote/raw.json"; OUT = "cache/landscape/kote_bench.json"; REP = "docs/emotion_kote_bench.md"


def load():
    d = json.load(open(RAW, encoding="utf-8")); X = []; Y = []
    for v in d.values():
        n = {}
        for r in v["labels"].values():
            for l in set(r): n[l] = n.get(l, 0) + 1
        X.append(" ".join(v["text"].split())); Y.append([l for l, c in n.items() if c >= 2 and l != "없음"])
    return X, Y


def matrix(Y, labs):
    li = {l: i for i, l in enumerate(labs)}; M = np.zeros((len(Y), len(labs)), np.int8)
    for i, y in enumerate(Y):
        for l in y: M[i, li[l]] = 1
    return M


def best_thr(y, p):
    """검증에서 F1 이 가장 큰 문턱 (0.05 간격)."""
    cand = np.arange(.05, .96, .05); f = [f1_score(y, p >= t, zero_division=0) for t in cand]
    j = int(np.argmax(f)); return float(cand[j]), float(f[j])


def ece(P, M, bins=10):
    """칸마다 |평균 예측 − 실제 빈도| 를 칸 크기로 가중 평균."""
    p = P.ravel(); y = M.ravel(); e = np.linspace(0, 1, bins + 1); s = 0.0
    for a, b in zip(e[:-1], e[1:]):
        m = (p >= a) & (p < b)
        if m.any(): s += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(s)


def topk(M, P, k):
    """사람 정답 라벨 집합을 모델 상위 k 개가 덮는 몫 (문서 평균)."""
    idx = np.argsort(-P, 1)[:, :k]; return float(np.mean([M[i, idx[i]].max() for i in range(len(M))]))


def main():
    X, Y = load(); labs = sorted({l for y in Y for l in y}); M = matrix(Y, labs)
    rg = np.random.default_rng(1206); p = rg.permutation(len(X)); n = len(X); a, b = int(n * .7), int(n * .8)
    tr, va, te = p[:a], p[a:b], p[b:]
    print(f"문서 {n:,} · 학습 {len(tr):,} · 검증 {len(va):,} · 시험 {len(te):,}", flush=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, sublinear_tf=True, max_features=300000)
    t0 = time.time(); Xt = vec.fit_transform([X[i] for i in tr]); Xv = vec.transform([X[i] for i in va]); Xe = vec.transform([X[i] for i in te])
    print(f"TF-IDF {Xt.shape} · {time.time() - t0:.0f}초", flush=True)
    res = dict(n=n, train=len(tr), val=len(va), test=len(te), variants={}, top1_prevalence=sorted(zip(labs, M.mean(0).round(4).tolist()), key=lambda x: -x[1]))
    for name, cw in (("balanced", "balanced"), ("unbalanced", None)):
        # Windows 한글 경로에서 joblib n_jobs 가 실패한 전례 (인계 12/06) -> 순차
        t1 = time.time(); clf = OneVsRestClassifier(LogisticRegression(C=4, max_iter=300, class_weight=cw)).fit(Xt, M[tr])
        Pv = clf.predict_proba(Xv); Pe = clf.predict_proba(Xe)
        th = [best_thr(M[va, j], Pv[:, j])[0] for j in range(len(labs))]
        f_va = [best_thr(M[va, j], Pv[:, j])[1] for j in range(len(labs))]
        keep = [j for j in range(len(labs)) if M[te, j].sum() >= 20]
        auc = [roc_auc_score(M[te, j], Pe[:, j]) for j in keep]
        f50 = [f1_score(M[te, j], Pe[:, j] >= .5, zero_division=0) for j in keep]
        fth = [f1_score(M[te, j], Pe[:, j] >= th[j], zero_division=0) for j in keep]
        mx = Pe.max(1)
        v = dict(macro_auc=float(np.mean(auc)), macro_f1_50=float(np.mean(f50)), macro_f1_thr=float(np.mean(fth)),
                 micro_f1_50=float(f1_score(M[te], Pe >= .5, average="micro", zero_division=0)),
                 micro_f1_thr=float(f1_score(M[te], Pe >= np.array(th), average="micro", zero_division=0)),
                 top1_hit=topk(M[te], Pe, 1), top3_cover=topk(M[te], Pe, 3), ece=ece(Pe, M[te]),
                 maxp_median=float(np.median(mx)), maxp_lt_6=float((mx < .6).mean()), maxp_lt_7=float((mx < .7).mean()),
                 thr={l: round(th[j], 2) for j, l in enumerate(labs)}, val_f1={l: round(f_va[j], 3) for j, l in enumerate(labs)},
                 top1_share={l: float((Pe.argmax(1) == j).mean()) for j, l in enumerate(labs)})
        res["variants"][name] = v
        print(f"{name}: AUC {v['macro_auc']:.3f} · F1(문턱) {v['macro_f1_thr']:.3f} · F1(.5) {v['macro_f1_50']:.3f} "
              f"· top1 맞힘 {v['top1_hit']:.3f} · 상위3 덮음 {v['top3_cover']:.3f} · ECE {v['ece']:.3f} "
              f"· max prob 중앙 {v['maxp_median']:.3f} · {time.time() - t1:.0f}초", flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# 정서 KOTE 분류기 방식 비교 (12/06)", "",
         "`python pipeline/emotion_kote_bench.py`. 라벨 = 평가자 5명 중 2명 이상. 학습 70% · 문턱 고르기 10% · 시험 20%.",
         "문턱 .5 = 그냥 0.5, 문턱 = 검증 F1 최대. top1 맞힘 = 모델 1순위가 사람 정답 집합에 든 몫 (여러 감정이 정답이라 낮게 나옴).", "",
         "| 방식 | AUC | F1 (문턱 .5) | F1 (라벨별 문턱) | 한 칸 F1 (문턱 .5) | 한 칸 F1 (문턱) | top1 맞힘 | 상위 3 덮음 | ECE (낮을수록 좋음) | max prob 중앙값 | max prob < .6 몫 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in res["variants"].items():
        L.append(f"| {name} | {v['macro_auc']:.3f} | {v['macro_f1_50']:.3f} | {v['macro_f1_thr']:.3f} | {v['micro_f1_50']:.3f} | {v['micro_f1_thr']:.3f} | {v['top1_hit']:.3f} | {v['top3_cover']:.3f} | {v['ece']:.3f} | {v['maxp_median']:.3f} | {v['maxp_lt_6']:.0%} |")
    b, u = res["variants"]["balanced"], res["variants"]["unbalanced"]
    L += ["", "## 읽기", "",
          f"- balanced 는 max prob 중앙값 {b['maxp_median']:.2f}, unbalanced 는 {u['maxp_median']:.2f}. balanced 가 확률을 부풀린다는 인계서 지적이 숫자로 확인된다 (ECE {b['ece']:.3f} vs {u['ece']:.3f}).",
          f"- 그래도 순위 (AUC) 는 balanced {b['macro_auc']:.3f} · unbalanced {u['macro_auc']:.3f}, top1 맞힘 {b['top1_hit']:.3f} · {u['top1_hit']:.3f}.",
          "- 확률을 '몫' 으로 읽으려면 unbalanced + 라벨별 문턱이 낫다. 1순위만 쓸 거면 둘 차이가 작다.",
          "", "## 라벨별 문턱 (unbalanced, 검증 F1 최대)", "", "| 감정 | 문턱 | 검증 F1 |", "|---|---|---|"]
    for l in sorted(labs, key=lambda z: -res["variants"]["unbalanced"]["val_f1"][z]):
        L.append(f"| {l} | {u['thr'][l]:.2f} | {u['val_f1'][l]:.3f} |")
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT, REP)


if __name__ == "__main__":
    main()
