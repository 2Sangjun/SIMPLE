# -*- coding: utf-8 -*-
"""정서 (12/06): KOTE (댓글 5만 · 감정 43종, 외부 라벨) 로 TF-IDF(글자 n-gram) + 로지스틱 학습 → 이슈별 댓글 감정 분포.
정답 = 평가자 5명 중 2명 이상이 고른 라벨. 학습/검증/시험 = KOTE 안 70:10:20.
12/06 방식 비교 (docs/emotion_kote_bench.md) 뒤 class_weight 를 뺐다 - balanced 는 확률을 부풀려
(max prob 중앙 .89, ECE .085) '감정 없음' 을 못 가르고, 몫을 확률로 읽을 수 없다. unbalanced 는 ECE .006.
라벨별 문턱 = 검증 F1 최대 (문턱 넘은 라벨 몫을 셈). 범주 묶음 = pipeline/emotion_cats.py (승인 전).
python pipeline/emotion_kote.py train   -> cache/landscape/kote_model.pkl + docs/emotion_kote_report.md
python pipeline/emotion_kote.py apply   -> cache/landscape/emotion_issue.json
"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score, f1_score
from emotion_cats import EMO_CATS, EMO_ETC, LAB2CAT, CAT2NAME, cat_scores

RAW = "external/kote/raw.json"; PK = "cache/landscape/kote_model.pkl"; OUT = "cache/landscape/emotion_issue.json"; REP = "docs/emotion_kote_report.md"
ANGER = ["불평/불만", "짜증", "화남/분노", "증오/혐오", "지긋지긋", "역겨움/징그러움", "귀찮음"]


def load():
    d = json.load(open(RAW, encoding="utf-8")); X = []; Y = []
    for v in d.values():
        n = {}
        for r in v["labels"].values():
            for l in set(r): n[l] = n.get(l, 0) + 1
        X.append(" ".join(v["text"].split())); Y.append([l for l, c in n.items() if c >= 2 and l != "없음"])
    return X, Y


def mat(Y, labs):
    li = {l: i for i, l in enumerate(labs)}; M = np.zeros((len(Y), len(labs)), np.int8)
    for i, y in enumerate(Y):
        for l in y: M[i, li[l]] = 1
    return M


def best_thr(y, p):
    cand = np.arange(.05, .96, .05); f = [f1_score(y, p >= t, zero_division=0) for t in cand]
    j = int(np.argmax(f)); return float(cand[j]), float(f[j])


def ece(P, M, bins=10):
    p = P.ravel(); y = M.ravel(); e = np.linspace(0, 1, bins + 1); s = 0.0
    for a, b in zip(e[:-1], e[1:]):
        m = (p >= a) & (p < b)
        if m.any(): s += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(s)


def train():
    X, Y = load(); labs = sorted({l for y in Y for l in y}); M = mat(Y, labs)
    rg = np.random.default_rng(1206); p = rg.permutation(len(X)); n = len(X); a, b = int(n * .7), int(n * .8)
    tr, va, te = p[:a], p[a:b], p[b:]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, sublinear_tf=True, max_features=300000)
    Xt = vec.fit_transform([X[i] for i in tr]); Xv = vec.transform([X[i] for i in va]); Xe = vec.transform([X[i] for i in te])
    clf = OneVsRestClassifier(LogisticRegression(C=4, max_iter=300)).fit(Xt, M[tr])   # unbalanced (12/06 비교)
    Pv, Pe = clf.predict_proba(Xv), clf.predict_proba(Xe)
    th, rows = [], []
    for j, l in enumerate(labs):
        t, fv = best_thr(M[va, j], Pv[:, j]); th.append(t)
        if M[te, j].sum() >= 20:
            rows.append((l, int(M[:, j].sum()), roc_auc_score(M[te, j], Pe[:, j]), f1_score(M[te, j], Pe[:, j] >= t, zero_division=0), t))
    th = np.array(th)
    # 최종 모델 = 학습 + 검증 (문턱은 검증에서 고른 값 그대로)
    Xf = vec.transform([X[i] for i in list(tr) + list(va)]); Mf = M[list(tr) + list(va)]
    fin = OneVsRestClassifier(LogisticRegression(C=4, max_iter=300)).fit(Xf, Mf)
    pickle.dump(dict(vec=vec, clf=fin, labs=labs, thr={l: float(th[j]) for j, l in enumerate(labs)}, split="70:10:20 unbalanced"), open(PK, "wb"))
    # 범주 단위 (라벨 문턱 -> 범주 있음)
    cat = {c["key"]: [] for c in EMO_CATS + [EMO_ETC]}
    for l in labs: cat[LAB2CAT.get(l, "etc")].append(float(th[labs.index(l)]))
    macro = float(np.mean([r[2] for r in rows]))
    with open(REP, "w", encoding="utf-8") as f:
        f.write("# 정서 KOTE 분류기 검증 (12/06, unbalanced + 라벨별 문턱)\n\n라벨 = 평가자 5명 중 2명 이상. "
                "KOTE 안 70:10:20 (시험 %d건). 문턱 = 검증 F1 최대. 무작위 AUC = .5. 방식 비교 = [emotion_kote_bench.md](emotion_kote_bench.md).\n\n"
                "| 감정 | 정답 수 | AUC | F1 (문턱) | 문턱 |\n|---|---|---|---|---|\n" % len(te))
        for l, cnt, au, f1, t in sorted(rows, key=lambda r: -r[2]):
            f.write(f"| {l} | {cnt} | {au:.3f} | {f1:.3f} | {t:.2f} |\n")
        f.write(f"\n평균 AUC {macro:.3f} · 확률 보정 ECE {ece(Pe, M[te]):.3f}\n\n## 범주 문턱 (emotion_cats.py)\n\n")
        for c in EMO_CATS + [EMO_ETC]:
            f.write(f"- {c['name']}: " + (", ".join(f"{l} {th[labs.index(l)]:.2f}" for l in c["kote"]) or "-") + "\n")
    print(open(REP, encoding="utf-8").read()[:800])


def apply():
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    m = pickle.load(open(PK, "rb")); vec, clf, labs, thr = m["vec"], m["clf"], m["labs"], m["thr"]
    F = members("main"); out = {}; TAU = .35   # '감정 없음' 잠정 문턱 (사람 대조 전 - 뒤에 고친다)
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                per[i] = [" ".join(c["text"].split()) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for iss, v in F[name].items():
            T = [t for j in (row[u] for u in v if u in row) for t in per.get(j, [])]
            if not T: continue
            P = clf.predict_proba(vec.transform(T)); mean = P.mean(0); top1 = np.bincount(P.argmax(1), minlength=len(labs)) / len(T)
            cats = [cat_scores(labs, x) for x in P]; tops = [max(c, key=lambda k: c[k]) for c in cats]
            cshare = {k: float(sum(t == k for t in tops) / len(T)) for k in CAT2NAME}
            present = {}
            for c in EMO_CATS + [EMO_ETC]:
                idx = [labs.index(l) for l in c["kote"] if l in labs]
                present[c["key"]] = float(np.mean([any(P[i, j] >= thr[labs[j]] for j in idx) for i in range(len(T))])) if idx else 0.0
            mx = np.array([max(c.values()) for c in cats])
            emo = dict(n=len(T), 평균확률={l: float(x) for l, x in zip(labs, mean)}, 최고몫={l: float(x) for l, x in zip(labs, top1)},
                       분노계열_평균=float(mean[[labs.index(a) for a in ANGER]].mean()),
                       범주_top1=cshare, 범주_있음=present,
                       최고확률=dict(median=float(np.median(mx)), p10=float(np.percentile(mx, 10)), p25=float(np.percentile(mx, 25)),
                                   없음_추정=float((mx < TAU).mean())),
                       문턱=TAU)
            # 예시 (범주마다 점수 높은 2 개) - 화면 · 눈으로 확인용
            ex = {}
            for k in CAT2NAME:
                ii = [i for i in range(len(T)) if tops[i] == k][:2]
                ex[k] = [T[i][:180] for i in ii]
            emo["예"] = ex
            out[f"{name[:2]} · {iss}"] = emo
            print(len(T), f"{name[:2]} · {iss}", " · ".join(f"{CAT2NAME[k]} {cshare[k]:.0%}" for k in sorted(cshare, key=lambda z: -cshare[z])[:4]), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("저장", OUT)


if __name__ == "__main__":
    {"train": train, "apply": apply}[sys.argv[1]]()
