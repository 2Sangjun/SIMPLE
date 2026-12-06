# -*- coding: utf-8 -*-
"""
D97 (고침) 무례 · 불관용 - K-MHaS 로 학습한 문자 n-gram TF-IDF + 라벨마다 로지스틱 (설계 docs/incivility.md 'D97 고침', 커밋 0cdba3b)
-> cache/kmhas/lr.pkl · cache/kmhas/eval_lr.json (검증 · 시험 F1, 속도) · cache/hostile/labels_kmhas.json (hostile.py 와 같은 글 전부, 라벨 아홉 점수)
python pipeline/kmhas_lr.py   (CPU 몇 분, 비용 0)
"""
import json, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

D = "cache/kmhas"; LAB = ["origin", "physical", "politics", "profanity", "age", "gender", "race", "religion", "not_hate_speech"]; CS = [0.5, 1, 2, 4]


def load(split):
    T, Y = [], []
    for l in open(f"{D}/kmhas_{split}.txt", encoding="utf-8").readlines()[1:]:
        t, y = l.rstrip("\n").rsplit("\t", 1); t = t.strip()
        if len(t) >= 2 and t[0] == '"' and t[-1] == '"': t = t[1:-1]
        v = np.zeros(len(LAB), np.int8); v[[int(k) for k in y.split(",")]] = 1; T.append(t); Y.append(v)
    return T, np.array(Y)


def f1s(P, Y):
    Q = P >= .5; out = {}
    for j, l in enumerate(LAB):
        tp = (Q[:, j] & (Y[:, j] > 0)).sum(); fp = (Q[:, j] & (Y[:, j] == 0)).sum(); fn = (~Q[:, j] & (Y[:, j] > 0)).sum(); out[l] = float(2 * tp / max(2 * tp + fp + fn, 1))
    out["macro"] = float(np.mean([out[l] for l in LAB])); return out


def fit(X, Y, C): return [LogisticRegression(C=C, solver="liblinear", max_iter=1000).fit(X, Y[:, j]) for j in range(len(LAB))]
def prob(M, X): return np.column_stack([m.predict_proba(X)[:, 1] for m in M])


def main():
    (tr, Ytr), (va, Yva), (te, Yte) = load("train"), load("valid"), load("test")
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True); Xtr = vec.fit_transform(tr); Xva = vec.transform(va)
    ev = {}
    for C in CS:
        t0 = time.time(); ev[C] = f1s(prob(fit(Xtr, Ytr, C), Xva), Yva); print(f"C {C}: 검증 macro-F1 {ev[C]['macro']:.3f} ({time.time() - t0:.0f}초)", flush=True)
    C = max(CS, key=lambda c: ev[c]["macro"]); M = fit(Xtr, Ytr, C)
    t0 = time.time(); Pte = prob(M, vec.transform(te)); sp = len(te) / (time.time() - t0); test = f1s(Pte, Yte)
    pickle.dump(dict(vec=vec, M=M, LAB=LAB, C=C), open(f"{D}/lr.pkl", "wb"))
    json.dump(dict(D="D97 고침", C=C, valid={str(k): v for k, v in ev.items()}, test=test, speed_per_sec=sp), open(f"{D}/eval_lr.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"고른 C {C} · 시험 macro-F1 {test['macro']:.3f} · " + " · ".join(f"{l} {test[l]:.2f}" for l in LAB) + f" · {sp:,.0f} 글/초", flush=True)
    from hostile import texts
    T = sorted(set(texts())); P = prob(M, vec.transform(T))
    json.dump({"labels": LAB, "p": {t: [round(float(x), 3) for x in p] for t, p in zip(T, P)}, "speed": sp, "model": f"char 1-4 tfidf + logistic C {C}"}, open("cache/hostile/labels_kmhas.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("저장 cache/hostile/labels_kmhas.json", len(T), flush=True)


if __name__ == "__main__":
    main()
