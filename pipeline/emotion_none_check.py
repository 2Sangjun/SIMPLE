# -*- coding: utf-8 -*-
"""'없음' 라벨을 쓸 수 있나 (12/06 점검, 개발용 - 규칙 안 바꿈).

지금 정서 모델은 KOTE 의 '없음' 을 학습에서 뺀다 (43 감정만). 그런데 KOTE 에서 평가자 2명 이상이
'없음' 을 고른 댓글이 5.2% (2,601/50,000), '없음' 만 고른 댓글이 2.1% (1,067) 있다.
이 라벨을 44번째로 붙이면 '감정 없음' 몫을 모델로 잴 수 있는지 본다.

  strict = 없음 >= 2 이고 다른 감정은 2명 미만 (2.1%)
  loose  = 없음 >= 2 (5.2%)
  major  = 없음 >= 3 (2.0%)
같은 70:10:20 (seed 1206). TF-IDF + 로지스틱 (unbalanced / balanced). 비교 기준 = 지금 43감정 모델의
'가장 큰 범주 점수' (문턱 없이) 로 없음을 가르는 AUC.

python pipeline/emotion_none_check.py -> docs/emotion_none_check.md
"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

RAW = "external/kote/raw.json"; PK = "cache/landscape/kote_model.pkl"; REP = "docs/emotion_none_check.md"


def load():
    d = json.load(open(RAW, encoding="utf-8")); X = []; S = []
    for v in d.values():
        n = {}
        for r in v["labels"].values():
            for l in set(r): n[l] = n.get(l, 0) + 1
        X.append(" ".join(v["text"].split()))
        others = [l for l, c in n.items() if c >= 2 and l != "없음"]
        S.append(dict(strict=int(n.get("없음", 0) >= 2 and not others),
                      loose=int(n.get("없음", 0) >= 2),
                      major=int(n.get("없음", 0) >= 3), none=int(n.get("없음", 0))))
    return X, S


def auc_ap(y, p):
    return roc_auc_score(y, p), average_precision_score(y, p)


def best_f1(y, p):
    cand = np.arange(.05, .96, .01)
    f = [f1_score(y, p >= t, zero_division=0) for t in cand]
    j = int(np.argmax(f)); return float(cand[j]), float(f[j])


def ece(y, p, bins=10):
    e = np.linspace(0, 1, bins + 1); s = 0.0
    for a, b in zip(e[:-1], e[1:]):
        m = (p >= a) & (p < b)
        if m.any(): s += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(s)


def main():
    X, S = load(); rg = np.random.default_rng(1206); p = rg.permutation(len(X)); n = len(X); a, b = int(n * .7), int(n * .8)
    tr, va, te = p[:a], p[a:b], p[b:]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, sublinear_tf=True, max_features=300000)
    Xt = vec.fit_transform([X[i] for i in tr]); Xv = vec.transform([X[i] for i in va]); Xe = vec.transform([X[i] for i in te])
    L = ["# KOTE '없음' 라벨 점검 (12/06, 개발용)", "",
         "`python pipeline/emotion_none_check.py`. 같은 70:10:20 (seed 1206). 지금 모델은 '없음' 을 빼고 43 감정만 배운다.",
         "이 점검은 '없음' 을 44번째 이진 라벨로 붙였을 때 쓸 만한지 본다. 규칙은 안 바꾼다.", "",
         "| 정답 정의 | 학습 정답 수 | 시험 정답 수 | 방식 | AUC | AP | F1 (문턱) | 문턱 | 평균 확률 | 시험 몫 | ECE |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in ("strict", "loose", "major"):
        y = np.array([s[key] for s in S])
        for cw in (None, "balanced"):
            clf = LogisticRegression(C=4, max_iter=400, class_weight=cw).fit(Xt, y[tr])
            pv = clf.predict_proba(Xv)[:, 1]; pe = clf.predict_proba(Xe)[:, 1]
            t, fv = best_f1(y[va], pv); au, ap = auc_ap(y[te], pe)
            L.append(f"| {key} | {int(y[tr].sum())} | {int(y[te].sum())} | {'balanced' if cw else 'unbalanced'} | {au:.3f} | {ap:.3f} | {f1_score(y[te], pe >= t, zero_division=0):.3f} | {t:.2f} | {pe.mean():.3f} | {y[te].mean():.3f} | {ece(y[te], pe):.3f} |")
    # 지금 43감정 모델의 max 점수로 없음을 가르면?
    m = pickle.load(open(PK, "rb")); Pe = m["clf"].predict_proba(m["vec"].transform([X[i] for i in te]))
    mx = Pe.max(1); L += ["", "## 지금 모델의 '가장 큰 감정 점수' 로 없음을 가르면", "",
                          "| 정답 정의 | AUC | AP |", "|---|---|---|"]
    for key in ("strict", "loose", "major"):
        y = np.array([S[i][key] for i in te]); au, ap = auc_ap(y, mx)
        L.append(f"| {key} | {au:.3f} | {ap:.3f} |")
    L += ["", "## 읽기", "",
          "- AUC 가 .7 아래면 '없음' 을 모델로 가르기 어렵다. 문턱을 사람 라벨로 맞춰야 한다.",
          "- strict 는 '없음만' 고른 댓글, loose 는 '없음 + 감정' 도 포함한다. 느슨한 쪽이 더 흔하지만 뜻이 섞인다.",
          "- 지금 모델의 max 점수는 없음 댓글에서도 높다 (중앙 .69 vs 감정 있음 .80). 문턱 하나로는 못 가른다.",
          "- KOTE 는 영화 · 쇼핑 댓글이라 '없음' 의 뜻이 정치 댓글과 다를 수 있다. 통과해도 사람 라벨로 다시 본다.", ""]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def apply_none():
    """없음 head 를 학습(학습+검증 45,000)해 우리 16 이슈 댓글에 적용 - 몫 추정 (개발용)."""
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    X, S = load(); m = pickle.load(open(PK, "rb")); vec = m["vec"]
    rg = np.random.default_rng(1206); p = rg.permutation(len(X)); b = int(len(X) * .8)
    trva = list(p[:b]); y = np.array([s["strict"] for s in S])
    clf = LogisticRegression(C=4, max_iter=400).fit(vec.transform([X[i] for i in trva]), y[trva])
    F = members("main"); out = {}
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
            pr = clf.predict_proba(vec.transform(T))[:, 1]
            out[f"{name[:2]} · {iss}"] = dict(n=len(T), none=float(pr.mean()), p50=float(np.median(pr)), ge50=float((pr >= .5).mean()))
            print(f"{name[:2]} · {iss}  n {len(T)}  없음(평균확률) {pr.mean():.3f}  중앙 {np.median(pr):.3f}  >=.5 {(pr >= .5).mean():.3f}", flush=True)
    json.dump(out, open("cache/landscape/emotion_none_issue.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # 묶음 요약
    def grp(k):
        if "부캉이" in k: return "부캉이"
        if k.startswith("특검"): return "특검"
        if k.startswith("북한"): return "북한"
        return "지방"
    G = {}
    for k, v in out.items(): G.setdefault(grp(k), []).append(v)
    print("\n묶음 (댓글 수 가중):")
    for g, vs in G.items():
        n = sum(v["n"] for v in vs); print(f"{g}: 없음 {sum(v['none'] * v['n'] for v in vs) / n:.3f} (댓글 {n})")
    print("저장 cache/landscape/emotion_none_issue.json")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "apply":
        apply_none()
    else:
        main()
