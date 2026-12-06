# -*- coding: utf-8 -*-
"""
D142 갈등 적대 (불관용) 사전 · TF-IDF 1 단계. 설계 docs/hostile_lex_design.md (결과 전 커밋 54ecb26).
  python pipeline/hostile_lex.py dev    -> 개발 99 (사전 낱말별 맞힘 · 교차검증 TF-IDF) - 규칙 고르기는 여기서만
  python pipeline/hostile_lex.py test   -> 시험 101 한 번 (개발에서 고른 방식 그대로)
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from incivility_human import kappa

# (a) 집단 비하어: 집단을 낮추는 고정 낱말 (집단별)
SLUR = {
    "정치 성향": ["2찍", "이찍", "개딸", "좌빨", "빨갱이", "종북", "좌좀", "우좀", "꼴통", "태극기부대", "문재앙", "내란견", "내란당", "윤어게인", "국짐", "국개의원", "개돼지", "개돼아지", "틀딱",
              "수꼴", "찢재명", "쥐박이", "박그네", "닭그네", "대깨문", "대깨윤", "민주팔이", "친일매국", "토착왜구", "왜구", "매국노", "친일파", "빨갱", "적폐", "극딜", "좌좀"],
    "지역": ["홍어", "전라디언", "절라도", "전라디", "경상디언", "대구탕", "똥남아", "개성공단충", "깽깽이", "쌍도"],
    "성별": ["김치녀", "된장녀", "한남", "메갈", "페미충", "삼일한", "맘충", "보슬", "여시충", "남충"],
    "국적 · 민족": ["짱깨", "짱개", "쪽바리", "쪽발이", "왜놈", "중국놈", "북한놈", "일본놈", "조센징", "똥남아", "흑형", "양키놈", "되놈", "떼놈", "빨갱이새끼"],
    "연령": ["틀딱", "노인네", "꼰대", "급식충", "잼민이"],
}
# (b) 집단 명사 + 비하 접미 (가까이 붙은 꼴)
GROUPN = r"(민주당|더불어|국힘|국민의힘|국짐|좌파|우파|보수|진보|여자|남자|여자들|남자들|한국인|중국인|중국|일본|북한|전라도|경상도|대구|부산|호남|영남|노인|늙은이|2030|586|세대|검사|기자|판사|의원|지지자|지지층|정치인|언론)"
INS = r"(놈들|놈|새끼들|새끼|것들|년들|벌레|충|쓰레기|버러지|돼지|개새끼|종자|족속|무리|떼거리|패거리|세력|잡것|악귀|암덩어리|세균|기생충|똥)"
PAT = re.compile(GROUPN + r".{0,5}?" + INS)
# (d) D147 일반 규칙: 집단 명사 + (낮춤 말꼴 | 파멸 · 퇴화 서술) 가까이 - 개발 놓친 건에서 꼴만 뽑음 (낱말 그대로 안 넣음)
DEMEAN = r"(애들|얘들|놈들|인간들|사람들은?\s*인간성|족들|자들)"
DOOM = r"(망하|망해|망치|망할|우글|빠진|인간성을?\s*잃|질투|까디비|사라져|없애|몰아내|쫓아내|처단|씨를)"
PAT2 = re.compile(r"(" + GROUPN[1:-1] + r"|범죄자들?).{0,14}?" + r"(" + DEMEAN[1:-1] + "|" + DOOM[1:-1] + r")")
# (c) 약한 정치 낙인어: 둘 이상일 때만
WEAK = ["좌파", "종북", "공산", "내란", "사이비", "척결", "친일", "매국", "극우", "수구", "빨갱", "북한", "중국", "간첩", "반국가"]


def lex_hits(t):
    hit = []
    for g, ws in SLUR.items():
        for w in ws:
            if w in t: hit.append(("slur", g, w))
    m = PAT.search(t)
    if m: hit.append(("pat", "", m.group(0)))
    m = PAT2.search(t)
    if m: hit.append(("pat2", "", m.group(0)))
    wk = [w for w in WEAK if w in t]
    if len(wk) >= 2: hit.append(("weak", "", "+".join(wk)))
    return hit


def lex(t, use=("slur", "pat", "pat2", "weak")): return any(h[0] in use for h in lex_hits(t))


def load():
    from incivility_llm2 import split
    return split()


def rep(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool); tp = (y & p).sum()
    return dict(k=kappa(y, p), prec=float(tp / max(p.sum(), 1)), rec=float(tp / max(y.sum(), 1)), n_y=int(y.sum()), n_p=int(p.sum()))


def tfidf_model(C=1.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))


def cv_probs(X, y, C, seed=128):
    from sklearn.model_selection import StratifiedKFold
    p = np.zeros(len(X))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = tfidf_model(C).fit([X[i] for i in a], y[a]); p[b] = m.predict_proba([X[i] for i in b])[:, 1]
    return p


def main():
    ph = sys.argv[1] if len(sys.argv) > 1 else "dev"; L, dev, test = load()
    Xd = [x["text"] for x in dev]; yd = np.array([L[x["id"]]["intol"] == "y" for x in dev]); Xt = [x["text"] for x in test]; yt = np.array([L[x["id"]]["intol"] == "y" for x in test])
    out = []
    if ph == "dev":
        out.append(f"# D142 갈등 적대 사전 · TF-IDF - 개발 {len(dev)} (참고, 규칙 고르기용)\n")
        for nm, use in (("사전 (낱말 + 꼴 + 일반 + 약한)", ("slur", "pat", "pat2", "weak")), ("사전 옛 (D142)", ("slur", "pat", "weak")), ("낱말 + 꼴", ("slur", "pat")), ("낱말만", ("slur",))):
            r = rep(yd, [lex(t, use) for t in Xd]); out.append(f"- {nm}: κ {r['k']:.2f} · 정밀도 {r['prec']:.2f} · 재현율 {r['rec']:.2f} (사람 예 {r['n_y']} · 사전 예 {r['n_p']})")
        out.append("\n## 개발 5겹 교차검증 TF-IDF\n")
        best = None
        for C in (0.3, 1, 3, 10):
            p = cv_probs(Xd, yd, C)
            for th in (0.3, 0.4, 0.5, 0.6):
                r = rep(yd, p >= th); out.append(f"- C {C} · 문턱 {th}: κ {r['k']:.2f} · 정밀도 {r['prec']:.2f} · 재현율 {r['rec']:.2f}")
                if best is None or r["k"] > best[0]: best = (r["k"], C, th, p.copy())
        out.append(f"\n고른 TF-IDF = C {best[1]} · 문턱 {best[2]} (교차검증 κ {best[0]:.2f})")
        lx = np.array([lex(t) for t in Xd]); pt = best[3] >= best[2]
        out.append("\n## 합침 (사전 또는 TF-IDF), 개발 교차검증\n"); r = rep(yd, lx | pt); out.append(f"- κ {r['k']:.2f} · 정밀도 {r['prec']:.2f} · 재현율 {r['rec']:.2f}")
        r = rep(yd, lx & pt); out.append(f"- (참고) 둘 다 예: κ {r['k']:.2f} · 정밀도 {r['prec']:.2f} · 재현율 {r['rec']:.2f}")
        out.append("\n## 낱말별 (개발: 맞힘 / 틀림 = 사람 예 / 사람 아니오)\n")
        from collections import Counter
        ok, bad = Counter(), Counter()
        for t, y in zip(Xd, yd):
            for h in lex_hits(t): (ok if y else bad)[h[2]] += 1
        for w in sorted(set(ok) | set(bad), key=lambda w: -(ok[w] + bad[w])): out.append(f"- {w}: {ok[w]} / {bad[w]}")
        out.append("\n## 놓친 사람 예 (사전 아니오 · TF-IDF 아니오)\n")
        for t, y, a, b in zip(Xd, yd, lx, pt):
            if y and not a and not b: out.append(f"- {t.replace(chr(10), ' ')[:80]}")
        json.dump(dict(C=best[1], th=best[2]), open("cache/hostile/lex_choice.json", "w"))
    else:
        ch = json.load(open("cache/hostile/lex_choice.json")); m = tfidf_model(ch["C"]).fit(Xd, yd); pt = m.predict_proba(Xt)[:, 1] >= ch["th"]; lx = np.array([lex(t) for t in Xt])
        out.append(f"# D142 갈등 적대 사전 · TF-IDF - 시험 {len(test)} (통과 판정, 한 번)\n\n통과 = 불관용 κ ≥ .61 · 견줌: D101 Qwen .57 · 옛 UnSmile .45\n")
        out.append("| 방법 | κ | 정밀도 | 재현율 | 사람 예 | 판정 예 |\n|---|---|---|---|---|---|")
        for nm, p in (("사전", lx), (f"TF-IDF (C {ch['C']} · 문턱 {ch['th']})", pt), ("사전 또는 TF-IDF", lx | pt)):
            r = rep(yt, p); out.append(f"| {nm} | {r['k']:.2f} | {r['prec']:.2f} | {r['rec']:.2f} | {r['n_y']} | {r['n_p']} |")
        tg = {}
        for x, p in zip(test, lx | pt):
            l = L[x["id"]]
            if l["intol"] == "y":
                for g in l.get("tg") or ["(없음)"]: a, b = tg.get(g, (0, 0)); tg[g] = (a + (not p), b + 1)
        out.append("\n대상 집단별 놓침 (사전 또는 TF-IDF, 사람 예 중 판정 아니오): " + " · ".join(f"{g} {a}/{b}" for g, (a, b) in tg.items()))
    s = "\n".join(out); print(s); open(f"docs/hostile_lex_report_{ph}.md", "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
