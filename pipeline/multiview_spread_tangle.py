# -*- coding: utf-8 -*-
"""
D104 파급력 · 복잡도 (엉킴) - 설계 docs/pipeline_gates.md D104 (결과 전 커밋 78d65d2)
-> {SPLIT}/multiview_spread_tangle.json · docs/multiview_spread_tangle_report.md   (요청 없음, LLM 없음)

파급력 = 평균 키워드 거리 R̄ × 거리 무게 유효 갈래 수 exp(H(m)), m_i = 쟁점 i 기사 R 합 ÷ 전체 R 합
엉킴  ① 내용 = 1 − 평균 실루엣 (기사 bge 코사인, 쟁점 이름표)  ② 사람 = Σ(계정이 댓글 단 쟁점 수 − 1) ÷ 쟁점 이름표 섞기 100 번 평균
주제 단위 + 시간 창 (6 시간마다 ±12 시간, 창 기사 5 이상 · 쟁점 2 이상). 변별 = 창 단위 파급력 ↔ 내용 엉킴 (주제 안 순위 ρ)
python pipeline/multiview_spread_tangle.py
"""
import json, os, sys, zlib
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import axes as AX
import topics
from ref_sections import topic_emb
from ref_levels import REF
from social_mbti import clean
from multiview_raw import rows, ok
from multiview_coherence import within_rank, STEP, HALF, MINA

SPLIT = AX.SPLIT; NPERM = 100


import baseline
_ZR = baseline.article_matrix(SPLIT)                      # 비교군 기사 (기준 말뭉치 없으면 이 자료의 기사, baseline.py)
_D = 1 - _ZR @ _ZR.T; REF_PAIR = float(_D[np.triu_indices(len(_D), 1)].mean()); del _D   # 비교군 기사 쌍 평균 코사인 거리


def disperse(X, R):
    """R 무게 기사 쌍 거리 ÷ 비교군 쌍 거리 (D105)"""
    D = 1 - X @ X.T; W = np.outer(R, R); np.fill_diagonal(W, 0)
    return float((W * D).sum() / W.sum() / REF_PAIR) if W.sum() > 0 else None


def spread(R, g, k):
    m = np.bincount(g, weights=R, minlength=k); m = m / m.sum(); nz = m[m > 0]
    br = float(np.exp(-(nz * np.log(nz)).sum())); rb = float(R.mean())
    return dict(spread=rb * br, r_mean=rb, branches=br)


def silhouette(X, g):
    """코사인 거리 실루엣 평균 (쟁점 하나뿐인 기사는 0)"""
    D = 1 - X @ X.T; s = []
    labs = np.unique(g)
    if len(labs) < 2: return None
    for i in range(len(g)):
        same = (g == g[i]); same[i] = False
        if not same.any(): s.append(0.0); continue
        a = D[i, same].mean(); b = min(D[i, g == l].mean() for l in labs if l != g[i])
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(s))


def people(acc_arts, art_g, rg):
    """Σ(계정의 쟁점 수 − 1) 실제 ÷ 이름표 섞기 평균"""
    arts = list(art_g); lab = np.array([art_g[a] for a in arts]); pos = {a: i for i, a in enumerate(arts)}
    multi = [[pos[a] for a in s if a in pos] for s in acc_arts.values()]; multi = [x for x in multi if len(x) >= 2]
    def S(L): return sum(len(set(L[x])) - 1 for x in multi)
    obs = S(lab); null = [S(rg.permutation(lab)) for _ in range(NPERM)]
    return dict(people=obs / np.mean(null) if np.mean(null) else None, obs=int(obs), null=float(np.mean(null)), n_multi=len(multi))


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; out = dict(rule="D104", topic={}, win={})
    for T in order:
        v = topics.load()[T]; B = AX.J(T, "base"); A = B["articles"]; k = int(B["issues"]["k"]); E = topic_emb(T)
        keep = [i for i, a in enumerate(A) if int(a.get("g", -1)) >= 0 and np.isfinite(float(a["R"])) and a["u"] in E]
        A = [A[i] for i in keep]; g = np.array([int(a["g"]) for a in A]); R = np.array([float(a["R"]) for a in A]); h = np.array([float(a["h"]) for a in A])
        X = np.array([E[a["u"]] for a in A], "float32"); X /= np.linalg.norm(X, axis=1, keepdims=True)
        rg = np.random.default_rng([104, zlib.crc32(T.encode())])
        # 사람: 계정 → 댓글 단 기사
        sp = spread(R, g, k); ds = disperse(X, R)
        o = dict(n=len(A), k=k, r_mean=sp["r_mean"], disperse=ds, spread=sp["r_mean"] * ds, branches_d104=sp["branches"], spread_d104=sp["spread"], content=1 - silhouette(X, g))
        out["topic"][T] = o
        print(f"{T}: 파급력 {o['spread']:.3f} (R̄ {o['r_mean']:.2f} × 흩어짐 {o['disperse']:.3f}) · 내용 엉킴 {o['content']:.3f} · (D104 갈래 {o['branches_d104']:.1f})")
        W = []
        for c in np.arange(0, h.max() + STEP, STEP):
            w = np.abs(h - c) <= HALF
            if w.sum() < MINA or len(np.unique(g[w])) < 2: continue
            rm = float(R[w].mean()); ds = disperse(X[w], R[w]); ct = silhouette(X[w], g[w])
            W.append(dict(t=float(c), day=int(c // 24), n=int(w.sum()), spread=None if ds is None else rm * ds, r_mean=rm, disperse=ds, content=None if ct is None else 1 - ct, n_issues=int(len(np.unique(g[w])))))
        out["win"][T] = W
    KS = ["spread", "r_mean", "disperse", "content", "n_issues"]; Rr = within_rank(out["win"], KS)
    M = np.array([[r["r_" + q] for q in KS] for r in Rr], float); M = M[np.isfinite(M).all(1)]
    rho = spearmanr(M).statistic
    out["discr"] = dict(n=int(len(M)), names=["파급력", "R̄", "흩어짐", "내용 엉킴", "창 쟁점 수"], rho=np.asarray(rho).round(3).tolist())
    print("창", len(M), "순위 ρ:\n", np.asarray(rho).round(2))
    # D102 결과와 견줌: 참여도 · 갈등 대표와의 변별은 multiview_coherence 창 대표로 (여기선 둘만)
    import text_basis                     # D149: 글 기준 (본문 / 제목 / 섞임) 과 제목 기반 표시를 결과에 싣는다
    out["text_basis"] = {T: dict(text_basis.of(T), labels=text_basis.labels(T)) for T in order}
    json.dump(clean(out), open(f"{SPLIT}/multiview_spread_tangle.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# D104 · D105 파급력 · 복잡도 (엉킴)", "", "`python pipeline/multiview_spread_tangle.py` 가 만든다 - 손으로 고치지 말 것. 규칙 = [pipeline_gates.md](pipeline_gates.md) D104 (78d65d2) · D105 (016aed4, 결과 전 커밋).", "",
         f"흩어짐 눈금: 비교군 뉴스 기사 쌍 평균 코사인 거리 {REF_PAIR:.3f} = 1", "",
         "| 주제 | 기사 · 쟁점 | **파급력** (D105) | 평균 키워드 거리 R̄ | 흩어짐 | 내용 엉킴 (1 − 실루엣) | (D104 갈래 수 · 파급력 - 기록) |", "|---|---|---|---|---|---|---|"]
    for T, o in out["topic"].items():
        L.append(f"| {T} | {o['n']} · {o['k']} | **{o['spread']:.3f}** | {o['r_mean']:.2f} | {o['disperse']:.3f} | {o['content']:.3f} | {o['branches_d104']:.1f} · {o['spread_d104']:.2f} |")
    d = out["discr"]; L += ["", f"## 변별 - 시간 창 {d['n']} 개, 주제 안 순위 스피어만 (|ρ| > .70 ⚠)", "", "| | " + " | ".join(d["names"]) + " |", "|---|" + "---|" * len(d["names"])]
    for i, a in enumerate(d["names"]): L.append(f"| {a} | " + " | ".join(f"{d['rho'][i][j]:+.2f}{' ⚠' if i != j and abs(d['rho'][i][j]) > .70 else ''}" for j in range(len(d["names"]))) + " |")
    L += ["", "읽기: 파급력 = R̄ (1 = 아무 기사만큼 키워드에서 멂) × 흩어짐 (멀리 간 기사끼리 서로 떨어진 정도, 1 = 아무 기사 둘만큼). 사람 엉킴은 뺌 (가린 ID). 쟁점은 같은 임베딩을 묶어 만든 것이라 실루엣이 위로 기울고 (내용 엉킴은 아래로) 주제끼리 견줄 때만 읽음 · 쟁점 수가 다르면 실루엣도 달라짐 (지방선거 6 · 부캉이 · 북한 25)"]
    open("docs/multiview_spread_tangle_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
