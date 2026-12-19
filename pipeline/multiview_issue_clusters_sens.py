# -*- coding: utf-8 -*-
"""D166 세부 값 민감도 (12/18, 제안): 군집 중심 개수의 반경 r x 덮기 문턱 별 이슈 순위가 얼마나 같은가.
python pipeline/multiview_issue_clusters_sens.py -> cache/landscape/multiview_issue_clusters_sens.json · docs/multiview_issue_clusters_sens_report.md
표본 (댓글 N 개 x 5 회) 은 이슈마다 한 번만 뽑고 모든 (r, 문턱) 칸이 같은 표본을 씀. LLM 없음."""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from scipy.stats import spearmanr
import multiview_conflict_field as CF
from issue_keywords import SRC_ALL, members

N, REP_ = int(os.getenv("SHAPE_N", 1000)), 5
RS, COVS, BASE = (0.35, 0.40, 0.45, 0.50, 0.55), (0.80, 0.90, 0.95), (0.45, 0.90)
OUT, REP = "cache/landscape/multiview_issue_clusters_sens.json", "docs/multiview_issue_clusters_sens_report.md"


def leader(S, r, cov, rng):
    unc = np.ones(len(S), bool); c = 0
    while unc.sum() > (1 - cov) * len(S):
        i = rng.choice(np.flatnonzero(unc)); unc &= ~(S[i] >= 1 - r); unc[i] = False; c += 1
    return c


def main():
    M = members("main"); rng = np.random.default_rng(CF.SEED); res = {}
    for nm, *_ in SRC_ALL:
        for iss in M[nm]:
            name = f"{nm[:2]} · {iss}"
            try: n, TX, ART, X, LK, DL, DT = CF.load(name, rng, set())
            except BaseException as e: print("건너뜀", name, repr(e)[:60]); continue
            X = np.asarray(X, float); X /= np.linalg.norm(X, axis=1, keepdims=True)
            if len(X) < N or len(np.unique(np.asarray(ART))) < 5: print("작음", name, len(X)); continue
            out = {f"{r}|{c}": [] for r in RS for c in COVS}
            for _ in range(REP_):
                x = X[rng.choice(len(X), N, replace=False)]; S = x @ x.T
                for r in RS:
                    for c in COVS: out[f"{r}|{c}"].append(leader(S, r, c, rng))
            res[name] = dict(n=int(len(X)), v={k: float(np.mean(v)) for k, v in out.items()}); print(name, flush=True)
    try: sh = json.load(open("cache/landscape/multiview_issue_shape.json", encoding="utf-8"))
    except FileNotFoundError: sh = {}
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ks = list(res); key = lambda r, c: f"{r}|{c}"
    vec = lambda r, c: [res[k]["v"][key(r, c)] for k in ks]
    rho = lambda a, b: spearmanr(a, b)[0]
    b = vec(*BASE)
    L = ["# D166 세부 값 민감도 (12/18, 제안 · 승인 전)", "",
         f"`python pipeline/multiview_issue_clusters_sens.py`. 이슈 {len(ks)} 개, 표본 {N} x {REP_} 회 (모든 칸 같은 표본). 기준 칸 = r {BASE[0]} · 덮기 {int(BASE[1]*100)}%.", "",
         "## 1. 기준 칸과의 순위 일치 (스피어만 ρ)", "", "| r \\ 덮기 | " + " | ".join(f"{int(c*100)}%" for c in COVS) + " |", "|---|" + "---|" * len(COVS)]
    for r in RS: L.append(f"| {r} | " + " | ".join(f"{rho(vec(r, c), b):.2f}" for c in COVS) + " |")
    L += ["", "## 2. 기존 쌍거리 (D158) 와 순위 일치", "", "| r \\ 덮기 | " + " | ".join(f"{int(c*100)}%" for c in COVS) + " |", "|---|" + "---|" * len(COVS)]
    pr = [sh.get(k, {}).get("pair") for k in ks]
    if all(p is not None for p in pr):
        for r in RS: L.append(f"| {r} | " + " | ".join(f"{rho(vec(r, c), pr):.2f}" for c in COVS) + " |")
    L += ["", "## 3. 이슈 크기 (전체 댓글 수) 와 순위 일치 - 0 에 가까울수록 크기 영향 없음", "", "| r \\ 덮기 | " + " | ".join(f"{int(c*100)}%" for c in COVS) + " |", "|---|" + "---|" * len(COVS)]
    nn = [res[k]["n"] for k in ks]
    for r in RS: L.append(f"| {r} | " + " | ".join(f"{rho(vec(r, c), nn):+.2f}" for c in COVS) + " |")
    L += ["", "## 4. 칸별 중심 개수 범위 (이슈 간 최소 ~ 최대, 최대 ÷ 최소)", "", "| r \\ 덮기 | " + " | ".join(f"{int(c*100)}%" for c in COVS) + " |", "|---|" + "---|" * len(COVS)]
    for r in RS: L.append(f"| {r} | " + " | ".join(f"{min(vec(r, c)):.0f} ~ {max(vec(r, c)):.0f} (x{max(vec(r, c))/min(vec(r, c)):.1f})" for c in COVS) + " |")
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", REP)


if __name__ == "__main__": main()
