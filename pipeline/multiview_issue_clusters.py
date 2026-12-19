# -*- coding: utf-8 -*-
"""다양성 후보 2 (12/17, 제안 · D 번호 없음, 승인 전): 이슈 댓글이 '몇 갈래' 로 나뉘나 = 같은 반경으로 덮는 데 필요한 중심 개수.
python pipeline/multiview_issue_clusters.py -> cache/landscape/multiview_issue_clusters.json · docs/multiview_issue_clusters_report.md
이슈마다 댓글 N 개 무작위 표본 x 반복 (multiview_issue_shape.py 와 같은 표본 틀, 크기 통제).
  중심 개수 = 반경 r (1-cos) 안에 댓글의 90% 가 들 때까지 아직 안 덮인 댓글 하나를 중심으로 뽑아 반경 안을 덮는 일을 되풀이한 횟수 (리더 군집, 반경 절대값 고정 -> 이슈 간 비교 가능).
  r = 0.45 (기본) · 0.50 (거친). 고정 K KMeans 의 유효 군집 수는 이슈 간 14.2 ~ 15.0 (K=16) 으로 거의 안 갈려 (표본 오차와 비슷) 버림.
비교: 기존 쌍거리 (multiview_issue_shape.json 의 pair). LLM 없음."""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from scipy.stats import spearmanr
import multiview_conflict_field as CF
from issue_keywords import SRC_ALL, members

N, REP_, KS, COVER = int(os.getenv("SHAPE_N", 1000)), 5, (0.45, 0.50), 0.9
OUT, REP = "cache/landscape/multiview_issue_clusters.json", "docs/multiview_issue_clusters_report.md"


def leader(S, r, rng):
    unc = np.ones(len(S), bool); c = 0
    while unc.sum() > (1 - COVER) * len(S):
        i = rng.choice(np.flatnonzero(unc)); unc &= ~(S[i] >= 1 - r); unc[i] = False; c += 1
    return c


def one(X, rng):
    out = {r: [] for r in KS}
    for _ in range(REP_):
        x = X[rng.choice(len(X), N, replace=False)]; S = x @ x.T
        for r in KS: out[r].append(leader(S, r, rng))
    return {r: dict(n=float(np.mean(v)), sd=float(np.std(v))) for r, v in out.items()}


def main():
    M = members("main"); rng = np.random.default_rng(CF.SEED); res = {}
    for nm, *_ in SRC_ALL:
        for iss in M[nm]:
            name = f"{nm[:2]} · {iss}"
            try: n, TX, ART, X, LK, DL, DT = CF.load(name, rng, set())
            except BaseException as e: print("건너뜀", name, repr(e)[:60]); continue
            X = np.asarray(X, float); X /= np.linalg.norm(X, axis=1, keepdims=True)
            if len(X) < N or len(np.unique(np.asarray(ART))) < 5: print("작음", name, len(X)); continue
            res[name] = dict(n=int(len(X)), K=one(X, rng)); print(name, json.dumps(res[name]["K"])[:200], flush=True)
    try: sh = json.load(open("cache/landscape/multiview_issue_shape.json", encoding="utf-8"))
    except FileNotFoundError: sh = {}
    for k, r in res.items(): r["pair"] = (sh.get(k) or {}).get("pair")
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    R1, R2 = KS
    ks = sorted(res, key=lambda k: -res[k]["K"][R1]["n"])
    def rho(f, g):
        z = [(f(res[k]), g(res[k])) for k in res if res[k].get("pair") is not None]
        return spearmanr([a for a, _ in z], [b for _, b in z])[0] if len(z) > 3 else float("nan")
    L = ["# 다양성 후보 2: 댓글을 덮는 중심 개수 (12/17, 제안 · 승인 전)", "",
         f"`python pipeline/multiview_issue_clusters.py`. 이슈마다 댓글 {N} 개 표본 x {REP_} 회. 중심 개수 = 반경 r (1-cos) 안에 댓글 {int(COVER*100)}% 가 들 때까지 필요한 중심 수 (리더 군집, r 고정 -> 이슈 간 비교). 많을수록 이야기가 여러 갈래.", "",
         f"| 이슈 | 댓글 | **중심 개수 (r={R1})** | ± | 중심 개수 (r={R2}) | ± | 기존 쌍거리 |", "|---|---|---|---|---|---|---|"]
    for k in ks:
        r = res[k]; a, b = r["K"][R1], r["K"][R2]; pr = "-" if r["pair"] is None else f"{r['pair']:.3f}"
        L.append(f"| {k} | {r['n']} | **{a['n']:.0f}** | {a['sd']:.0f} | {b['n']:.0f} | {b['sd']:.0f} | {pr} |")
    L += ["", "순위 상관 (스피어만, 이슈 간): r={} ↔ 쌍거리 {:.2f} · r={} ↔ 쌍거리 {:.2f} · r={} ↔ r={} {:.2f}".format(
        R1, rho(lambda r: r["K"][R1]["n"], lambda r: r["pair"]), R2, rho(lambda r: r["K"][R2]["n"], lambda r: r["pair"]), R1, R2,
        spearmanr([res[k]["K"][R1]["n"] for k in res], [res[k]["K"][R2]["n"] for k in res])[0])]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", REP)


if __name__ == "__main__": main()
