"""이슈 단위 갈등 대표 값 (D162): 지도 갈등 (댓글마다 다른 기사 이웃 K 개의 2·min(L,D)÷(L+D), 이웃 반응 합 < MIN_LOC 은 뺌) 의 댓글 평균.
python pipeline/multiview_issue_conflict.py -> cache/landscape/multiview_issue_conflict.json · docs/multiview_issue_conflict_report.md
LLM 없음. 크기는 안 섞음 (반응 크기 축이 따로 담음). 비교용: B = 이슈 전체 합 한 번, C = 옛 Σmin÷Σ합 ×2 (폐기).
"""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from scipy.stats import spearmanr
import multiview_conflict_field as F
from issue_keywords import SRC_ALL, members

OUT = "cache/landscape/multiview_issue_conflict.json"; REP = "docs/multiview_issue_conflict_report.md"


def main():
    M = members("main"); rng = np.random.default_rng(F.SEED); res = {}
    for nm, *_ in SRC_ALL:
        for iss in M[nm]:
            name = f"{nm[:2]} · {iss}"
            try: n, TX, ART, X, LK, DL, DT = F.load(name, rng, set())
            except BaseException as e: print("건너뜀", name, repr(e)[:60]); continue
            NB = F.cross_nb(X, ART, F.K); _, c = F.field(NB, LK, DL); ok = ~np.isnan(c); t = LK + DL
            if not ok.any(): continue
            res[name] = dict(n=int(n), valid=float(ok.mean()), A=float(c[ok].mean()),
                             B=float(2 * min(LK.sum(), DL.sum()) / max(t.sum(), 1)), C=float(2 * np.minimum(LK, DL).sum() / max(t.sum(), 1)),
                             size=float(np.log1p(t).mean()))
            print(name, res[name], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ks = sorted(res, key=lambda k: -res[k]["A"]); r = {j: [res[k][j] for k in ks] for j in ("A", "B", "C", "size")}
    L = ["# 이슈 단위 갈등 대표 (D162)", "", f"`python pipeline/multiview_issue_conflict.py`. 대표 A = 댓글마다 이웃 {F.K} 개 (다른 기사) 갈등 2·min(L,D)÷(L+D) 의 평균, 이웃 반응 합 < {F.MIN_LOC} 은 뺌. B = 이슈 전체 합 한 번, C = 옛 Σmin÷Σ합 ×2 (폐기). 이슈 {len(ks)} 개.", "",
         "| 이슈 | 댓글 | 유효 몫 | **A** | B | C | 반응 크기 (평균 log) |", "|---|---|---|---|---|---|---|"]
    for k in ks: v = res[k]; L.append(f"| {k} | {v['n']} | {v['valid']:.2f} | **{v['A']:.3f}** | {v['B']:.3f} | {v['C']:.3f} | {v['size']:.2f} |")
    L += ["", "순위 상관 (스피어만): " + " · ".join(f"{j} ↔ 크기 {spearmanr(r[j], r['size'])[0]:.2f}" for j in "ABC") + f" · A ↔ B {spearmanr(r['A'], r['B'])[0]:.2f} · A ↔ C {spearmanr(r['A'], r['C'])[0]:.2f}"]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__": main()
