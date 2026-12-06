# -*- coding: utf-8 -*-
"""쟁점 굵기 민감도 (12/02): 쟁점 = D19 트리의 잎 (현재) vs 깊이 d 에서 자른 가지. 이슈 16개 복잡도 값 · 순위가 굵기에 따라 어떻게 변하나.
python pipeline/multiview_issue_depth.py   -> docs/multiview_issue_depth_report.md"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import multiview_resolution as MR
import multiview_issue as MI

LOAD = MR.load  # (D133 이후 MR.load 가 이미 깊이 2 컷, 이 실험은 MR.TREE_DEPTH 를 바꿔 씀)
DEPTH = [None]

def load(T):
    MR.TREE_DEPTH = DEPTH[0]; return LOAD(T)
MR.load = load; MI.MR.load = load

def run():
    F = MI.members("main"); out = {}
    for name, ts, EV, d0, d1 in MI.SRC_ALL:
        D, row, day = MI.combine(ts)
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row])
            out[f"{name[:2]} · {i}"] = (MR.value("복잡도 (이어짐)", idx, D), len(np.unique(D["g"][idx])))
    return out

if __name__ == "__main__":
    R = {}
    for d in [None, 3, 2, 1]:
        DEPTH[0] = d; R[d] = run(); print(d, {k: (round(x[0], 3) if x[0] is not None else None, x[1]) for k, x in R[d].items()}, flush=True)
    from scipy.stats import spearmanr
    ks = list(R[None]); L = ["# 쟁점 굵기 민감도 (12/02)", "", "복잡도(이어짐) 이슈 값 · 순위를 쟁점 굵기별로 (깊이 = 트리 깊이 컷, 없음 = 잎). 값(쟁점 수).", "",
        "| 이슈 | 잎 | 깊이 3 | 깊이 2 | 깊이 1 |", "|---|---|---|---|---|"]
    for k in ks: L.append(f"| {k} | " + " | ".join((f"{R[d][k][0]:.3f} ({R[d][k][1]})" if R[d][k][0] is not None else f"- ({R[d][k][1]})") for d in [None, 3, 2, 1]) + " |")
    L += ["", "잎 대비 순위상관 (Spearman, 값 있는 이슈끼리):", ""]
    for d in [3, 2, 1]:
        ok = [k for k in ks if R[None][k][0] is not None and R[d][k][0] is not None]
        rho = spearmanr([R[None][k][0] for k in ok], [R[d][k][0] for k in ok])[0]; L.append(f"- 깊이 {d}: ρ = {rho:.2f} (이슈 {len(ok)})")
    open("docs/multiview_issue_depth_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[-5:]))
