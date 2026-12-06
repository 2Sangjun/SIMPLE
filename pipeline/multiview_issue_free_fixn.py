# -*- coding: utf-8 -*-
"""복잡도 크기 효과 재측정 (12/02, D135 뒤): 같은 기사 수 N 으로 이슈마다 기사를 R 번 뽑아(복원 없음) 현재 복잡도와 쟁점 없는 세 값을 다시 잰다.
N 을 넘는 이슈만 참가. 이슈 사이 순위상관은 평균값으로, 크기 효과는 N 이 커질 때 값의 변화로 본다.
python pipeline/multiview_issue_free_fixn.py -> docs/multiview_issue_free_fixn_report.md"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import multiview_issue as MI, multiview_resolution as MR
from multiview_issue_free import free

NS = [30, 60, 120]; R = 30

if __name__ == "__main__":
    F = MI.members("main"); rg = np.random.default_rng(202); IS = {}
    for name, ts, EV, d0, d1 in MI.SRC_ALL:
        D, row, day = MI.combine(ts)
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row]); IS[f"{name[:2]} · {i}"] = (idx, D)
    nm = ["현재 복잡도", "평균 쌍 거리", "Vendi / n", "이웃 거리"]; L = ["# 복잡도 크기 효과 - 같은 기사 수로 다시 재기 (12/02)", "", f"이슈마다 기사 N 개를 {R} 번 뽑아(복원 없음) 평균. 이슈 기사 수 < N 이면 뺌.", ""]
    for N in NS:
        res = {}
        for k, (idx, D) in IS.items():
            if len(idx) < N: continue
            vs = []
            for _ in range(R):
                s = rg.choice(idx, N, replace=False); c = MR.value("복잡도 (이어짐)", s, D)
                if c is None: continue
                vs.append((c, *free(D["X"][s])))
            if vs: res[k] = np.array(vs).mean(0)
        ks = list(res); L += [f"## N = {N} (이슈 {len(ks)} 개)", "", "| 이슈 | " + " | ".join(nm) + " |", "|---|---|---|---|---|"]
        for k in ks: L.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in res[k]) + " |")
        if len(ks) >= 4:
            M = np.array([res[k] for k in ks]); L += ["", "현재 복잡도와 순위상관: " + " · ".join(f"{nm[j]} {spearmanr(M[:, 0], M[:, j])[0]:.2f}" for j in range(1, 4)), ""]
        IS_res = res; globals().setdefault("ALL", {})[N] = res
    ks = [k for k in ALL[NS[0]] if all(k in ALL[n] for n in NS)]
    L += ["## 크기 효과 - N 30 → 120 값 변화 (같은 이슈, 평균)", "", "| 이슈 | " + " | ".join(nm) + " |", "|---|---|---|---|---|"]
    for k in ks: L.append(f"| {k} | " + " | ".join(f"{ALL[NS[-1]][k][j] - ALL[NS[0]][k][j]:+.3f}" for j in range(4)) + " |")
    if ks:
        L += ["", "이슈 평균 변화: " + " · ".join(f"{nm[j]} {np.mean([ALL[NS[-1]][k][j] - ALL[NS[0]][k][j] for k in ks]):+.3f}" for j in range(4))]
    open("docs/multiview_issue_free_fixn_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
