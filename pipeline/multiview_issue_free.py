# -*- coding: utf-8 -*-
"""복잡도 - 쟁점 없이 기사만으로 (12/02, 비교용). 이슈 16개에서 세 값을 현재 복잡도(이어짐, D107) 와 견준다.
 평균 쌍 거리 = 기사끼리 1-cos 평균 (Rao 이차 엔트로피, 기사 하나 = 한 종류) · Vendi 점수 / n = 유사도 행렬 고유값 엔트로피의 지수 ÷ n (서로 다른 기사 실효 몫) ·
 이웃 거리 = 기사마다 가장 가까운 10개와의 1-cos 평균의 평균.
python pipeline/multiview_issue_free.py -> docs/multiview_issue_free_report.md"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import multiview_issue as MI

K = 10

def free(X):
    n = len(X); s = X.sum(0); mp = 1 - (float(s @ s) - n) / (n * (n - 1))
    ev = np.clip(np.linalg.eigvalsh(X @ X.T / n), 1e-12, None); ev = ev / ev.sum(); vend = float(np.exp(-(ev * np.log(ev)).sum()) / n)
    S = X @ X.T; np.fill_diagonal(S, -np.inf); k = min(K, n - 1); nb = 1 - np.sort(S, axis=1)[:, -k:]
    return mp, vend, float(nb.mean())

if __name__ == "__main__":
    F = MI.members("main"); cur = json.load(open("cache/landscape/multiview_issue.json", encoding="utf-8")); R = {}
    for name, ts, EV, d0, d1 in MI.SRC_ALL:
        D, row, day = MI.combine(ts)
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row]); key = f"{name[:2]} · {i}"
            R[key] = (len(idx), len(np.unique(D["g"][idx])), cur[key]["vals"]["복잡도"], *free(D["X"][idx]))
    ks = list(R); nm = ["평균 쌍 거리", "Vendi / n", "이웃 거리"]
    L = ["# 복잡도 - 쟁점 없이 기사만으로 (12/02, 비교)", "", "| 이슈 | 기사 | 쟁점(깊이 2) | 현재 복잡도 | " + " | ".join(nm) + " |", "|---|---|---|---|---|---|---|"]
    for k in ks: n, q, c, a, b, d = R[k]; L.append(f"| {k} | {n} | {q} | {c:.3f} | {a:.3f} | {b:.3f} | {d:.3f} |")
    L += ["", "순위상관 (Spearman, 이슈 16개):", "", "| | 현재 복잡도 | 기사 수 | 쟁점 수 |", "|---|---|---|---|"]
    cols = {"현재": [R[k][2] for k in ks], "n": [R[k][0] for k in ks], "q": [R[k][1] for k in ks]}
    for j, t in enumerate(nm):
        x = [R[k][3 + j] for k in ks]; L.append(f"| {t} | {spearmanr(x, cols['현재'])[0]:.2f} | {spearmanr(x, cols['n'])[0]:.2f} | {spearmanr(x, cols['q'])[0]:.2f} |")
    L.append(f"| (현재 복잡도) | 1 | {spearmanr(cols['현재'], cols['n'])[0]:.2f} | {spearmanr(cols['현재'], cols['q'])[0]:.2f} |")
    mt = np.array([[R[k][3 + a] for k in ks] for a in range(3)]); L += ["", "세 값끼리: 쌍거리~Vendi %.2f · 쌍거리~이웃 %.2f · Vendi~이웃 %.2f" % (spearmanr(mt[0], mt[1])[0], spearmanr(mt[0], mt[2])[0], spearmanr(mt[1], mt[2])[0])]
    open("docs/multiview_issue_free_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
