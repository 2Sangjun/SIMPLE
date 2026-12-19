# -*- coding: utf-8 -*-
"""정서 표현 비교 (12/19, D164 결정용): 4x4 히트맵 칸 몫 vs 쾌-불쾌 x 각성 연속 밀도, 같은 댓글 · 같은 잣대.
python pipeline/emotion_form_compare.py -> docs/emotion_form_compare_report.md
잣대: 이슈 댓글 반쪽 (n/2) 의 분포가 전체 평균 분포와 떨어진 JS 거리 vs 전체에서 같은 수를 무작위로 뽑았을 때의 거리 (20회).
'갈린다' = 이슈 거리 중앙값이 무작위 거리 95% 선을 넘음. 배수 = 이슈 거리 중앙값 / 무작위 거리 중앙값.
LLM 없음. 댓글 원문은 저장 안 함."""
import os, sys, pickle
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
import emotion_heatmap_try as H
import emotion_va_try as VA
import topics
from issue_keywords import SRC_ALL, members
from multiview_raw import rows, ok

REP = 20


def main():
    m = pickle.load(open("cache/landscape/kote_model.pkl", "rb")); vec, clf, labs = m["vec"], m["clf"], m["labs"]
    V, A, keep = VA.coords(labs)
    Wc = np.vstack([e.coef_[0] for e in clf.estimators_]).T; bc = np.array([e.intercept_[0] for e in clf.estimators_])
    proba = lambda X: 1 / (1 + np.exp(-(np.asarray(X @ Wc) + bc)))   # OneVsRest 다중 라벨 = 감정마다 시그모이드 (predict_proba 와 같은 식, sklearn 버전 차이 우회)
    cell = np.zeros((len(labs), 16)); cols = {1: 0, 2: 1, 4: 2, 5: 3}   # 4x4: 중립 열 (3) 삭제
    for j, l in enumerate(labs):
        if l in H.GRID and H.GRID[l][0] in cols: cell[j, cols[H.GRID[l][0]] * 4 + H.GRID[l][1] - 1] = 1
    F = members("main"); rng = np.random.default_rng(0); res = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        per = {}   # URL 기준 첫 등장만 (combine_h 의 중복 제거와 같음, 시각 파일 없이)
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                u = x.get("u", "").split("?")[0]
                if not u or u in per: continue
                per[u] = [" ".join(c["text"].split()) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for iss, v in F[name].items():
            T = [t for u in dict.fromkeys(v) for t in per.get(u, [])]
            if len(T) < 300: continue
            if len(T) > VA.NMAX: T = [T[i] for i in rng.choice(len(T), VA.NMAX, replace=False)]
            P = proba(vec.transform(T)); W = P[:, keep] / P[:, keep].sum(1, keepdims=True)
            C = P @ cell; C = C / C.sum(1, keepdims=True)   # 댓글마다 16 칸 몫
            res[f"{name[:2]} · {iss}"] = (W @ V[keep], W @ A[keep], C); print(name, iss, len(T), flush=True)
    ks = list(res)
    pv = np.concatenate([res[k][0] for k in ks]); pa = np.concatenate([res[k][1] for k in ks]); pc = np.concatenate([res[k][2] for k in ks])
    poolD, poolC = VA.dens(pv, pa), pc.mean(0)
    form = {"히트맵 (4x4 칸 몫)": lambda ix, src: (src[2][ix].mean(0), poolC),
            "연속 밀도 (40x40)": lambda ix, src: (VA.dens(src[0][ix], src[1][ix]), poolD)}
    allsrc = (pv, pa, pc); out = {f: {} for f in form}
    for f, fn in form.items():
        for k in ks:
            n = len(res[k][0]); h = n // 2
            obs = [VA.js(*fn(rng.permutation(n)[:h], res[k])) for _ in range(REP)]
            nul = [VA.js(*fn(rng.choice(len(pv), h, replace=False), allsrc)) for _ in range(REP)]
            out[f][k] = (np.median(obs), np.median(nul), np.quantile(nul, .95))
    L = ["# 정서 표현 비교: 히트맵 vs 연속 밀도 (12/19, D164 결정용)", "",
         f"`python pipeline/emotion_form_compare.py`. 같은 댓글 (이슈당 최대 {VA.NMAX}), 같은 KOTE 확률. 이슈 댓글 반쪽의 분포가 16 이슈 합친 분포와 떨어진 JS 거리를, 합친 댓글에서 같은 수를 무작위로 뽑은 거리와 견줌 ({REP}회). "
         "**배수** = 이슈 거리 중앙값 ÷ 무작위 거리 중앙값, **갈림** = 이슈 거리 중앙값 > 무작위 95% 선. 연속 좌표는 아직 칸 번호 임시 좌표 (박인조 · 민경환 실수 좌표 전).", "",
         "| 이슈 | 댓글 | " + " | ".join(f"{f} 배수 · 갈림" for f in form) + " |", "|---|---|" + "---|" * len(form)]
    for k in ks:
        L.append(f"| {k} | {len(res[k][0])} | " + " | ".join(f"{out[f][k][0] / out[f][k][1]:.1f} · {'O' if out[f][k][0] > out[f][k][2] else '-'}" for f in form) + " |")
    L += ["", "| 표현 | 갈리는 이슈 수 | 배수 중앙값 |", "|---|---|---|"]
    for f in form:
        r = [out[f][k][0] / out[f][k][1] for k in ks]; L.append(f"| {f} | {sum(out[f][k][0] > out[f][k][2] for k in ks)} / {len(ks)} | {np.median(r):.1f} |")
    from scipy.stats import spearmanr
    f1, f2 = list(form); rho = spearmanr([out[f1][k][0] / out[f1][k][1] for k in ks], [out[f2][k][0] / out[f2][k][1] for k in ks])[0]
    L += ["", f"두 표현의 이슈 배수 순위 상관 ρ = {rho:.2f}."]
    open("docs/emotion_form_compare_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
