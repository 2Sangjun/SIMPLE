# -*- coding: utf-8 -*-
"""파급력 이동 측정 (D157, 12/08): 이슈 안 댓글 이야기가 의미 공간에서 시간 따라 첫 중심에서 얼마나 번지나. 탐색 등급, 숫자 · 문턱은 승인 전.
python pipeline/multiview_spread_drift.py [순열 수=1000] -> docs/spread_drift_report.md · cache/landscape/multiview_issue_drift.json
쓰는 값 = 댓글 bge 임베딩 (위치 = 내용) 만. 공감 · 비공감은 안 씀. 댓글 시각순 같은 수 6 토막 (conflict_time_perm 과 같음).
이동 = 토막 b 의 중심 (정규화 임베딩 평균 -> 단위화) 과 첫 토막 중심의 코사인 거리, 2 ~ 6 토막 중 최대. 퍼짐 변화 = 토막 퍼짐 (1 - 평균 합벡터 길이) 의 첫 토막 대비 차이 절댓값 최대.
귀무 = 기사 시각 섞기 (기사마다 댓글 시각 중앙값을 다른 기사와 바꿔 통째로 옮김). p = (1 + 귀무 >= 관측) / (1 + 순열 수). 이슈마다 최대 12000 표본 (CF.load)."""
import os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
from datetime import datetime
import numpy as np
from scipy import sparse
import multiview_conflict_field as CF
from issue_keywords import SRC_ALL, members

NP = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; NB = 6; REP = "docs/spread_drift_report.md"; OUT = "cache/landscape/multiview_issue_drift.json"   # 화면 칸 (multiview_ui_data.py) 이 읽는 값


def stats(t, X, M):
    o = np.argsort(t, kind="stable"); b = np.empty(len(t), int); b[o] = np.minimum(NB - 1, np.arange(len(t)) * NB // len(t))
    S = sparse.csr_matrix((np.ones(len(t)), (b, np.arange(len(t)))), shape=(NB, len(t))) @ X       # 토막 합벡터
    n = np.bincount(b, minlength=NB); mean = S / n[:, None]; R = np.linalg.norm(mean, axis=1); C = mean / R[:, None]
    mv = 1 - C[1:] @ C[0]; sp = 1 - R
    return float(mv.max()), float(np.abs(sp[1:] - sp[0]).max()), mv, sp


def one(name, rng):
    n, TX, ART, X, LK, DL, DT = CF.load(name, rng, set())
    ok = np.array([bool(str(d)[:10].strip()) for d in DT]); X, ART = X[ok], np.asarray(ART)[ok]
    t = np.array([(datetime.fromisoformat(str(d)[:19].replace(" ", "T")) - datetime(2026, 1, 1)).total_seconds() / 60 for d in np.asarray(DT)[ok]])
    ua = np.unique(ART); med = np.array([np.median(t[ART == u]) for u in ua]); idx = {u: i for i, u in enumerate(ua)}; ai = np.array([idx[u] for u in ART])
    mv0, sp0, mv, sp = stats(t, X, None); null = np.zeros((NP, 2))
    for p in range(NP):
        pm = rng.permutation(len(ua)); a, b, _, _ = stats(t + (med[pm] - med)[ai], X, None); null[p] = a, b
    pv = [(1 + int((null[:, j] >= (mv0, sp0)[j]).sum())) / (1 + NP) for j in range(2)]
    days = (t.max() - t.min()) / 1440
    return dict(n=len(t), art=len(ua), days=days, mv=mv0, sp=sp0, mvs=mv, sps=sp, nm=null.mean(0), n95=np.percentile(null, 95, axis=0), p=pv)


def main():
    F = members("main"); rng = np.random.default_rng(7); L = []; R = {}
    for nm, *_ in SRC_ALL:
        for i in F[nm]:
            name = f"{nm[:2]} · {i}"
            try: R[name] = one(name, rng)
            except SystemExit: continue
            except Exception as e: print("건너뜀", name, repr(e)[:60]); continue
            r = R[name]; print(name, r["n"], r["art"], f"이동 {r['mv']:.4f} (귀무 {r['nm'][0]:.4f}) p={r['p'][0]:.3f} | 퍼짐 {r['sp']:.4f} (귀무 {r['nm'][1]:.4f}) p={r['p'][1]:.3f}", flush=True)
    L = ["# 파급력 이동 측정 (D157, 12/08, 탐색 · 숫자 문턱 승인 전)", "", f"`python pipeline/multiview_spread_drift.py`. 6 토막 · 순열 {NP} 회 · 귀무 = 기사 시각 섞기. 위치 (bge 임베딩) 만 사용.", "",
         "| 이슈 | 댓글 | 기사 | 기간 (일) | 이동 관측 | 귀무 평균 · 95% | **초과 이동 (대표)** | p | 퍼짐 변화 관측 | 귀무 평균 · 95% | p | 토막별 이동 (2 ~ 6) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        L.append(f"| {k} | {r['n']} | {r['art']} | {r['days']:.1f} | {r['mv']:.4f} | {r['nm'][0]:.4f} · {r['n95'][0]:.4f} | **{r['mv'] - r['nm'][0]:+.4f}** | {r['p'][0]:.3f} | {r['sp']:.4f} | {r['nm'][1]:.4f} · {r['n95'][1]:.4f} | {r['p'][1]:.3f} | {' '.join(f'{v:.3f}' for v in r['mvs'])} |")
    ps = np.array([r["p"][0] for r in R.values()]); L += ["", f"- 이동 p<.05 인 이슈 {(ps < .05).sum()} / {len(ps)}. 대표 = 초과 이동 (관측 - 귀무 평균, D157 개정 12/08): 귀무 평균이 이슈 크기에 따라 달라 비율은 이슈 간 비교에 쓰지 않음.", "", "초과 이동 순위 (p<.05 만 값을 올림, 아니면 '이동 없음'):", ""]
    L += [f"- {k}: {r['mv'] - r['nm'][0]:+.4f}" + ("" if r["p"][0] < .05 else " (이동 없음, p %.3f)" % r["p"][0]) for k, r in sorted(R.items(), key=lambda x: -(x[1]['mv'] - x[1]['nm'][0]))]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", REP)
    import json   # 화면용: 초과 이동 (대표) · p · 관측 이동 · 기간 · 댓글 · 기사
    json.dump({k: dict(excess=round(r["mv"] - r["nm"][0], 4), p=round(r["p"][0], 4), mv=round(r["mv"], 4), days=round(r["days"], 1), n=r["n"], art=r["art"]) for k, r in R.items()},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("저장", OUT)


if __name__ == "__main__":
    main()
