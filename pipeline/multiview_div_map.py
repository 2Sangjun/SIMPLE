# -*- coding: utf-8 -*-
"""다양성 지도 (D166 화면): 지도 점마다 군집 중심 (갈래) 배정 -> cache/landscape/multiview_div_map.json
중심 = multiview_issue_clusters.py 와 같은 정의 (댓글 N 개 표본, 반경 r = 1 - cos 0.45 원으로 90% 덮을 때까지 리더 군집), D166 개정 (12/19): 다양성 대표값 = 실효 갈래 수 (Hill q=2, 역심슨, 표본 댓글을 가장 가까운 중심에 배정한 갈래 몫으로) 20회 평균 ± sd, 전체 갈래 수 (중심 개수) 는 보조. 지도에는 실효 갈래 수가 평균에 가장 가까운 회의 중심.
지도 점 전부를 가장 가까운 중심에 배정 (반경 밖이면 -1 = 덮지 않음). 임베딩은 지도 점 본문 (앞 160자) 으로 bge_comment_full.npz 에서 찾음
(지도 점 순서 = multiview_conflict_map_text.json, 시각 파일 없이도 돎). 댓글 N 개 미만 이슈는 값 없음 (다양성 칸과 같음).
python pipeline/multiview_div_map.py"""
import os, sys, json
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
import multiview_conflict_field as CF
from issue_keywords import SRC_ALL

N, REP, R, COVER = 1000, 20, 0.45, 0.9   # 실효 갈래 수는 회마다 흔들림이 커서 20회 (중심 개수 정의의 5회보다 많게)
OUT = "cache/landscape/multiview_div_map.json"


def leader(S, rng):
    unc = np.ones(len(S), bool); cs = []
    while unc.sum() > (1 - COVER) * len(S):
        i = rng.choice(np.flatnonzero(unc)); unc &= ~(S[i] >= 1 - R); unc[i] = False; cs.append(i)
    return cs


def q2(cnt):
    """실효 갈래 수 (Hill q=2, 역심슨) = 1 / Σ p², p = 갈래 몫. 무작위 두 댓글이 같은 갈래일 확률의 역수."""
    p = cnt[cnt > 0] / cnt.sum(); return float(1 / (p ** 2).sum())


def main():
    TXT = json.load(open("cache/landscape/multiview_conflict_map_text.json", encoding="utf-8")); out = {}
    for nm, ts, *_ in SRC_ALL:
        E = {}
        for T in ts:
            for t, a in CF.emb(T).items(): E.setdefault(CF.nz(t)[:160], a)
        for k, L in TXT.items():
            if not k.startswith(nm[:2]): continue
            if len(L) < N: print("작음", k, len(L)); continue
            X = np.asarray([E[t] for t in L], np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
            rng = np.random.default_rng(CF.SEED); runs, q2s = [], []
            for _ in range(REP):
                ix = rng.choice(len(X), N, replace=False); x = X[ix]; S = x @ x.T; cs = leader(S, rng)
                sc = S[:, cs]; gg = sc.argmax(1)[sc.max(1) >= 1 - R]; q2s.append(q2(np.bincount(gg, minlength=len(cs))))   # 표본 댓글을 가장 가까운 중심에 (반경 밖 제외)
                runs.append([int(ix[j]) for j in cs])
            mq, mk = float(np.mean(q2s)), float(np.mean([len(c) for c in runs]))
            C = runs[int(np.argmin([abs(v - mq) for v in q2s]))]   # 지도에 그릴 회 = 실효 갈래 수가 평균에 가장 가까운 회
            sim = X @ X[C].T; g = sim.argmax(1); g[sim.max(1) < 1 - R] = -1
            out[k] = {"q2_runs": [round(v, 2) for v in q2s], "c": C, "g": [int(v) for v in g], "q2": round(mq, 2), "q2_sd": round(float(np.std(q2s)), 2), "K": round(mk, 1), "K_sd": round(float(np.std([len(c) for c in runs])), 1),
                      "n": len(L), "cov": round(float((g >= 0).mean()), 3)}
            print(k, len(L), "실효", round(mq, 1), "±", round(float(np.std(q2s)), 1), "전체 갈래", mk, flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":")); print(OUT)


if __name__ == "__main__": main()
