# -*- coding: utf-8 -*-
"""D140 파급력 = 기사 임베딩 덩어리 수. 이슈마다 기사 24 개 뽑아 (복원 없음) bge-m3 임베딩 평균 연결 군집 (코사인 거리 0.3) -> 실효 덩어리 수 exp(엔트로피), 10 번 평균 (씨앗 고정).
카드 docs/measure_card_spread_count_draft.md. python pipeline/multiview_issue_topics.py -> cache/landscape/multiview_issue_topics.json {이슈: 값}"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import multiview_issue as MI
from multiview_topic_count_check import clus, NA, DRAWS

THR = 0.3; OUT = "cache/landscape/multiview_issue_topics.json"


K_T = 24; WMAX = 1e9   # 시간 줄: 시간으로 가장 가까운 기사 24 건 (= 주제 수 값과 같은 기사 수) 의 덩어리 수. 창 폭 96 h 넘으면 점 없음 (기사 수가 같아야 값끼리 견줄 수 있음)
OUT_T = "cache/landscape/multiview_issue_topics_time.json"


def time_series():
    """파급력 주제 수 시간 줄 {이슈: {pts: [{t, v, W, n}], W}}: 3 h 간격 점마다 시각이 가까운 기사 24 건을 같은 군집 (코사인 0.3) 으로 센 실효 덩어리 수. 구간 없음 (lo = hi = v), 점 사이 창이 겹침."""
    import multiview_issue_time as MT
    from datetime import timedelta
    F = MI.members("main"); res = {}
    for name, ts, *_ in MI.SRC_ALL:
        D, row, ref = MT.combine_h(ts)
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row])
            if len(idx) < K_T: continue
            h = D["h"][idx]; X = D["X"][idx]; g = np.arange(np.floor(h.min() / 3) * 3, h.max() + 3, 3); pts = []
            for c in g:
                d = np.abs(h - c); o = np.argsort(d, kind="stable")[:K_T]; w = 2 * float(d[o].max())
                if w > WMAX: continue
                x = clus(X[o], THR)
                if x is None: continue
                pts.append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), v=float(x), lo=float(x), hi=float(x), n=K_T, W=max(12, int(np.ceil(w)))))
            res[f"{name[:2]} · {i}"] = dict(readable=True, Rt=None, W=48, pts=pts); print(name[:2], i, len(pts), flush=True)
    json.dump(res, open(OUT_T, "w", encoding="utf-8"), ensure_ascii=False); print("저장", OUT_T, len(res))


def main():
    if "--time" in sys.argv: return time_series()
    F = MI.members("main"); rg = np.random.default_rng(140); out = {}
    for name, ts, *_ in MI.SRC_ALL:
        D, row, day = MI.combine(ts)
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row])
            if len(idx) < NA: continue
            X = D["X"][idx]; out[f"{name[:2]} · {i}"] = float(np.mean([clus(X[rg.choice(len(idx), NA, replace=False)], THR) for _ in range(DRAWS)])); print(name[:2], i, len(idx), round(out[f"{name[:2]} · {i}"], 2), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False); print("저장", OUT, len(out))


if __name__ == "__main__":
    main()
