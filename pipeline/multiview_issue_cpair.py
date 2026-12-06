# -*- coding: utf-8 -*-
"""D145 복잡도 = 댓글 쌍거리 (기사 방향 뺌). 이슈마다 댓글 (20 자 이상) 150 개를 뽑아 자기 기사 방향 성분을 빼고 다시 단위로 맞춘 뒤 쌍 1 − cos 평균, 10 번 뽑은 평균.
점검 docs/spread_complexity_check_report.md (기사 수 순위상관 -.08, 댓글 수 .00). python pipeline/multiview_issue_cpair.py -> cache/landscape/multiview_issue_cpair.json {이슈: 값}"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import multiview_issue as MI
from multiview_spread_cx_check import load_comments, cm_metrics

OUT = "cache/landscape/multiview_issue_cpair.json"


W0 = int(os.environ.get("SIMPLE_W0", 12)); MINC_T = 2; WS_T = tuple(w for w in (12, 24, 48, 96, 192, 384, 768, 1536) if w >= W0); OUT_T = "cache/landscape/multiview_issue_cpair_time" + ("" if W0 == 12 else f"_w{W0}") + ".json"   # 시간 줄: 시각 창 안 댓글 전부 (쌍이 정의되는 2 개 이상), 창은 12 h 부터 넓힘


def pdist_boot(V, w):
    """다시 뽑기 한 번 = 댓글을 중복 허용으로 다시 뽑은 것 (w = 댓글마다 뽑힌 횟수). 같은 댓글끼리의 쌍은 빼고 센 쌍 평균 거리 (이슈 간 비교의 '기사 다시 뽑기' 와 같은 방식)."""
    s = (w[:, None] * V).sum(0); sw = w.sum(); q = (w * w).sum()
    return 1 - (float(s @ s) - q) / (sw * sw - q)


def time_series():
    """복잡도 댓글 쌍거리 시간 줄: 3 h 간격 점마다 댓글 작성 시각이 가까운 댓글 150 개 (20 자 이상 · 1 단) 의 기사 방향 뺀 쌍거리. 구간 없음 (lo = hi = v)."""
    import topics
    from datetime import datetime, timedelta
    import multiview_issue_time as MT
    from multiview_raw import rows, ok
    from multiview_spread_cx_check import pdist_mean
    F = MI.members("main"); res = {}
    for name, ts, *_ in MI.SRC_ALL:
        D, row, ref = MT.combine_h(ts); T = []; R = []
        C = {}
        for tt in ts:
            d = topics.load()[tt]["d"]; p = f"{d}/bge_comment_full.npz"
            if not os.path.exists(p): continue
            z = np.load(p, allow_pickle=True); E = {str(k): j for j, k in enumerate(z["keys"])}; Z = z["emb"]
            for x in rows(f"{d}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in C: continue
                L = []
                for c in x.get("comments", []):
                    if (c.get("level") or 1) not in (1, "1") or not ok(c) or len(c["text"]) < 20 or not c.get("date"): continue
                    j = E.get(c["text"])
                    if j is None: continue
                    v = Z[j].astype("float32"); v /= np.linalg.norm(v); a = D["X"][i]; r = v - (v @ a) * a; n = np.linalg.norm(r)
                    if n > 0: L.append(((datetime.fromisoformat(c["date"][:19]) - ref).total_seconds() / 3600, r / n))
                C[i] = L
        for iss, v in F[name].items():
            idx = [row[u] for u in v if u in row]; L = [q for i in idx for q in C.get(i, [])]
            if len(L) < MINC_T: continue
            h = np.array([q[0] for q in L]); V = np.array([q[1] for q in L]); g = np.arange(np.floor(h.min() / 3) * 3, h.max() + 3, 3); pts = []
            rg = np.random.default_rng([1203, len(L)])
            for c in g:   # 12/03: 개수를 맞추지 않고 시각 창 (12 -> 24 -> ... h) 안 댓글을 전부 씀. 쌍 평균은 몇 개로 재도 같은 양이라 개수는 잡음에만 영향 -> 띠 (다시 뽑기 100 번 중간 95%) 로 보임
                for W in WS_T:
                    o = np.where(np.abs(h - c) <= W / 2)[0]
                    if len(o) >= MINC_T: break
                else: continue
                x = pdist_mean(V[o]); bs = [pdist_boot(V[o], np.bincount(rg.integers(0, len(o), len(o)), minlength=len(o)).astype(float)) for _ in range(100)]; bs = [b for b in bs if np.isfinite(b)]
                pts.append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), v=float(x), lo=float(np.percentile(bs, 2.5)) if len(bs) > 50 else float(x), hi=float(np.percentile(bs, 97.5)) if len(bs) > 50 else float(x), n=int(len(o)), W=W))
            res[f"{name[:2]} · {iss}"] = dict(readable=True, Rt=None, W=48, pts=pts); print(name[:2], iss, len(L), len(pts), flush=True)
    json.dump(res, open(OUT_T, "w", encoding="utf-8"), ensure_ascii=False); print("저장", OUT_T, len(res))


def main():
    if "--time" in sys.argv: return time_series()
    F = MI.members("main"); rg = np.random.default_rng(1203); out = {}
    for name, ts, *_ in MI.SRC_ALL:
        D, row, day = MI.combine(ts); CE = load_comments(ts, row, D["X"])
        for i, v in F[name].items():
            idx = [row[u] for u in v if u in row]; cm = cm_metrics(idx, CE, D["X"], rg)
            if cm: out[f"{name[:2]} · {i}"] = cm["res"]; print(name[:2], i, round(cm["res"], 3), flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False); print("저장", OUT, len(out))


if __name__ == "__main__":
    main()
