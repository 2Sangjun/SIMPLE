# -*- coding: utf-8 -*-
"""파급력 주제 흐름 = 시간순 기사를 24 건씩, 12 건 간격 (절반 겹침) 으로 끊은 칸마다 임베딩 평균 연결 군집 (코사인 0.3) -> 덩어리 수 · 덩어리 크기 · 덩어리 대표 기사 제목.
대표 = 덩어리 중심 (정규화 임베딩 평균) 에 가장 가까운 기사. 칸 사이 이어짐 pl = 겹친 기사 (칸이 12 건씩 겹침) 가 앞 칸에서 속했던 덩어리와 같은 기사 수 (거리 문턱 없음, 합쳐짐 · 갈라짐 모두 잡음). 기사 24 건 미만 이슈는 값 없음. 비용 없음 (LLM 없음).
python pipeline/multiview_issue_topic_blocks.py -> cache/landscape/multiview_issue_topic_blocks.json {이슈: [{a, b, n, eff, cl: [{n, ti, s, u}]}]}"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from datetime import timedelta
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
import multiview_issue as MI
import multiview_issue_time as MT
import multiview_drill as DR

THR = 0.3; PTHR = 0.3; K = 24; STEP = 12; MAXCL = 8; OUT = "cache/landscape/multiview_issue_topic_blocks.json"


def blocks(n):
    """시간순 위치 0..n-1 을 K 건씩 끊은 (시작, 끝) 목록. 꼬리가 MINTAIL 미만이면 앞 칸에 붙임"""
    st = list(range(0, n - K + 1, STEP))
    if st[-1] + K < n: st.append(n - K)   # 마지막 칸은 끝 기사까지 (앞 칸과 더 겹침)
    return [(s, s + K) for s in st]


def one(X, tt, ti, ss, uu):
    """한 칸: 덩어리 목록 (크기순) · 실효 수"""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    lab = fcluster(linkage(np.nan_to_num(pdist(Xn, "cosine"), nan=1.0), "average"), THR, "distance")
    cs = []; ce = []
    for c in np.unique(lab):
        m = np.where(lab == c)[0]; mu = Xn[m].mean(0); mu = mu / max(np.linalg.norm(mu), 1e-9); j = m[int(np.argmax(Xn[m] @ mu))]
        cs.append(dict(n=int(len(m)), ti=ti[j], s=ss[j], u=uu[j], m=m)); ce.append(mu)
    o = sorted(range(len(cs)), key=lambda i: -cs[i]["n"]); cs = [cs[i] for i in o]; ce = np.array([ce[i] for i in o]); p = np.array([c["n"] for c in cs], float) / len(lab)
    return cs, float(np.exp(-(p * np.log(p)).sum())), ce


def main():
    F = MI.members("main"); res = {}
    for name, ts, *_ in MI.SRC_ALL:
        D, row, ref = MT.combine_h(ts); S = DR._load(name[:2])["A"]
        for i, v in F[name].items():
            pairs = [(u, row[u]) for u in v if u in row and u in S]
            if len(pairs) < K: continue
            pairs.sort(key=lambda p: (D["h"][p[1]], p[0])); idx = np.array([p[1] for p in pairs]); uu = [p[0] for p in pairs]
            h = D["h"][idx]; X = np.asarray(D["X"])[idx]; out = []; prev = None
            for a, b in blocks(len(idx)):
                cs, e, ce = one(X[a:b], None, [S[u]["ti"] for u in uu[a:b]], [S[u]["s"] for u in uu[a:b]], uu[a:b])
                kk = len(cs); cs = cs[:MAXCL]
                mem = [set((a + c.pop("m")).tolist()) for c in cs]
                for j, c in enumerate(cs):   # pl = [[앞 칸 덩어리 번호, 같은 기사 수], ...] 앞 칸과 겹친 기사가 앞 칸에서는 어느 덩어리였나 (2 건 이상만). 여럿이면 합쳐짐, 앞 덩어리가 여러 곳에 나타나면 갈라짐
                    c["pl"] = [] if prev is None else [[q, len(mem[j] & prev[q])] for q in range(len(prev)) if len(mem[j] & prev[q]) >= 2]
                prev = mem
                out.append(dict(a=(ref + timedelta(hours=float(h[a]))).strftime("%Y-%m-%dT%H:%M"), b=(ref + timedelta(hours=float(h[b - 1]))).strftime("%Y-%m-%dT%H:%M"),
                                n=int(b - a), eff=e, k=kk, cl=cs))
            res[f"{name[:2]} · {i}"] = out; print(name[:2], i, len(out), "칸", flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False); print("저장", OUT, len(res))


if __name__ == "__main__":
    main()
