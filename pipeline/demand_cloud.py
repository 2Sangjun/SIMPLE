# -*- coding: utf-8 -*-
"""
요구 워드 클라우드 자료 (12/08, 탐색). 정해진 분류 없이 어휘 분포 그대로.
 - 어휘: 요구 문형이 든 절 (demand_free.clauses) 에서 문형 낱말 지운 뒤 (core) 명사 · 동사 · 형용사 (demand_topic.toks). 댓글 하나에서 낱말은 한 번만 셈.
 - 이슈를 특징짓는 낱말 = 이슈 대 나머지 이슈의 로그 승산비 (화제 이동 방향과 같은 식, +.5 평활), 최소 MINC 댓글. 크기 = 승산비, 빈도 (댓글 수) 는 호버.
CPU 만, LLM 없음.  python pipeline/demand_cloud.py  -> cache/landscape/demand_cloud.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demand_free as DF
import demand_topic as DT

MINC = 5; K = 40; OUT = "cache/landscape/demand_cloud.json"; OUT_DF = "cache/landscape/demand_cloud_df.json"


def main():
    data = DF.load(); df = {}; nreq = {}
    for k, T in data.items():
        c = {}; m = 0
        for t in T:
            ws = set()
            for cl in DF.clauses(t):
                cc = DF.core(cl)
                if len(cc) >= 2: ws.update(DT.toks(cc))
            if ws: m += 1
            for w in ws: c[w] = c.get(w, 0) + 1
        df[k] = c; nreq[k] = m; print(k, len(T), "요구 댓글", m, flush=True)
    tot = {}
    for c in df.values():
        for w, v in c.items(): tot[w] = tot.get(w, 0) + v
    N = sum(nreq.values()); R = {}
    for k, c in df.items():
        a_n = nreq[k]; b_n = N - a_n; L = []
        for w, a in c.items():
            if a < MINC: continue
            b = tot[w] - a
            L.append((w, float(np.log((a + .5) / (a_n - a + .5)) - np.log((b + .5) / (b_n - b + .5))), a))
        L.sort(key=lambda z: -z[1])
        R[k] = dict(n=len(data[k]), 요구댓글=a_n, 낱말=[[w, round(v, 2), a] for w, v, a in L[:K]])
    json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    # 이슈 사이 요구 닮음 (JS 거리) 용 전체 낱말 빈도표: 이슈별 {낱말: 요구 댓글 수} (MINC 이상)
    json.dump({k: {w: v for w, v in c.items() if v >= MINC} for k, c in df.items()}, open(OUT_DF, "w", encoding="utf-8"), ensure_ascii=False)
    print("저장", OUT)


if __name__ == "__main__":
    main()
