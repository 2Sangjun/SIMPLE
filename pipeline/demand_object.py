# -*- coding: utf-8 -*-
"""요구 = 목적어 낱말 구름 (D165, 12/19 승인). demand_cloud.py 를 대체.
범위 = 요구 문형 앞 설명절 연결어미 (-는데 · -지만 · -면서 · -니까 · -다가 등) 뒤부터 요구 문형까지, 을/를 바로 앞 명사 (연속 명사 최대 2개).
식 = 이슈 대 나머지 로그 승산비 (+.5, 최소 MINC 댓글, 댓글당 낱말 한 번, 분모 = 목적어 있는 요구 댓글). 낱말 MINW 개 미만 이슈 = 구름 없음.
python pipeline/demand_object.py -> cache/landscape/demand_object.json (demand_cloud.json 과 같은 꼴 + 목적어댓글 · 몫 · 구름없음) · demand_object_df.json
'요구 있음' 판정은 demand_cloud.py 와 같음. 댓글 원문은 저장 안 함. LLM 없음."""
import os, sys, json
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
import demand_object_try as O, demand_free as DF
from demand_object_scoped_try import scoped
from demand_lex import SPLIT, CUE_RE

MINC, MINW, K = 5, 3, 40
OUT, OUT_DF = "cache/landscape/demand_object.json", "cache/landscape/demand_object_df.json"


def main():
    data = DF.load(); df, nreq, nobj = {}, {}, {}
    for k, T in data.items():
        c = {}; m = o = 0
        for t in T:
            cue = [x.strip() for x in SPLIT.split(t) if len(x.strip()) >= 4 and CUE_RE.search(x) and "응원" not in x]
            if not any(len(DF.core(x)) >= 2 and O.DT.toks(DF.core(x)) for x in cue): continue
            m += 1; ws = {w for x in cue for w in scoped(x)}
            if ws: o += 1
            for w in ws: c[w] = c.get(w, 0) + 1
        df[k], nreq[k], nobj[k] = c, m, o; print(k, len(T), "요구", m, "목적어", o, flush=True)
    tot = {}
    for c in df.values():
        for w, v in c.items(): tot[w] = tot.get(w, 0) + v
    N = sum(nobj.values()); R = {}
    for k, c in df.items():
        a_n = nobj[k]; b_n = N - a_n; L = []
        for w, a in c.items():
            if a < MINC: continue
            b = tot[w] - a; L.append((w, float(np.log((a + .5) / (a_n - a + .5)) - np.log((b + .5) / (b_n - b + .5))), a))
        L.sort(key=lambda z: -z[1])
        R[k] = {"n": str(len(data[k])), "요구댓글": str(nreq[k]), "목적어댓글": a_n, "몫": round(a_n / nreq[k], 4) if nreq[k] else None,
                "구름없음": len(L) < MINW, "낱말": [[w, round(v, 2), a] for w, v, a in L[:K]]}
    json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({k: {w: v for w, v in c.items() if v >= MINC} for k, c in df.items()}, open(OUT_DF, "w", encoding="utf-8"), ensure_ascii=False)
    for k, r in R.items(): print(k, r["몫"], "구름 없음" if r["구름없음"] else " · ".join(w for w, *_ in r["낱말"][:6]))


if __name__ == "__main__": main()
