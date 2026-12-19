# -*- coding: utf-8 -*-
"""요구 목적어 대비 필터 시험 (12/19, 제안 · D165 디벨롭): 범위 방식 (demand_object_scoped_try.scoped) 목적어 중,
같은 이슈의 '요구 없는 문장' 목적어보다 요구 범위에서 더 자주 나오는 낱말만 남김 (서술 목적어 · 주제 낱말 걸러내기).
python pipeline/demand_object_contrast_try.py -> cache/landscape/demand_object_contrast_try.json · docs/demand_object_contrast_try_report.md
식: 구름 점수 = 이슈 대 나머지 로그 승산비 (지금과 같음, 최소 MINC 댓글). 필터 = 이슈 안 요구 목적어 댓글 몫 vs 서술 목적어 댓글 몫의 로그 승산비 > CUT.
댓글 원문은 저장 안 함. LLM 없음."""
import os, sys, json
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
import demand_object_try as O, demand_free as DF, demand_object_scoped_try as S
from demand_lex import SPLIT, CUE_RE

MINC, TOP, CUT = 5, 12, 0.0


def lo(a, an, b, bn): return float(np.log((a + .5) / (an - a + .5)) - np.log((b + .5) / (bn - b + .5)))


def main():
    data = DF.load(); dm, nr, nreq, nobj = {}, {}, {}, {}
    for k, T in data.items():
        c, d = {}, {}; m = o = q = 0
        for t in T:
            ss = [x.strip() for x in SPLIT.split(t) if len(x.strip()) >= 4]
            cue = [x for x in ss if CUE_RE.search(x) and "응원" not in x]
            if any(len(DF.core(x)) >= 2 and O.DT.toks(DF.core(x)) for x in cue):
                m += 1; ws = {w for x in cue for w in S.scoped(x)}
                if ws: o += 1
                for w in ws: c[w] = c.get(w, 0) + 1
            ns = {w for x in ss if not CUE_RE.search(x) for w in O.objects(x)}   # 요구 문형 없는 문장의 목적어 (모든 댓글)
            if ns: q += 1
            for w in ns: d[w] = d.get(w, 0) + 1
        dm[k], nr[k], nreq[k], nobj[k] = c, (d, q), m, o; print(k, len(T), "요구", m, "목적어", o, "서술 목적어 댓글", q, flush=True)
    tot = {}
    for c in dm.values():
        for w, v in c.items(): tot[w] = tot.get(w, 0) + v
    N = sum(nobj.values()); R = {}
    for k, c in dm.items():
        a_n = nobj[k]; d, q = nr[k]; L = []
        for w, a in c.items():
            if a < MINC: continue
            L.append((w, lo(a, a_n, tot[w] - a, N - a_n), lo(a, a_n, d.get(w, 0), q), a))
        L.sort(key=lambda z: -z[1])
        R[k] = dict(요구댓글=nreq[k], 목적어댓글=a_n, 몫=a_n / nreq[k] if nreq[k] else None,
                    전=[[w, round(s, 2), round(f, 2), a] for w, s, f, a in L[:40]], 후=[[w, round(s, 2), round(f, 2), a] for w, s, f, a in L if f > CUT][:40])
    json.dump(R, open("cache/landscape/demand_object_contrast_try.json", "w", encoding="utf-8"), ensure_ascii=False)
    out = ["# 요구 목적어 대비 필터 시험 (12/19, 제안 · 승인 전)", "",
           f"`python pipeline/demand_object_contrast_try.py`. 범위 방식 목적어 (D165 개정안) 에서, 같은 이슈의 요구 없는 문장 목적어보다 요구 범위에 더 자주 나오는 낱말만 남김 (대비 로그 승산비 > {CUT}). "
           f"구름 순서는 지금과 같은 이슈 대 나머지 로그 승산비, 최소 {MINC} 댓글. 낱말 옆 숫자 = 대비 값 (요구 쪽으로 치우친 정도).", "",
           "| 이슈 | 요구 댓글 | 목적어 몫 | 필터 전 상위 | 필터 후 상위 | 빠진 낱말 (전 상위 중) |", "|---|---|---|---|---|---|"]
    for k, r in sorted(R.items(), key=lambda z: -z[1]["요구댓글"]):
        if not r["몫"]: out.append(f"| {k} | {r['요구댓글']} | - | | | |"); continue
        pre = r["전"][:TOP]; post = r["후"][:TOP]
        out.append(f"| {k} | {r['요구댓글']} | {r['몫']:.2f} | " + " · ".join(w for w, *_ in pre) + " | " + " · ".join(f"{w}({f:+.1f})" for w, s, f, a in post)
                   + " | " + " · ".join(f"{w}({f:+.1f})" for w, s, f, a in pre if f <= CUT) + " |")
    open("docs/demand_object_contrast_try_report.md", "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out))


if __name__ == "__main__": main()
