# -*- coding: utf-8 -*-
"""요구 목적어만 (12/17 시험, 제안 · D 번호 없음, 승인 전): 요구 절에서 목적격 조사 (을/를, JKO) 바로 앞 명사만 남긴 낱말 구름.
python pipeline/demand_object_try.py -> cache/landscape/demand_object_try.json · docs/demand_object_try_report.md
demand_cloud.py 와 같은 절 (demand_free.clauses) · 같은 식 (이슈 대 나머지 로그 승산비 +.5, 최소 MINC 댓글, 댓글당 낱말 한 번)
다른 점 하나: 낱말 = 목적어 명사 (연속 명사 최대 2 개를 붙임: 진상 + 규명 -> 진상규명). 목적어가 없는 요구 (사과하라 · 물러나라) 는 빠지므로 '목적어 있는 요구 몫' 을 같이 보고.
LLM 없음."""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
import demand_free as DF
import demand_topic as DT
from demand_lex import SPLIT, CUE_RE

WIDE = os.getenv("WIDE") == "1"   # 1 = 요구 문형이 든 문장 전체 (기본 = demand_free.clauses 의 문형 앞 25 자)

MINC, TOP = 5, 12; OUT, REP = "cache/landscape/demand_object_try%s.json" % ("_wide" if os.getenv("WIDE") == "1" else ""), "docs/demand_object_try%s_report.md" % ("_wide" if os.getenv("WIDE") == "1" else "")
NOUN = {"NNG", "NNP", "XR", "NR"}
EMPTY_OBJ = {"것", "거", "수", "때", "말", "일", "게", "뭐", "이것", "그것", "나", "저", "우리", "너", "내", "자기", "사람"}   # 뜻이 비는 목적어
_K = None


def objects(clause):
    """절 안의 목적어 명사 목록 (을/를 바로 앞의 연속 명사, 최대 2 개 붙임, 2 글자 이상)."""
    global _K
    if _K is None:
        from kiwipiepy import Kiwi; _K = Kiwi()
    tk = _K.tokenize(clause); out = []
    for i, t in enumerate(tk):
        if t.tag != "JKO": continue
        j = i - 1; ns = []
        while j >= 0 and tk[j].tag in NOUN and len(ns) < 2: ns.insert(0, tk[j].form); j -= 1
        w = "".join(ns)
        if len(w) >= 2 and w not in EMPTY_OBJ: out.append(w)
    return out


def main():
    data = DF.load(); df, nreq, nobj, ex = {}, {}, {}, {}
    for k, T in data.items():
        c = {}; m = o = 0
        for t in T:
            cls = [x.strip() for x in SPLIT.split(t) if len(x.strip()) >= 4 and CUE_RE.search(x) and "응원" not in x] if WIDE else DF.clauses(t)
            if any(len(DF.core(cl)) >= 2 and DT.toks(DF.core(cl)) for cl in cls): m += 1   # demand_cloud.py 와 같은 '요구 있음' 판정
            ws = {w for cl in cls for w in objects(cl)}
            if ws:
                o += 1
                if len(ex.setdefault(k, [])) < 6: ex[k].append((cls[0], sorted(ws)))
            for w in ws: c[w] = c.get(w, 0) + 1
        df[k], nreq[k], nobj[k] = c, m, o; print(k, len(T), "요구", m, "목적어 있음", o, flush=True)
    tot = {}
    for c in df.values():
        for w, v in c.items(): tot[w] = tot.get(w, 0) + v
    N = sum(nobj.values()); R = {}
    for k, c in df.items():
        a_n = nobj[k]; b_n = N - a_n; L = []
        for w, a in c.items():
            if a < MINC: continue
            b = tot[w] - a
            L.append((w, float(np.log((a + .5) / (a_n - a + .5)) - np.log((b + .5) / (b_n - b + .5))), a))
        L.sort(key=lambda z: -z[1])
        R[k] = dict(n=len(data[k]), 요구댓글=nreq[k], 목적어댓글=a_n, 몫=(a_n / nreq[k] if nreq[k] else None), 낱말=[[w, round(v, 2), a] for w, v, a in L[:40]])
    json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    try: old = json.load(open("cache/landscape/demand_cloud.json", encoding="utf-8"))
    except FileNotFoundError: old = {}
    L = ["# 요구 목적어만 (12/17 시험, 제안 · 승인 전)", "",
         "`python pipeline/demand_object_try.py`. 요구 절에서 을/를 바로 앞 명사만. 식은 demand_cloud.py 와 같음 (이슈 대 나머지 로그 승산비, 최소 5 댓글). '몫' = 요구 댓글 중 목적어가 있는 댓글 (빠진 크기).", "",
         "| 이슈 | 요구 댓글 | 목적어 있음 | 몫 | 목적어 상위 | 지금 구름 상위 |", "|---|---|---|---|---|---|"]
    for k, r in sorted(R.items(), key=lambda z: -z[1]["요구댓글"]):
        mine = " · ".join(w for w, _, _ in r["낱말"][:TOP]); cur = " · ".join(w for w, *_ in (old.get(k) or {}).get("낱말", [])[:TOP])
        L.append(f"| {k} | {r['요구댓글']} | {r['목적어댓글']} | {r['몫']:.2f} | {mine} | {cur} |" if r["몫"] is not None else f"| {k} | 0 | 0 | - | | |")
    L += ["", "## 절 예시 (이슈마다 앞 몇 개)", ""]
    for k, e in ex.items():
        L.append(f"- **{k}**: " + " / ".join(f"「{c}」→ {', '.join(w)}" for c, w in e[:4]))
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", REP)


if __name__ == "__main__": main()
