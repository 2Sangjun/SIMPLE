# -*- coding: utf-8 -*-
"""정서 이슈별 값 (12/09, 탐색): 자유 서술 (중립판, 댓글마다 최대 3 회) -> 이슈 단위 집계. CPU 만.
 - 댓글 한 건: 없음 = 반복의 과반이 없음 · 판단불가. 극성 = 반복의 중앙값 (없음이면 제외). 낱말 = 반복마다 나온 비율 (n/반복수) 로 가중, 댓글당 낱말 합 1 이하.
 - 이슈 = 극성 분포 (감정 있는 댓글 중 -2 ~ +2 몫) · 없음 몫 · 부정 / 긍정 몫 · 평균 극성 · 평균 강도.
 - 낱말 = 이슈 대 나머지 로그 승산비 (+.5 평활, 가중 개수 MINC 이상), 요구 구름 (demand_cloud.py) 과 같은 식. 동의어는 합치지 않음 (군집은 잡음이 있어 보류).
python pipeline/emotion_cb_issue.py  -> cache/landscape/emotion_cb_issue.json
"""
import json, os, sys
from collections import defaultdict
import numpy as np
MINC = 3; K = 40; OUT = "cache/landscape/emotion_cb_issue.json"; NONE = ("없음", "판단불가")


def comment_rows():
    """댓글 한 건씩 집계 (이슈 집계와 지도 겹침이 같이 씀): [(item, row)], row = dict(none=True) 또는 dict(none=False, pol, inten, w)"""
    items = json.load(open("cache/landscape/emotion_cb_sample.json", encoding="utf-8"))["items"]
    d = json.load(open("cache/landscape/emotion_cb_llm_neut.json", encoding="utf-8"))
    out = []
    for x in items:
        R = [d.get(f"{x['id']}|{r}") for r in range(3)]
        R = [a for a in R if a and isinstance(a.get("feel"), list) and a["feel"] and isinstance(a.get("polarity"), int)]
        if not R: continue
        none = sum(a["feel"][0] in NONE for a in R) > len(R) / 2
        if none: out.append((x, dict(none=True, n_rep=len(R)))); continue
        Rf = [a for a in R if a["feel"][0] not in NONE]
        w = defaultdict(float)
        for a in Rf:
            ws = [t for t in a["feel"] if t not in NONE]
            for t in set(ws): w[t] += 1 / len(R)
        z = sum(w.values()) or 1
        w = {t: v / z for t, v in w.items()}      # 댓글 하나의 낱말 합 = 1 (감정 있는 반복 비율은 정규화에서 사라짐)
        out.append((x, dict(none=False, n_rep=len(R), pol=float(np.median([a["polarity"] for a in Rf])), inten=float(np.mean([a.get("intensity", 0) for a in Rf])), w=w)))
    return out


def main():
    rows = defaultdict(list); rep_n = []
    for x, r in comment_rows():
        rep_n.append(r.pop("n_rep")); rows[x["issue"]].append(r)
    tot = defaultdict(float); N = 0
    for k, L in rows.items():
        for r in L:
            if not r["none"]:
                N += 1
                for t, v in r["w"].items(): tot[t] += v
    out = {"_meta": dict(반복평균=round(float(np.mean(rep_n)), 2), 반복3회=int(sum(n == 3 for n in rep_n)), 댓글=len(rep_n))}
    for k, L in rows.items():
        E = [r for r in L if not r["none"]]; a_n = len(E)
        c = defaultdict(float)
        for r in E:
            for t, v in r["w"].items(): c[t] += v
        words = []
        for t, a in c.items():
            if a < MINC: continue
            b = tot[t] - a; b_n = N - a_n
            words.append((t, float(np.log((a + .5) / (a_n - a + .5)) - np.log((b + .5) / (b_n - b + .5))), round(a, 1)))
        words.sort(key=lambda z: -z[1])
        pol = [r["pol"] for r in E]; pr = [int(round(p)) for p in pol]
        out[k] = dict(n=len(L), 감정=a_n, 없음몫=1 - a_n / len(L), 극성분포={str(v): sum(p == v for p in pr) / max(a_n, 1) for v in (-2, -1, 0, 1, 2)},
                      부정몫=sum(p < 0 for p in pol) / max(a_n, 1), 긍정몫=sum(p > 0 for p in pol) / max(a_n, 1), 평균극성=float(np.mean(pol)) if pol else None,
                      평균강도=float(np.mean([r["inten"] for r in E])) if E else None, 낱말=[[t, round(v, 2), n] for t, v, n in words[:K]], 상위=[[t, round(v, 1)] for t, v in sorted(c.items(), key=lambda z: -z[1])[:12]])
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(out["_meta"])
    for k, v in out.items():
        if k != "_meta": print(f"{k[:16]:16s} n={v['n']} 없음 {v['없음몫']:.0%} 부정 {v['부정몫']:.0%} 긍정 {v['긍정몫']:.0%} 평균극성 {v['평균극성']:+.2f} | " + " ".join(w[0] for w in v["낱말"][:6]))


if __name__ == "__main__":
    main()
