# -*- coding: utf-8 -*-
"""
D100 정치 섹션 기사끼리 주제 비교 (설계 docs/politics_cmp.md, 결과 보기 전에 고정해 커밋 69bc4e1)
-> {SPLIT}/politics_cmp.json · docs/politics_cmp_report.md   (요청 없음, 비용 0)
python pipeline/politics_cmp.py   (voices · interaction · relevance · incivility 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import NB, clean
from arrival import verdict

SPLIT = AX.SPLIT; MIN = 30
IX = {"gini": ("voices", "gini", "결집"), "wp": ("voices", "wp", "누적 이익"), "rel": ("relevance", "m", "논점 유지"), "k1": ("interaction", "k1", "상호작용"),
      "inc": ("incivility", "inc", "무례 (탐색)"), "intol": ("incivility", "intol", "불관용 (탐색)")}


def res_of(o, key):
    J = o[o["judge"]] if "judge" in o else (o.get("oth") or o)
    return J["res"][key]


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; F = {f: json.load(open(f"{SPLIT}/{f}.json", encoding="utf-8"))["topic"] for f in ("voices", "relevance", "interaction", "incivility")}
    pol = {T: {z["i"]: z["pol"] for z in F["interaction"][T].get("arts", [])} for T in order}   # D87 is_pol (기사 값이 있는 기사)
    out = dict(D="D100", min=MIN, idx={}); L = ["# D100 정치 섹션 기사끼리 주제 비교 - 결과", "", "`python pipeline/politics_cmp.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [politics_cmp.md](politics_cmp.md) (커밋 69bc4e1).", ""]
    for k, (f, key, nm) in IX.items():
        V = {}
        for T in order:
            a = np.array([z[key] for z in F[f][T].get("arts", []) if pol[T].get(z["i"]) is True and z.get(key) is not None and np.isfinite(z[key])])
            if len(a) >= MIN: V[T] = a
        if len(V) < 2: continue
        rt = np.random.default_rng([100, zlib.crc32(k.encode())]); BS = {T: np.array([a[rt.integers(0, len(a), len(a))].mean() for _ in range(NB)]) for T, a in V.items()}
        dl = res_of(F[f][next(iter(V))], key)["delta"]; ex = k in ("inc", "intol"); o = {}
        for T, a in V.items():
            others = [U for U in V if U != T]; D = BS[T] - np.mean([BS[U] for U in others], axis=0); lo, hi = np.quantile(D, [.025, .975])
            o[T] = dict(n=len(a), v=float(a.mean()), ci=[float(np.quantile(BS[T], .025)), float(np.quantile(BS[T], .975))], rest=float(np.mean([V[U].mean() for U in others])), d_ci=[float(lo), float(hi)],
                        verdict="탐색" if ex else verdict(float(lo), float(hi), dl))
        out["idx"][k] = dict(name=nm, delta=dl, topic=o)
        L += [f"## {nm} (δ {dl:.3f})", "", "| 주제 | 정치 기사 | 값 [95%] | 나머지 주제 평균 | 차이 [95%] | 판정 |", "|---|---|---|---|---|---|"]
        L += [f"| {T} | {x['n']} | {x['v']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}] | {x['rest']:.3f} | [{x['d_ci'][0]:+.3f}, {x['d_ci'][1]:+.3f}] | **{x['verdict']}** |" for T, x in o.items()] + [""]
        print(nm, " · ".join(f"{T} {x['v']:.3f} {x['verdict']}" for T, x in o.items()), flush=True)
    L += ["정치 섹션 기사는 모두 2026-03-19 정책 이후라 같은 조건. 견주기 = 주제 − 나머지 주제 평균 (주제마다 같은 무게). 보통 뉴스와의 판정이 아님."]
    json.dump(clean(out), open(f"{SPLIT}/politics_cmp.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    open("docs/politics_cmp_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
