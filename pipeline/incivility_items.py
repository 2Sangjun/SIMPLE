# -*- coding: utf-8 -*-
"""
D90 사람 대조 문항 (설계 docs/incivility.md, 커밋 10fe486) -> cache/hostile/civil_items.json   (요청 없음, LLM 없음)

출처 다섯 (네 주제 + 보통 뉴스) × 40, 출처마다 모델 판정 층: 불관용 12 · 무례만 14 · 둘 다 아님 14 (글자 수 5 이상, 씨앗 90).
층마다 모집단 수 · 뽑힌 수를 적어 둠 (정밀도 · 재현율 무게). 2 차 (코더 안 일치도) = 200 가운데 무작위 50.
화면엔 기사 제목 + 댓글만 - 모델 판정 · 출처는 문항 파일의 key 에만 (화면이 안 보임).
python pipeline/incivility_items.py   (hostile_labels.py 다음, 한 번만 - 이미 있으면 덮지 않음)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import MINC
from ref_levels import REF
from interaction import ok

SPLIT = AX.SPLIT; OUT = "cache/hostile/civil_items.json"; ALLOC = {"intol": 12, "inc": 14, "none": 14}; MINLEN = 5; N2 = 50


def strata(p, LAB):
    inc = LAB.index("악플/욕설"); hate = [i for i, l in enumerate(LAB) if l not in ("clean", "악플/욕설")]
    return "intol" if max(p[i] for i in hate) >= .5 else "inc" if p[inc] >= .5 else "none"


def main():
    if os.path.exists(OUT): print("이미 있음 - 덮지 않음:", OUT); return
    H = json.load(open("cache/hostile/labels.json", encoding="utf-8")); LAB, P = H["labels"], H["p"]
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; pools = {}
    for T in order:
        A = AX.J(T, "base")["articles"]; X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8"))
        want = {(x.get("u") or A[x["i"]].get("u")): A[x["i"]].get("ti", "") for x in X}; d = topics.load()[T]["d"]; pool = []
        for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
            x = json.loads(l); ti = want.get(x.get("u"))
            if ti is None: continue
            cs = [c for c in x.get("comments", []) if ok(c)]
            if len(cs) < MINC: continue
            pool += [(x["u"], ti, c["text"]) for c in cs if len(c["text"]) >= MINLEN and c["text"] in P]
        pools[T] = pool
    title = {}
    for l in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(l); title[x["u"]] = x.get("title", "")
    pool = []
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = [c for c in r.get("comments", []) if ok(c)]
        if len(cs) < MINC: continue
        pool += [(r["u"], title.get(r["u"], ""), c["text"]) for c in cs if len(c["text"]) >= MINLEN and c["text"] in P]
    pools["보통 뉴스"] = pool
    rg = np.random.default_rng(90); items, weights, seen = [], {}, set()
    for src, pool in pools.items():
        by = {k: [] for k in ALLOC}
        for z in pool: by[strata(P[z[2]], LAB)].append(z)
        for k, m in ALLOC.items():
            cand = [z for z in by[k] if z[2] not in seen]; pick = rg.choice(len(cand), min(m, len(cand)), replace=False)
            weights[f"{src}|{k}"] = dict(pool=len(by[k]), n=int(len(pick)))
            for j in pick:
                u, ti, t = cand[j]; seen.add(t); items.append(dict(src=src, stratum=k, u=u, title=ti, text=t, model={"inc": P[t][LAB.index("악플/욕설")], "hate": max(P[t][i] for i, l in enumerate(LAB) if l not in ("clean", "악플/욕설")), "hate_lab": LAB[max((i for i, l in enumerate(LAB) if l not in ("clean", "악플/욕설")), key=lambda i: P[t][i])]}))
    perm = rg.permutation(len(items)); items = [items[j] for j in perm]
    for n, it in enumerate(items): it["id"] = f"c{n + 1:03d}"
    r2 = sorted(rg.choice(len(items), N2, replace=False).tolist()); rp = rg.permutation(N2)
    out = dict(D="D90", seed=90, alloc=ALLOC, weights=weights, labels=LAB, items=items, round2=[items[r2[j]]["id"] for j in rp], wait_days=7)
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"문항 {len(items)} · 2 차 {N2} · 층 " + " · ".join(f"{k} {v['n']}/{v['pool']}" for k, v in weights.items()))


if __name__ == "__main__":
    main()
