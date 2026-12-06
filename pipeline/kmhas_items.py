# -*- coding: utf-8 -*-
"""
D97 주 검증 문항 (설계 docs/incivility.md 'D97', 커밋 9a74ee7) -> cache/hostile/civil_items_kmhas.json   (요청 없음, 비용 0)
출처 다섯 (네 주제 + 보통 뉴스) × 30, 새 모델 판정 층: 불관용 9 · 무례만 10 · 둘 다 아님 11 (씨앗 97, 5 자 이상, D90 200 문항 글 뺌).
층마다 모집단 수 · 뽑힌 수 (정밀도 · 재현율 무게). 화면 = /civil2 (기사 제목 + 댓글만).
python pipeline/kmhas_items.py   (kmhas_labels.py 다음, 한 번만 - 이미 있으면 덮지 않음)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import MINC
from ref_levels import REF
from interaction import ok

SPLIT = AX.SPLIT; OUT = "cache/hostile/civil_items_kmhas.json"; ALLOC = {"intol": 9, "inc": 10, "none": 11}; MINLEN = 5
KGROUP = ["origin", "physical", "politics", "age", "gender", "race", "religion"]


def main():
    if os.path.exists(OUT): print("이미 있음 - 덮지 않음:", OUT); return
    H = json.load(open("cache/hostile/labels_kmhas.json", encoding="utf-8")); LAB, P = H["labels"], H["p"]; g = [LAB.index(l) for l in KGROUP]; pr = LAB.index("profanity")
    sc = lambda t: (max(P[t][pr], max(P[t][i] for i in g)), max(P[t][i] for i in g))
    st = lambda t: "intol" if sc(t)[1] >= .5 else "inc" if sc(t)[0] >= .5 else "none"
    old = {x["text"] for x in json.load(open("cache/hostile/civil_items.json", encoding="utf-8"))["items"]}
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; pools = {}
    for T in order:
        A = AX.J(T, "base")["articles"]; X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8"))
        want = {(x.get("u") or A[x["i"]].get("u")): A[x["i"]].get("ti", "") for x in X}; d = topics.load()[T]["d"]; pool = []
        for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
            x = json.loads(l); ti = want.get(x.get("u"))
            if ti is None: continue
            cs = [c for c in x.get("comments", []) if ok(c)]
            if len(cs) < MINC: continue
            pool += [(x["u"], ti, c["text"]) for c in cs if len(c["text"]) >= MINLEN and c["text"] in P and c["text"] not in old]
        pools[T] = pool
    title = {}
    for l in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(l); title[x["u"]] = x.get("title", "")
    pool = []
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = [c for c in r.get("comments", []) if ok(c)]
        if len(cs) < MINC: continue
        pool += [(r["u"], title.get(r["u"], ""), c["text"]) for c in cs if len(c["text"]) >= MINLEN and c["text"] in P and c["text"] not in old]
    pools["보통 뉴스"] = pool
    rg = np.random.default_rng(97); items, weights, seen = [], {}, set()
    for src, pool in pools.items():
        by = {k: [] for k in ALLOC}
        for z in pool: by[st(z[2])].append(z)
        for k, m in ALLOC.items():
            cand = [z for z in by[k] if z[2] not in seen]; pick = rg.choice(len(cand), min(m, len(cand)), replace=False)
            weights[f"{src}|{k}"] = dict(pool=len(by[k]), n=int(len(pick)))
            for j in pick:
                u, ti, t = cand[j]; seen.add(t); a, b = sc(t)
                items.append(dict(src=src, stratum=k, u=u, title=ti, text=t, model={"inc": a, "hate": b, "hate_lab": KGROUP[int(np.argmax([P[t][i] for i in g]))]}))
    perm = rg.permutation(len(items)); items = [items[j] for j in perm]
    for n, it in enumerate(items): it["id"] = f"k{n + 1:03d}"
    out = dict(D="D97", seed=97, alloc=ALLOC, weights=weights, labels=LAB, items=items, round2=[], wait_days=7)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"문항 {len(items)} · 층 " + " · ".join(f"{k} {v['n']}/{v['pool']}" for k, v in weights.items()))


if __name__ == "__main__":
    main()
