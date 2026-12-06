# -*- coding: utf-8 -*-
"""
D109 지지도 대상별 입장 - 사람 대조 문항 100 (주제마다 25) -> cache/support/items.json   (요청 없음, LLM 없음)
support_targets.py (A ~ E) 다음에 돌린다. 화면 = /support (serve.py) -> cache/support/labels.json

뽑기 (씨앗 109): 주제마다 대상을 기사 몫 순으로 돌아가며, 그 대상이 제목에 나온 기사 하나 (무작위) → 그 기사의 원댓글 하나 (5 자 이상, 무작위).
문항의 대상 = 그 기사 제목에 나온 주제 대상 (기사 몫 순, 많아야 5). 모델 판정은 아직 없음 (판정은 사람 대조 뒤) - 가릴 것이 없음.
python pipeline/support_items.py
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from multiview_raw import rows, ok
from support_targets import ents

SPLIT = AX.SPLIT; PER = 25; MAXT = 5; OUT = "cache/support/items.json"


def main():
    R = json.load(open(f"{SPLIT}/support_targets.json", encoding="utf-8")); items = []
    for T, o in R.items():
        tg = o["targets"]
        if not tg: print(T, "대상 없음 - 건너뜀"); continue
        A = AX.J(T, "base")["articles"]; v = topics.load()[T]
        names = {t["name"]: set(t["members"]) | set(t["aliases"]) | {t["name"]} for t in tg}
        def arts_of(ti):
            e = ents(ti); return [t["name"] for t in tg if any(w in ti for w in names[t["name"]] if len(w) >= 2) or (e & names[t["name"]])]
        at = {a["u"]: arts_of(a["ti"]) for a in A}; ti = {a["u"]: a["ti"] for a in A}
        cm = {x["u"]: [c for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c) and len(c["text"].strip()) >= 5]
              for x in rows(f"{v['d']}/full_comments.jsonl") if at.get(x.get("u"))}
        rg = np.random.default_rng([109, zlib.crc32(T.encode())]); got, seen, j = [], set(), 0
        while len(got) < PER and j < PER * 20:
            t = tg[j % len(tg)]["name"]; j += 1
            us = [u for u, ts in at.items() if t in ts and cm.get(u)]
            if not us: continue
            u = us[rg.integers(len(us))]; c = cm[u][rg.integers(len(cm[u]))]
            if c["comment_no"] in seen: continue
            seen.add(c["comment_no"]); got.append(dict(src=T, u=u, title=ti[u], text=" ".join(c["text"].split()), cno=c["comment_no"], targets=at[u][:MAXT], via=t))
        items += got; print(T, len(got))
    rg = np.random.default_rng(1091); order = rg.permutation(len(items))
    items = [dict(items[i], id=f"s{n + 1:03d}") for n, i in enumerate(order)]
    os.makedirs("cache/support", exist_ok=True)
    json.dump(dict(D="D109", seed=109, items=items), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("문항", len(items), "->", OUT)


if __name__ == "__main__":
    main()
