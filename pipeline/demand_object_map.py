# -*- coding: utf-8 -*-
"""요구 지도 영역 (D165 화면): 지도 점마다 요구 목적어 낱말 -> cache/landscape/demand_object_map.json
목적어 = demand_object.py 와 같은 정의 (요구 판정 같음, 설명절 뒤 ~ 요구 문형 사이 을/를 앞 명사). 댓글당 낱말 한 번.
지도 점 순서 = multiview_conflict_map_text.json (점 본문 앞 160자로 원 댓글을 찾음). 원문은 저장 안 함. LLM 없음.
꼴: {이슈: {"ov": 낱말 목록, "op": 점마다 시작 위치 (n+1), "ot": 낱말 번호}}
python pipeline/demand_object_map.py"""
import os, sys, json
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import demand_object_try as O, demand_free as DF
import multiview_conflict_field as CF
from demand_object_scoped_try import scoped
from demand_lex import SPLIT, CUE_RE

OUT = "cache/landscape/demand_object_map.json"


def objs(t):
    cue = [x.strip() for x in SPLIT.split(t) if len(x.strip()) >= 4 and CUE_RE.search(x) and "응원" not in x]
    if not any(len(DF.core(x)) >= 2 and O.DT.toks(DF.core(x)) for x in cue): return None
    return sorted({w for x in cue for w in scoped(x)})


def main():
    TXT = json.load(open("cache/landscape/multiview_conflict_map_text.json", encoding="utf-8"))
    data = DF.load(); out = {}
    for k, L in TXT.items():
        if k not in data: print("자료 없음", k); continue
        M = {}
        for t in data[k]: M.setdefault(CF.nz(t)[:160], t)
        voc, op, ot, hit, nd, no = {}, [0], [], 0, 0, 0
        for p in L:
            t = M.get(p)
            if t is not None:
                hit += 1; ws = objs(t)
                if ws is not None:
                    nd += 1
                    if ws: no += 1
                    for w in ws: ot.append(voc.setdefault(w, len(voc)))
            op.append(len(ot))
        out[k] = {"ov": list(voc), "op": op, "ot": ot}
        print(k, "점", len(L), "찾음", hit, "요구", nd, "목적어", no, flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":")); print(OUT)


if __name__ == "__main__": main()
