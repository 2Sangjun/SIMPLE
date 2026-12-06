# -*- coding: utf-8 -*-
"""
SIMPLE Index 지수 자료 (11/21 개발자 '풀 파이프라인 - 진행해보자') -> {SPLIT}/{주제}/index_comments.json   (LLM 없음, 손 값 없음)

지수 (social_mbti.py D70 · article_index.py D71) 가 화면용 표본 파일 (likes.py 의 cm/{쟁점}.json) 대신 읽는 원천 자료.
  - 쟁점과 무관하게 기사 전부 (D69 · D70 '쟁점 없이'). cm 파일은 쟁점에 든 기사만 실었다
  - 줄 = [댓글 시각 h, 기사 뒤 지연, 기사-댓글 거리 d, 공감, 받은 답글 수, 유해 점수, 편, 글 앞 80 자]
      d    = likes.py 와 같은 식: rm × (1 − cos(댓글, 기사)) ÷ 그 기사 댓글 평균 (bge)
      유해 = D50 점수 (cache/hostile/scores.json, hostile.py) 를 **글 전체** 로 찾음 (예전 axes.host 는 앞 80 자로 맞춰 겹치면 버림)
      편   = likes.side_of (LLM 편 판정이 있는 주제만, 없으면 null - M6 은 보조)
      draw = D78: 기사-댓글 원거리 1 − cos (bge, 기사 평균으로 맞추지 않음 - d 의 기사 평균은 rm 이라 댓글 분포의 수준을 못 잼)
  - Tc = 수집 시각: full_comments.jsonl 의 collected_at (11/21 부터 기록) 가장 늦은 값, 없으면 가장 늦은 댓글 시각 (하한, D73)
python pipeline/index_data.py [주제 ...]
"""
import json, os, sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

SPLIT = os.getenv("SPLIT_DIR", "cache/spread_demo_1103")
F = ["h", "delay", "d", "likes", "nrep", "host", "side", "t", "draw"]


def run(T):
    import topics
    from lenses import unit
    from likes import side_of
    b = json.load(open(f"{SPLIT}/{T}/base.json", encoding="utf-8")); A = b["articles"]; t0 = datetime.fromisoformat(b["issue"]["t0"])
    d = topics.load()[T]["d"]; hours = lambda s: (datetime.fromisoformat(s[:19]) - t0).total_seconds() / 3600
    IDX = {a["u"]: i for i, a in enumerate(A)}; RAW, COL = {}, []
    for line in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
        x = json.loads(line)
        if x.get("u") in IDX and "comments" in x:
            RAW[x["u"]] = x["comments"]
            if x.get("collected_at"): COL.append(hours(x["collected_at"]))
    ok = lambda c: str(c.get("deleted")) != "True" and c.get("text")
    NREP = {}
    if os.path.exists(f"{d}/full_replies.jsonl"):
        for ln in open(f"{d}/full_replies.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            if "error" not in r and r.get("u") in IDX: NREP[(r["u"], str(r["parent"]))] = sum(1 for x in r["replies"] if x.get("text") and not x.get("deleted"))
    z = np.load(f"{d}/bge_comment_full.npz", allow_pickle=True); E = {str(k): v for k, v in zip(z["keys"], z["emb"])}; del z
    za = np.load(f"{d}/bge_article.npz", allow_pickle=True); ak = za["urls"] if "urls" in za.files else za["keys"]; ZE = za["emb"]; XA = {str(u): ZE[j] for j, u in enumerate(ak)}; del ZE
    HS = json.load(open("cache/hostile/scores.json", encoding="utf-8")); SIDE = side_of(T)
    out, miss = {}, [0, 0]
    for u, cs0 in RAW.items():
        i = IDX[u]; a = A[i]; kk = [k for k, c in enumerate(cs0) if ok(c)]; cs = [cs0[k] for k in kk]
        if not cs: continue
        dd = [None] * len(cs); dr = [None] * len(cs)
        if u in XA:
            x = XA[u] / np.linalg.norm(XA[u]); m = np.array([c["text"] in E for c in cs])
            if m.sum() >= 3:
                V = unit(np.array([E[c["text"]] for c, k in zip(cs, m) if k], "float32")); di = 1 - V @ x
                for j, v in zip(np.flatnonzero(m), di): dr[j] = round(float(v), 4)       # D78 원거리 1 − cos (기사 평균으로 맞추지 않음)
                if a.get("rm") is not None:
                    for j, v in zip(np.flatnonzero(m), di * a["rm"] / di.mean()): dd[j] = round(float(v), 3)
        rows = []
        for j, (k, c) in enumerate(zip(kk, cs)):
            h = round(hours(c["date"]), 2); hs = HS.get(c["text"]); miss[0] += 1; miss[1] += hs is None
            rows.append([h, None if a.get("h") is None else round(max(h - a["h"], 0.0), 2), dd[j], int(c.get("likes") or 0), NREP.get((u, str(c.get("comment_no"))), 0),
                         None if hs is None else hs[1], SIDE.get(f"{u}|{k}"), " ".join(c["text"].split())[:80], dr[j]])
        rows.sort(key=lambda r: r[0]); out[str(i)] = rows
    Tc, src = (max(COL), "collected_at") if COL else (max(r[0] for R in out.values() for r in R), "last_comment")
    json.dump({"f": F, "Tc": round(Tc, 2), "Tc_src": src, "a": out}, open(f"{SPLIT}/{T}/index_comments.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    note = dict(articles=len(out), comments=miss[0], host_missing=miss[1], side=sum(r[6] is not None for R in out.values() for r in R), Tc=round(Tc, 1), Tc_src=src)
    print(f"[{T}] {note}", flush=True)
    return note


if __name__ == "__main__":
    TS = sys.argv[1:] or json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    for T in TS: run(T)
