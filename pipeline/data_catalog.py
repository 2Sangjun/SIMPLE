# -*- coding: utf-8 -*-
"""
원 자료 목록 - 화면 '원 자료' 창 (요청 없음, LLM 없음)
  python pipeline/data_catalog.py   -> {SPLIT}/catalog.json
주제마다 · 기준 말뭉치 v2: 자료 묶음 (기사 · 댓글 · 답글 · 본문 · 임베딩 · 모델 점수), 필드 (뜻 · 채움 몫 · 예), 분포 (기사당 댓글 · 공감 · 답글 · 글 길이 · 시각 · 날 · 계정당 댓글), 수집 완결성.
화면에는 댓글 글 표본을 보내지 않고 (가린 ID 도 안 보냄) 숫자 · 필드만.
"""
import json, os, sys
from collections import Counter
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import clean

SPLIT = AX.SPLIT; REF = "cache/ref/v2"
FIELD = {  # 댓글 · 답글 필드 뜻 (네이버 댓글창 JSON)
    "comment_no": ("id", "댓글 번호"), "parent_no": ("id", "부모 댓글 번호 (원댓글은 자기 번호)"), "level": ("int", "1 = 원댓글 · 2 = 답글"),
    "text": ("text", "댓글 글"), "date": ("time", "단 시각 (초)"), "likes": ("int", "공감 수 (모은 때 기준)"), "dislikes": ("int", "비공감 수"),
    "reply_count": ("int", "받은 답글 수"), "deleted": ("bool", "지워짐 (글 없음)"), "author_masked_id": ("id", "가린 계정 ID (앞 4 자 + ****)"), "src": ("list", "어느 정렬 · 쪽에서 받았나 (NEW · OLD · FAV · REPLY)")}
ART = {"u": ("id", "기사 주소 (oid · aid)"), "count.comment": ("int", "네이버가 말하는 댓글 수"), "count.reply": ("int", "답글 수"), "count.delCommentByUser": ("int", "작성자가 지운 댓글"),
       "count.exposeCount": ("int", "보이는 댓글 수"), "pages": ("int", "받은 쪽 수")}
BOD = {"title": ("text", "제목"), "body/text": ("text", "본문"), "press": ("str", "언론사"), "published": ("time", "게시 시각"), "n_chars": ("int", "본문 글자 수")}
LOG2 = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]


def hist(v, edges):
    v = np.asarray(v, float); idx = np.searchsorted(edges, v, side="right") - 1
    return [int(x) for x in np.bincount(np.clip(idx, 0, len(edges) - 1), minlength=len(edges))]


def fields(rows, spec):
    out = []
    for k, (t, m) in spec.items():
        vals = [r.get(k) for r in rows]; fill = float(np.mean([v not in (None, "", []) for v in vals])) if vals else 0
        ex = next((v for v in vals if v not in (None, "", [])), None)
        if k in ("text", "author_masked_id", "comment_no", "parent_no"): ex = None   # 글 · ID 는 화면에 안 보냄
        out.append(dict(k=k, type=t, desc=m, fill=fill, ex=None if ex is None else str(ex)[:40]))
    return out


def profile(arts, replies, t0=None):
    """arts = [(기사 dict, [원댓글])] → 분포"""
    C = [c for _, cs in arts for c in cs]; ok = [c for c in C if str(c.get("deleted")) != "True" and c.get("text")]
    per = [len([c for c in cs if str(c.get("deleted")) != "True" and c.get("text")]) for _, cs in arts]
    full = [((a.get("count") or {}).get("comment") or 0) <= len(cs) for a, cs in arts if len(cs) >= 30]
    hrs = Counter(int(c["date"][11:13]) for c in ok if c.get("date")); acc = Counter(c.get("author_masked_id") for c in ok)
    day = Counter()
    if t0:
        for c in ok: day[int((datetime.fromisoformat(c["date"][:19]) - t0).total_seconds() // 86400)] += 1
    return dict(
        n_art=len(arts), n_art30=int(sum(p >= 30 for p in per)), n_com=len(C), n_ok=len(ok), n_rep=len(replies), del_share=1 - len(ok) / max(len(C), 1),
        complete30=float(np.mean(full)) if full else None, accounts=len(acc),
        h_per=hist(per, LOG2), h_likes=hist([c.get("likes", 0) for c in ok], LOG2), h_dis=hist([c.get("dislikes", 0) for c in ok], LOG2), h_rc=hist([c.get("reply_count") or 0 for c in ok], LOG2),
        h_len=hist([len(c["text"]) for c in ok], [0, 10, 20, 40, 80, 160, 320]), hours=[hrs.get(h, 0) for h in range(24)],
        h_acc=hist(list(acc.values()), LOG2), top_acc_share=float(sum(v for _, v in acc.most_common(max(len(acc) // 100, 1))) / max(len(ok), 1)),
        days=[dict(d=k, n=v) for k, v in sorted(day.items()) if 0 <= k < 30],   # 30 일 뒤 늦은 댓글은 그림에서 뺌 (n_ok 에는 들어감)
        q_likes=[float(x) for x in np.percentile([c.get("likes", 0) for c in ok], [50, 90, 99])] if ok else None)


def load_rows(path):
    for l in open(path, encoding="utf-8-sig"):
        try: yield json.loads(l)
        except ValueError: pass


def npz_shape(p):
    if not os.path.exists(p): return None
    z = np.load(p, allow_pickle=True); k = "emb" if "emb" in z.files else z.files[-1]; return list(z[k].shape)


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; out = dict(order=order, topic={}, log2=LOG2, len_edges=[0, 10, 20, 40, 80, 160, 320])
    for T in order:
        v = topics.load()[T]; d = v["d"]; B = AX.J(T, "base"); t0 = datetime.fromisoformat(B["issue"]["t0"])
        arts = [(x, [c for c in x["comments"] if (c.get("level") or 1) == 1]) for x in load_rows(f"{d}/full_comments.jsonl") if "comments" in x]
        reps = [r for x in load_rows(f"{d}/full_replies.jsonl") for r in x.get("replies", [])] if os.path.exists(f"{d}/full_replies.jsonl") else []
        bods = list(load_rows(f"{d}/bodies.jsonl")) if os.path.exists(f"{d}/bodies.jsonl") else []
        ti = {a.get("u"): (a.get("ti"), a.get("s")) for a in B["articles"]}   # 제목 · 언론사는 기사 목록에
        C = [c for _, cs in arts for c in cs]; flat = [dict(x, **{f"count.{k}": w for k, w in (x.get("count") or {}).items()}) for x, _ in arts]
        o = profile(arts, reps, t0)
        o.update(query=v.get("query"), kws=v.get("kws"), span=[v.get("from"), v.get("to")], n_found=int(B["issue"].get("n_articles") or 0), n_title=int(B["issue"].get("n_title") or 0),
                 f_com=fields(C[:20000], FIELD), f_art=fields(flat, ART), f_bod=fields([dict(b, **{"body/text": b.get("body") or b.get("text"), "title": b.get("title") or ti.get(b.get("url") or b.get("u"), ("", ""))[0], "press": b.get("press") or ti.get(b.get("url") or b.get("u"), ("", ""))[1]}) for b in bods[:3000]], BOD),
                 emb=dict(article=npz_shape(f"{d}/bge_article.npz"), comment=npz_shape(f"{d}/bge_comment.npz")))
        out["topic"][T] = o; print(T, o["n_art"], o["n_ok"], o["n_rep"])
    arts = [(x, [c for c in x.get("comments", []) if (c.get("level") or 1) == 1]) for x in load_rows(f"{REF}/comments.jsonl")]
    reps = [r for x in load_rows(f"{REF}/replies.jsonl") for r in x.get("replies", [])]
    o = profile(arts, reps); man = json.load(open(f"{REF}/manifest.json", encoding="utf-8"))
    o.update(frame=man["frame"], frozen=man.get("frozen"), emb=dict(article=npz_shape(f"{REF}/bge_article.npz"), comment=npz_shape(f"{REF}/bge_comment.npz")),
             f_com=fields([c for _, cs in arts for c in cs][:20000], FIELD))
    out["ref"] = o; print("ref", o["n_art"], o["n_ok"])
    hl = "cache/hostile/labels.json"; out["models"] = dict(hostile=os.path.exists(hl))
    json.dump(clean(out), open(f"{SPLIT}/catalog.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
