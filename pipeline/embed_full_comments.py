# -*- coding: utf-8 -*-
"""
닿는 만큼 받은 댓글 · 답글(collect_full.py)을 bge-m3 · qwen3-embedding-8b 로 임베딩한다.

    {d}/full_comments.jsonl · full_replies.jsonl  ->  {d}/bge_comment_full.npz · qwen_comment_full.npz (keys = 글)
    이미 임베딩한 글(예전 인기 표본의 bge_comment.npz · raw.npz · qwen_comment.npz)은 옮겨 담고 새 글만 받는다.
    삭제된 댓글 · 빈 글은 뺀다. 다시 돌리면 없는 글만 받는다 (답글이 더 들어온 뒤에).

    python pipeline/embed_full_comments.py [주제...]
"""
import json, os, sys

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from lenses import or_embed
import topics

OLD = {"bge": ["bge_comment.npz"], "qwen": ["raw.npz", "qwen_comment.npz"]}
MODEL = {"bge": "baai/bge-m3", "qwen": "qwen/qwen3-embedding-8b"}


def texts(d):
    """받은 댓글 · 답글의 글 (삭제 · 빈 것 뺌). 같은 기사 줄이 여러 번 있으면(이어 받기) 마지막 것"""
    out = []
    for fn, key in (("full_comments.jsonl", "comments"), ("full_replies.jsonl", "replies")):
        p = f"{d}/{fn}"
        if not os.path.exists(p): continue
        for ln in open(p, encoding="utf-8"):
            r = json.loads(ln)
            if "error" in r: continue
            out += [c["text"] for c in r[key] if c["text"] and not c.get("deleted", False)]
    return list(dict.fromkeys(out))


def main(name, d=None):
    d = d or topics.load()[name]["d"]; T = texts(d); out = {}
    for src in ("bge", "qwen"):
        p = f"{d}/{src}_comment_full.npz"
        if not os.path.exists(p):                       # 예전에 임베딩한 글을 옮겨 담는다
            have = {}
            for o in OLD[src]:
                if os.path.exists(f"{d}/{o}"):
                    z = np.load(f"{d}/{o}", allow_pickle=True); have.update(zip(map(str, z["keys"]), z["emb"]))
            if not have and src == "qwen" and name == "지방선거":
                z = np.load("cache/지방_선거/qwen_comment.npz", allow_pickle=True); have.update(zip(map(str, z["keys"]), z["emb"]))
            if have: np.savez_compressed(p, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32))
        E = or_embed(MODEL[src], T, p, 64); out[src] = (sum(t in E for t in T), len(T))
        print(f"{name} {src}: {out[src][0]} / {len(T)}", flush=True)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or list(topics.pool()):
        main(name)
