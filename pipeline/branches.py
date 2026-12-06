# -*- coding: utf-8 -*-
"""
갈래 그림 자료 (11/25 개발자 '큰 흐름이 쪼개지는 차트 - 기사가 어떤 갈래로 나뉘고 댓글은 어떻게 반응해 갈렸나') -> {SPLIT}/{주제}/branches.json
새 계산 없음: 쟁점 나무 · 기사 쟁점 (base.json issues · articles.g) 과 댓글 시각 · 기사 (base.json cm.items) 를 6 시간 칸으로 셈.
python pipeline/branches.py
"""
import base64, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import axes as AX

SPLIT = AX.SPLIT; BIN = 6


def main():
    for T in json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]:
        B = AX.J(T, "base"); I = B["issues"]; N = {n["id"]: n for n in I["tree"]["nodes"]}; A = B["articles"]
        leaves = []
        def walk(i, path):
            n = N[i]
            if n.get("leaf"): leaves.append((i, path)); return
            for k in n.get("kids", []): walk(k, path + [i])
        walk(I["tree"]["nodes"][0]["id"], [])
        assert len(leaves) == I["k"], (T, len(leaves), I["k"])
        span = max(a["h"] for a in A if a.get("h") is not None); nb = int(span // BIN) + 1
        art = [[0] * nb for _ in leaves]; com = [[0] * nb for _ in leaves]
        for a in A:
            if a.get("h") is not None and a.get("g") is not None and 0 <= a["h"]: art[a["g"]][min(int(a["h"] // BIN), nb - 1)] += 1
        F = B.get("frames"); nf = len(F["names"]) if F else 0
        PC = np.frombuffer(base64.b64decode(F["cm"]), np.uint8).reshape(-1, nf) / 255. if F else None   # 11/25 댓글 틀 (MFC, 임베딩 분류기 - 사람 대조 전): 댓글 줄 (cm.items) 순서 그대로
        cf = np.zeros((len(leaves), nf, nb)) if F else None
        for r_, it in enumerate(B["cm"]["items"]):
            h, j = it[0], it[2]; g = A[j].get("g") if 0 <= j < len(A) else None
            if g is not None and 0 <= h < nb * BIN:
                com[g][int(h // BIN)] += 1
                if PC is not None and r_ < len(PC): cf[g, :, int(h // BIN)] += PC[r_]   # 확률 합 (문턱 없음)
        aud = I.get("audit") or [None] * len(leaves)
        out = dict(bin_h=BIN, nb=nb,
                   leaves=[dict(i=g, node=nid, name=I["names"][g], desc=I["desc"][g], path=[p for p in path[1:]], branch=path[1] if len(path) > 1 else nid,
                                n_art=sum(art[g]), n_com=sum(com[g]), audit=(aud[g] or {}).get("v") if g < len(aud) else None) for g, (nid, path) in enumerate(leaves)],
                   nodes={str(k): dict(name=n.get("name") or " · ".join(n.get("words", [])[:2]), depth=n["depth"], parent=n["parent"], n=n["n"]) for k, n in N.items()},
                   art=art, com=com, model=I.get("model"),
                   frames=dict(names=F["names"], desc=F["desc"], set=F.get("set"), com=np.round(cf, 1).tolist(), note="댓글 글 임베딩 (bge-m3) 로지스틱 분류기 - LLM 정답으로 학습, 사람 대조 전") if F else None)
        json.dump(out, open(f"{SPLIT}/{T}/branches.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
        print(T, "쟁점", len(leaves), "큰 갈래", len({l["branch"] for l in out["leaves"]}), "기사", sum(map(sum, art)), "댓글", sum(map(sum, com)))


if __name__ == "__main__":
    main()
