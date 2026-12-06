# -*- coding: utf-8 -*-
"""
D143 지지도 사전 2판 (구절 단위). 설계 docs/pipeline_gates.md D143 (결과 전).
 옛 direction (lexicon_approx): 댓글 전체의 감정 말 수 (대상과 안 이어짐). 2판: ① 대상 이름이 든 구절 (+ 그 구절에 감정 말이 없으면 다음 구절) 만 본다
 ② 강한 입장어는 2점 ③ 부정어 (않 · 없 · 못 · 아니) 가 바로 뒤에 오면 뒤집음 ④ 감정 말 뒤 ㅋ 은 비꼼으로 뒤집음.
python pipeline/support_lex.py compare   -> 사람 라벨 50 문항에서 옛 · 새 판정 견줌 (라벨 있으면 κ 도)
"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lexicon_approx as LX

STRONG_NEG = ["구속", "탄핵", "사퇴", "처벌", "감옥", "사형", "척결", "심판", "내란", "매국", "반역", "역겹", "쓰레기", "파렴치", "물러나"]
STRONG_POS = ["응원", "지지", "존경", "힘내", "믿습니다", "믿는다", "화이팅", "파이팅", "감사"]
NEG = [w for w in LX.NEG if w not in STRONG_NEG]; POS = [w for w in LX.POS if w not in STRONG_POS]
CLS = re.compile(r"[.!?\n~…]+|[,;]|(?<=[다요죠네야])\s+")
FLIP = re.compile(r"^.{0,5}?(않|없|못|아니|말)")
SARC = re.compile(r"^.{0,3}?[ㅋㅎ]{2,}")


def score(c):
    s = 0.0
    for ws, w0 in ((STRONG_NEG, -2), (NEG, -1), (STRONG_POS, 2), (POS, 1)):
        for w in ws:
            for m in re.finditer(re.escape(w), c):
                v = w0; tail = c[m.end():]
                if FLIP.match(tail): v = -v * (1 if w0 > 0 else 0.5)   # 긍정어 + 부정어 = 반대로, 부정어 + 부정어 ('나쁘지 않') = 약한 긍정
                elif v > 0 and SARC.match(tail): v = -v
                s += v
    return s


def direction2(t, names):
    cl = [x.strip() for x in CLS.split(t) if x and x.strip()]; s = 0.0
    if not any(n and n in t for n in names): s = score(t)   # 이름 없는 댓글 = 기사 대상 얘기로 보고 댓글 전체 (덜 믿을 만, 이름 있는 댓글만 구절로)
    else:
      for i, c in enumerate(cl):
        if any(n and n in c for n in names):
            x = score(c)
            if x == 0 and i + 1 < len(cl): x = score(cl[i + 1])
            s += x
    return "+" if s > 0 else "-" if s < 0 else "0"


def names_of(w): return [w] + LX.ALIAS.get(w, [])


def compare():
    items = json.load(open("cache/support/items.json", encoding="utf-8"))["items"]; lp = "cache/support/labels.json"; lab = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    n = d = 0; out = []
    for x in items:
        t = " ".join(x["text"].split()); nm = sum([names_of(w) for w in x["targets"]], []); a = LX.direction(t); b = direction2(t, nm)
        n += 1; d += a != b; out.append((x["id"], a, b, t[:60]))
    print(f"문항 {n} · 옛 ≠ 새 {d}"); [print(o) for o in out[:25]]; print("사람 라벨", len(lab))


def evaluate():
    """사람 라벨 (대상마다 + - 0, 애매 제외) 과 옛 · 새 사전 판정의 일치. 세 갈래 κ · 방향 있음 / 없음 κ · 방향 있는 것 중 +/− 맞힘."""
    from sklearn.metrics import cohen_kappa_score as K
    from collections import Counter
    items = json.load(open("cache/support/items.json", encoding="utf-8"))["items"]; lab = json.load(open("cache/support/labels.json", encoding="utf-8"))
    y, a, b, n_m = [], [], [], 0
    for x in items:
        t = " ".join(x["text"].split()); l = (lab.get(x["id"]) or {}).get("t") or {}
        for w in x["targets"]:
            h = l.get(w)
            if h not in ("+", "-", "0"): n_m += h is not None; continue
            y.append(h); a.append(LX.direction(t)); b.append(direction2(t, names_of(w)))
    y, a, b = map(np.array, (y, a, b)); print("판단 수", len(y), "· 애매 등 제외", n_m, "· 사람 분포", dict(Counter(y)))
    for nm, p in (("옛", a), ("새", b)):
        d = y != "0"; pd = p != "0"; dd = d & pd
        print(f"{nm}: 세 갈래 κ {K(y, p):.2f} · 일치 {np.mean(y == p):.2f} | 방향 있음/없음 κ {K(d, pd):.2f} | 방향 있는 사람 라벨 {int(d.sum())} 중 사전도 방향 {int(dd.sum())} · 그중 부호 맞힘 {int((y[dd] == p[dd]).sum())}")
    print("항상 0 이라 답할 때 일치", round(float(np.mean(y == "0")), 2))
    return y, a, b


if __name__ == "__main__":
    import sys, numpy as np
    evaluate() if sys.argv[1:] == ["eval"] else compare()
