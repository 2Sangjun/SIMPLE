# -*- coding: utf-8 -*-
"""
D146 지지도 사전 3판: KNU 한국어 감성사전 (군산대 DI Lab, 2018, 14,855 항목, external/knu/SentiWord_Dict.txt - 이용 조건 원본에 명시 없음, 커밋 안 함) + 기사 구절 참고 (TF-IDF).
새 라벨 없이 기존 사람 라벨 47 대상 쌍 (D143) 으로 한 번만 잼. 변형은 아래 넷으로 미리 정함 (이 표본으로 고르지 않음, 표본이 작아 참고).
  V0 KNU 만 (댓글 전체) · V1 KNU + 우리 강한 입장어 (support_lex) · V2 V1 + 대상 이름이 든 구절만 · V3 V1 + 기사 구절 문 (대상 이름이 댓글에 없으면 댓글과 가장 닮은 기사 문장이 그 대상을 말할 때만)
python pipeline/support_knu.py
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import support_lex as S, lexicon_approx as LX, topics
from sklearn.metrics import cohen_kappa_score as K
from sklearn.feature_extraction.text import TfidfVectorizer

FLIP = S.FLIP


def load_knu(p="external/knu/SentiWord_Dict.txt"):
    D = {}
    for l in open(p, encoding="utf-8-sig"):
        w, _, v = l.rstrip("\n").partition("\t")
        try: v = int(v)
        except ValueError: continue
        if "~" in w or "(" in w or v == 0: continue
        st = w[:-1] if w.endswith("다") and len(w) >= 3 else w
        if len(st) >= 2: D[st] = v
    return D


KNU = load_knu(); KRE = re.compile("|".join(re.escape(w) for w in sorted(KNU, key=len, reverse=True)))


def knu_score(c):
    s = 0.0
    for m in KRE.finditer(c):
        v = KNU[m.group(0)]
        if v > 0 and FLIP.match(c[m.end():]): v = -v
        s += v
    return s


def sc(c, domain): return knu_score(c) + (S.score(c) if domain else 0)


def sgn(x): return "+" if x > 0 else "-" if x < 0 else "0"


def v2(t, names, domain=True):
    cl = [x.strip() for x in S.CLS.split(t) if x and x.strip()]
    if not any(n and n in t for n in names): return sgn(sc(t, domain))
    s = 0.0
    for i, c in enumerate(cl):
        if any(n and n in c for n in names):
            x = sc(c, domain)
            if x == 0 and i + 1 < len(cl): x = sc(cl[i + 1], domain)
            s += x
    return sgn(s)


def bodies(urls):
    out = {}
    for T, v in topics.load().items():
        p = f"{v['d']}/bodies.jsonl"
        if not os.path.exists(p): continue
        for l in open(p, encoding="utf-8-sig"):
            try: x = json.loads(l)
            except ValueError: continue
            u = (x.get("url") or "").split("?")[0]
            if u in urls and u not in out: out[u] = x.get("body") or ""
    return out


def best_sentence(t, body, tv):
    ss = [s.strip() for s in re.split(r"(?<=[.!?다])\s+|\n", body) if len(s.strip()) >= 8]
    if not ss: return ""
    M = tv.transform([t] + ss); sim = (M[0] @ M[1:].T).toarray()[0]
    return ss[int(np.argmax(sim))]


def main():
    items = json.load(open("cache/support/items.json", encoding="utf-8"))["items"]; lab = json.load(open("cache/support/labels.json", encoding="utf-8"))
    B = bodies({x["u"].split("?")[0] for x in items}); print("KNU 항목", len(KNU), "· 기사 본문", len(B), "/", len(items))
    tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), sublinear_tf=True).fit([b for b in B.values()] + [x["text"] for x in items])
    R = {k: [] for k in ("y", "src", "old", "V0", "V1", "V2", "V3")}
    for x in items:
        t = " ".join(x["text"].split()); l = (lab.get(x["id"]) or {}).get("t") or {}; bs = best_sentence(t, B.get(x["u"].split("?")[0], ""), tv)
        for w in x["targets"]:
            h = l.get(w)
            if h not in ("+", "-", "0"): continue
            nm = S.names_of(w); R["y"].append(h); R["src"].append(x["src"]); R["old"].append(LX.direction(t))
            R["V0"].append(sgn(knu_score(t))); R["V1"].append(sgn(sc(t, True))); R["V2"].append(v2(t, nm))
            named = any(n and n in t for n in nm); gate = named or any(n and n in bs for n in nm)
            R["V3"].append(v2(t, nm) if gate else "0")
    y = np.array(R["y"]); src = np.array(R["src"]); print("대상 쌍", len(y), "· 사람 분포", {k: int((y == k).sum()) for k in "-0+"})
    L = ["| 방법 | 전체 κ | 일치 | 특검 κ (26) | 부캉이 κ (21, 대상=부산시) | 사람 방향 (+/−) 중 사전 방향 · 부호 맞힘 |", "|---|---|---|---|---|---|"]
    for k, nm in (("old", "옛 사전"), ("V0", "V0 KNU만"), ("V1", "V1 KNU+입장어"), ("V2", "V2 +대상 구절"), ("V3", "V3 +기사 구절 문")):
        p = np.array(R[k]); d = (y != "0") & (p != "0"); a = K(y, p); r = [K(y[src == s], p[src == s]) for s in ("특검", "부캉이")]
        L.append(f"| {nm} | {a:.2f} | {np.mean(y == p):.2f} | {r[0]:.2f} | {r[1]:.2f} | {int((y != '0').sum())} 중 {int(d.sum())} · {int((y[d] == p[d]).sum())} |")
    L.append(f"\n항상 0 이라 답하면 일치 {np.mean(y == '0'):.2f}")
    s = "# D146 지지도 사전 3판 (KNU + 기사 구절) - 기존 라벨 47 쌍\n\n" + "\n".join(L) + "\n"; print(s); open("docs/support_knu_report.md", "w", encoding="utf-8").write(s)


if __name__ == "__main__":
    main()
