# -*- coding: utf-8 -*-
"""
책임 귀속 규칙 기준선 (LLM 대체, 12/06). 설계 docs/llm_unified_design_1206.md 2절의 blame(이름) 을 형태소로 흉내낸다.
 - 비난 문장 = KNU 감성사전 (external/knu, 커밋 안 함) 점수 합 < 0 인 문장.
 - 후보 이름 = 그 문장 안의 고유명사 (NNP) + 주어 · 주제 조사 (이/가/은/는/께서) 가 붙은 일반명사 (NNG, 2 자 이상). 대상 목록 · 낱말 목록을 안 씀.
 - 이슈마다: 비난 댓글 몫 · 이름별 댓글 수 · 이슈 간 대비 (lift = 이슈 안 몫 / 전체 몫, 최소 20 건).
 - 참고 비교: D109 대상 목록 (특검 7 · 부캉이 1) 이 있는 이슈에서 대상이 상위 이름에 드는지만 봄.
 CPU 만 · kiwipiepy. 이름이 '책임을 돌리는 대상' 인지는 이 규칙이 알 수 없다 (비난 문장 안에 있다는 것뿐) → 사람 / LLM 대조 전 기준선.
python pipeline/blame_rule.py  -> cache/landscape/blame_rule.json · docs/blame_rule_report.md
"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from demand_lex import SPLIT
from demand_free import load

OUT = "cache/landscape/blame_rule.json"; REP = "docs/blame_rule_report.md"
SUBJ = {"JKS", "JX"}                                             # 주격 · 보조사 (은 / 는 / 이 / 가)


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


def neg(s):
    return sum(KNU[m.group()] for m in KRE.finditer(s)) < 0


def names(kiwi, s):
    toks = kiwi.tokenize(s); out = set()
    for i, t in enumerate(toks):
        if len(t.form) < 2: continue
        if t.tag == "NNP": out.add(t.form)
        elif t.tag == "NNG" and i + 1 < len(toks) and toks[i + 1].tag in SUBJ and toks[i + 1].start == t.start + t.len: out.add(t.form)
    return out


def main():
    from kiwipiepy import Kiwi
    kiwi = Kiwi(); data = load(); res = {}; allc = Counter(); alln = 0
    for k, T in data.items():
        c = Counter(); nb = 0
        for t in T:
            hit = set()
            for s in SPLIT.split(t):
                s = s.strip()
                if len(s) >= 4 and neg(s): hit |= names(kiwi, s)
            if hit: nb += 1; c.update(hit)
        res[k] = dict(n=len(T), 이름있는비난=nb, 몫=nb / len(T), 이름=c); allc.update(c); alln += len(T)
        print(f"{k}: 댓글 {len(T):,} · 비난 문장 속 이름이 있는 댓글 {nb:,} ({nb / len(T):.1%})", flush=True)
    for k, v in res.items():
        v["상위"] = v["이름"].most_common(10)
        v["대비"] = sorted(((w, n, (n / v["n"]) / (allc[w] / alln)) for w, n in v["이름"].items() if n >= 20), key=lambda x: -x[2])[:8]
        v["이름"] = dict(v["이름"].most_common(100))
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    D109 = json.load(open(os.path.join(os.getenv("SPLIT_DIR", "cache/spread_demo_1103"), "support_targets.json"), encoding="utf-8"))
    tg = {"특검": [t["name"] for t in D109["특검"]["targets"]], "부캉이": [t["name"] for t in D109["부캉이"]["targets"]]}
    L = ["# 책임 귀속 규칙 기준선 (12/06)", "",
         "`python pipeline/blame_rule.py`. 비난 문장 (KNU 점수 합 < 0) 안의 고유명사 + 주어 조사가 붙은 일반명사. 대상 목록 · 낱말 목록 안 씀. **이름이 '책임을 돌리는 대상' 인지는 모름** (비난 문장 안에 있다는 것뿐). 사람 / LLM 대조 전 기준선.", "",
         "| 이슈 | 댓글 | 이름 있는 비난 댓글 | 몫 | 상위 이름 (댓글 수) | 이 이슈에 두드러진 이름 (lift) |", "|---|---|---|---|---|---|"]
    for k, v in res.items():
        L.append(f"| {k} | {v['n']:,} | {v['이름있는비난']:,} | {v['몫']:.1%} | " + " · ".join(f"{w} {n}" for w, n in v["상위"][:6]) + " | " + " · ".join(f"{w} {l:.1f}x" for w, n, l in v["대비"][:5]) + " |")
    L += ["", "## D109 대상 목록과 견줌 (참고)", "", "대상 목록이 있는 주제 (특검 · 부캉이) 에서 대상 이름이 이 규칙의 상위 10 이름에 드는지.", ""]
    for k, v in res.items():
        a = "부캉이" if k.endswith("부캉이") else k.split(" · ")[0]
        if a in tg:
            top = [w for w, _ in v["상위"]]
            L.append(f"- {k}: " + " · ".join(f"{t} {'O' if any(t in w or w in t for w in top) else 'X'}" for t in tg[a]))
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT, REP)


if __name__ == "__main__":
    main()
