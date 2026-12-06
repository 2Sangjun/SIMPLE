# -*- coding: utf-8 -*-
"""요구 유형 사전 판정 (12/06 초벌 - 설계안 docs/emotion_demand_1206.md, D 번호 승인 전).
공개 라벨이 없어 문형 · 낱말 시드로 센다. 낱말 · 문형은 돌리기 전 고정 (emotion_cats.py).
'요구' = 유형 낱말이 든 문장에 요구 문형 (해야 · 하라 · 촉구 ...) 이 같은 문장 안에 있을 때만.
과거 · 서술 ('사퇴했다') 는 요구로 안 센다. 여러 유형이 걸리면 대표 = pri 순서.
python pipeline/demand_lex.py  -> cache/landscape/demand_issue.json · docs/demand_lex_report.md
"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emotion_cats import DEMAND_TYPES, DEMAND_CUES

OUT = "cache/landscape/demand_issue.json"; REP = "docs/demand_lex_report.md"
SPLIT = re.compile(r"[.!?。？！~\n/|]+")
TYPE_RE = {d["key"]: re.compile("|".join(re.escape(w) for w in d["words"])) for d in DEMAND_TYPES}
# '원한다' · '원합니다' 는 '응원한다' · '응원합니다' 에 걸리므로 앞에 '응' 이 오면 제외 (12/06 승인)
CUE_RE = re.compile("|".join(("(?<!응)" if c.startswith("원") else "") + re.escape(c) for c in DEMAND_CUES))
# 유형 낱말 바로 뒤에 이 어미가 오면 명령 · 제안으로 본다 ('사퇴하라' · '대책을 마련해야' 의 '마련해야').
IMP_TAIL = re.compile(r"^(하라|하자|하세|하십|하겠|해야|해라|해요|해 ?주|해줘|해(?=[\s.!?~]|$)|시켜|시키|내라|내놔|줘|주세|길|기를|을 ?것|어야|아야|어야지)")


def sentences(t):
    return [s.strip() for s in SPLIT.split(t) if s.strip()]


def classify(text):
    """{유형 key} - 대표 유형은 pri 가장 작은 것. 체념은 요구 문형 없이 낱말만으로 센다."""
    hit = set()
    for s in sentences(text):
        cue = CUE_RE.search(s)
        for k, r in TYPE_RE.items():
            if k in hit: continue
            if k == "disengage":
                if r.search(s): hit.add(k)
                continue
            for m in r.finditer(s):
                tail = s[m.end():m.end() + 12]
                if cue or IMP_TAIL.search(tail):
                    hit.add(k); break
    if not hit: return set()
    # 체념 낱말뿐이면 체념 하나 (다른 요구가 있으면 그쪽)
    if hit == {"disengage"}: return {"disengage"}
    hit.discard("disengage")
    return hit


# 예시 고르기용 뚜렷한 명령 어미 (판정에는 안 씀): '해 줍니다' 같은 서술은 뒤로
CLEAR_IMP = re.compile(r"^(하라|해라|하자|해야|해 ?주세|해 ?줘|해 ?달|시켜라|내라|내놔|하십시오|합시다|하길|하기를)")


def evidence(text, k):
    """화면 예시용 (판정은 classify 그대로): 유형 k 의 근거 문장 · 낱말, strong = 낱말 바로 뒤에 요구 어미 ('특검하라')."""
    best = None
    for s in sentences(text):
        cue = CUE_RE.search(s)
        for m in TYPE_RE[k].finditer(s):
            tail = s[m.end():m.end() + 12]; strong = bool(IMP_TAIL.search(tail))
            if k == "disengage" or strong or cue:
                e = dict(sent=s[:160], word=m.group(), strong=strong or k == "disengage", tier=0 if (k == "disengage" or CLEAR_IMP.search(tail)) else 1 if strong else 2)
                if best is None or e["tier"] < best["tier"]: best = e
                if best["tier"] == 0: return best
    return best


def primary(ts):
    if not ts: return None
    return sorted(ts, key=lambda k: next(d["pri"] for d in DEMAND_TYPES if d["key"] == k))[0]


def main():
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    F = members("main"); out = {}; total = Counter(); examples = defaultdict(list)
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                per[i] = [(" ".join(c["text"].split()), c) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for iss, urls in F[name].items():
            key = f"{name[:2]} · {iss}"; C = []; n = 0; cnt = Counter(); prim = Counter(); cand = defaultdict(list); strong = Counter()
            for u in urls:
                i = row.get(u)
                if i is None: continue
                ti = str(D["ti"][i])[:80]
                for t, c in per.get(i, []):
                    n += 1; hs = classify(t); cnt.update(hs)
                    p = primary(hs); prim[p or "none"] += 1
                    if p:
                        ev = evidence(t, p)
                        if ev and ev["strong"]: strong[p] += 1
                        if ev and len(cand[p]) < 400: cand[p].append(dict(text=t[:220], likes=c.get("likes"), date=c.get("date"), title=ti, **ev))
            # 예시: 낱말 바로 뒤 요구 어미 (strong) 먼저, 그 안에서 짧은 근거 문장 · 공감 많은 순
            for p, v in cand.items():
                v.sort(key=lambda e: (e["tier"], len(e["sent"]) > 80, -int(e["likes"] or 0)))
                examples[(key, p)] = v[:3]
            if not n: continue
            out[key] = dict(n=n, 요구있음=sum(prim[k] for k in prim if k != "none"), 요구몫=sum(prim[k] for k in prim if k != "none") / n,
                            유형={k: dict(n=cnt[k], 전체몫=cnt[k] / n, 요구중몫=cnt[k] / max(sum(prim[j] for j in prim if j != "none"), 1)) for k in TYPE_RE},
                            대표=dict(prim), 바로뒤어미={k: strong[k] for k in strong}, 예=[])
            total.update(prim if prim else {"none": 1})
            print(f"{key}: 댓글 {n:,} · 요구 {out[key]['요구몫']:.1%} · " + " · ".join(f"{k} {cnt[k]}" for k in TYPE_RE if cnt[k]), flush=True)
    # 예시는 따로 (화면 · 사람 확인용)
    ex = {f"{k[0]}|{k[1]}": v for k, v in examples.items()}
    json.dump(dict(issues=out, examples=ex), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# 요구 유형 사전 판정 (12/06 초벌)", "",
         "`python pipeline/demand_lex.py`. 유형 · 낱말 · 문형 = `pipeline/emotion_cats.py` (승인 전 고정값).",
         "요구 = 유형 낱말이 든 문장에 요구 문형이 같은 문장 안에 있을 때만. 과거 · 서술은 안 셈. 한 댓글이 여러 유형에 들 수 있다.", "",
         "| 이슈 | 댓글 | 요구 있는 댓글 | " + " | ".join(d["name"] for d in DEMAND_TYPES) + " |", "|---|---|---|" + "---|" * len(DEMAND_TYPES)]
    for k, v in out.items():
        L.append(f"| {k} | {v['n']:,} | {v['요구몫']:.1%} | " + " | ".join(f"{v['유형'][d['key']]['n']:,}" for d in DEMAND_TYPES) + " |")
    L += ["", "## 사람 대조", "", "이 사전 판정을 사람 라벨과 견주는 문항은 `python pipeline/emotion_items.py` 가 만든다 (`/emotion` 화면). "
          "사람 대조 전에는 초벌이고, 정밀도 · 재현율을 모른다.", ""]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT, REP)


if __name__ == "__main__":
    main()
