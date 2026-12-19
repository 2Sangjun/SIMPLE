# -*- coding: utf-8 -*-
"""요구 목적어 범위 시험 (12/18, 제안 · D165 후보 1번): 요구 문형 앞, 설명절 연결어미 (-는데 · -지만 · -면서 · -니까 · -다가) 뒤부터 요구 문형까지의 을/를 앞 명사만.
python pipeline/demand_object_scoped_try.py -> docs/demand_object_scoped_try_report.md (이슈별 몫 3 방식 비교). 댓글 원문은 저장 안 함. LLM 없음."""
import os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import demand_object_try as O, demand_free as DF
from demand_lex import SPLIT, CUE_RE

WEAK = {"는데", "ᆫ데", "은데", "지만", "면서", "으면서", "니까", "으니까", "다가", "는데도", "건만", "더니", "았는데", "었는데"}


def scoped(sent):
    """문장 안 요구 문형마다: 그 앞 설명절 뒤 ~ 문형 시작 사이 목적어."""
    if O._K is None: O.objects("가")
    tk = O._K.tokenize(sent); out = []
    for m in CUE_RE.finditer(sent):
        p = m.start(); lo = 0
        for t in tk:
            if t.tag == "EC" and t.form in WEAK and t.start + t.len <= p: lo = t.start + t.len
        seg = [t for t in tk if lo <= t.start < p]
        for i, t in enumerate(seg):
            if t.tag != "JKO": continue
            j = i - 1; ns = []
            while j >= 0 and seg[j].tag in O.NOUN and len(ns) < 2: ns.insert(0, seg[j].form); j -= 1
            w = "".join(ns)
            if len(w) >= 2 and w not in O.EMPTY_OBJ: out.append(w)
    return out


def cues(t): return [x.strip() for x in SPLIT.split(t) if len(x.strip()) >= 4 and CUE_RE.search(x) and "응원" not in x]


def main():
    data = DF.load(); L = ["# 요구 목적어 범위 시험 (12/18, 제안 · 승인 전)", "", "목적어 있는 요구 몫 = 요구 댓글 중 목적어가 하나라도 잡힌 비율 (요구 판정은 demand_object_try.py 와 같음).", "",
                         "| 이슈 | 요구 댓글 | 25 자 | 문장 전체 | 범위 (후보 1) |", "|---|---|---|---|---|"]
    for k, T in data.items():
        m = a = w = s = 0
        for t in T:
            cl = DF.clauses(t); sents = cues(t)
            if not any(len(DF.core(c)) >= 2 and O.DT.toks(DF.core(c)) for c in sents): continue
            m += 1; a += bool({o for c in cl for o in O.objects(c)}); w += bool({o for c in sents for o in O.objects(c)}); s += bool({o for c in sents for o in scoped(c)})
        if m: L.append(f"| {k} | {m} | {a/m:.2f} | {w/m:.2f} | {s/m:.2f} |")
    open("docs/demand_object_scoped_try_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
