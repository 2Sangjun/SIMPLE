# -*- coding: utf-8 -*-
"""
D147 지지도 LLM 판정 - 기존 사람 라벨 47 쌍 (D143) 과 대조. 설계는 docs/pipeline_gates.md D147 (결과 전 커밋).
 자체 서버 Qwen3.8 (돈 0). 문항마다 한 번, temperature 0, 사람 지침 (support_label_template.html) 을 그대로 줌. 프롬프트는 한 번 정하고 결과를 보고 고치지 않음.
python pipeline/support_llm_check.py   -> cache/support/llm_items.json (캐시) · docs/support_llm_report.md
"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from dotenv import load_dotenv
load_dotenv()
from support_targets import llm
from sklearn.metrics import cohen_kappa_score as K

CP = "cache/support/llm_items.json"; _L = threading.Lock()
GUIDE = """너는 뉴스 댓글을 코딩하는 연구 보조다. 댓글을 쓴 사람이 아래 **각 대상**을 어떻게 보는지 대상마다 따로 고른다. 기사 제목은 맥락일 뿐, 기사가 아니라 **댓글의 태도**를 본다.
- 지지 (+): 그 대상을 편들거나 옹호하거나, 그 대상의 말 · 행동을 좋게 봄. 그 대상의 반대편을 공격해서 그 대상에 힘을 실음이 글에 드러나도 지지.
- 반대 (-): 그 대상을 비판 · 비난 · 조롱하거나 맞섬. 별명 · 멸칭으로 깎아내림. 그 대상이 벌이는 일을 낭비 · 쓸데없는 일이라 보는 것도 반대.
- 태도 없음 (0): 그 대상이 안 나오거나, 나와도 좋다 · 나쁘다가 없음. 다른 대상에 대한 태도로 짐작하지 않음 (A 를 비판했다고 B 를 지지한다고 보지 않음).
- 애매 (?): 정말 못 가르겠을 때만.
JSON 하나만 답한다: {"입장": {"대상이름": "+" 또는 "-" 또는 "0" 또는 "?"}} (대상 이름은 아래 그대로)."""


def ask(x):
    ck = x["id"]
    if ck in C: return C[ck]
    p = f"{GUIDE}\n\n기사 제목: {x['title']}\n댓글: {x['text']}\n대상: {json.dumps(x['targets'], ensure_ascii=False)}"
    r = llm(p); a = (r or {}).get("입장") if isinstance(r, dict) else None
    with _L: C[ck] = a; json.dump(C, open(CP, "w", encoding="utf-8"), ensure_ascii=False)
    return a


def main():
    global C
    items = json.load(open("cache/support/items.json", encoding="utf-8"))["items"]; lab = json.load(open("cache/support/labels.json", encoding="utf-8"))
    C = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    with ThreadPoolExecutor(4) as ex: list(ex.map(ask, items))
    y, p, src, miss = [], [], [], 0
    for x in items:
        l = (lab.get(x["id"]) or {}).get("t") or {}; a = C.get(x["id"]) or {}
        for w in x["targets"]:
            h = l.get(w)
            if h not in ("+", "-", "0"): continue
            q = a.get(w) if isinstance(a, dict) else None
            if q not in ("+", "-", "0"): miss += q is None or q == "?"; q = "0" if q is None else q
            y.append(h); p.append(q if q in ("+", "-", "0") else "0"); src.append(x["src"])
    y, p, src = map(np.array, (y, p, src)); d = (y != "0") & (p != "0")
    s = (f"# D147 지지도 LLM 판정 (자체 서버 Qwen3.8) - 사람 라벨 {len(y)} 쌍\n\n세 갈래 κ **{K(y, p):.2f}** (기준 .61) · 일치 {np.mean(y == p):.2f} · 특검 κ {K(y[src == '특검'], p[src == '특검']):.2f} · 부캉이 κ {K(y[src == '부캉이'], p[src == '부캉이']):.2f} (대상 = 부산시)\n\n"
         f"사람 방향 {int((y != '0').sum())} 중 LLM 도 방향 {int(d.sum())} · 부호 맞힘 {int((y[d] == p[d]).sum())} · 답 못 읽음/애매 {miss}\n\n"
         f"사람 분포 {dict(zip(*np.unique(y, return_counts=True)))} · LLM 분포 {dict(zip(*np.unique(p, return_counts=True)))}\n")
    print(s); open("docs/support_llm_report.md", "w", encoding="utf-8").write(s)


if __name__ == "__main__":
    main()
