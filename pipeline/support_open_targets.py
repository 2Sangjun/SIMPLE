# -*- coding: utf-8 -*-
"""
지지도 열린 대상 뽑기 시범 (D114, 설계 docs/support_open_targets_design.md, 결과 전 커밋된 설계 그대로)
댓글 표본 = D109 C 와 같은 300 / 주제 (씨앗 [109, crc32(주제)], 1 단 댓글) · 한 호출 댓글 10 · 댓글마다 {target, dir} · 대상 이름 미리 안 정함
target 은 댓글 또는 기사 제목에 글자 그대로 있어야 인정 (없으면 지어냄 → 버림). 묶기 = 주제마다 LLM 1 회 (목록에 있는 글자 그대로만).
재현 = 같은 댓글을 다른 묶음 구성 (섞은 순서, 씨앗 114) 으로 한 번 더 물음.
-> cache/support/open_{주제}.json (호출마다 저장, 이어서 돌림) · docs/support_open_targets_report.md
python pipeline/support_open_targets.py [주제 ...]
"""
import json, os, sys, threading, zlib
import concurrent.futures as cf
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from multiview_raw import rows, ok
from support_targets import llm

CD = "cache/support"; NSAMP = 300; BATCH = 10; NTH = 3; _L = threading.Lock()
ORDER = ["특검", "부캉이", "북한", "지방선거"]


def sample(T):
    v = topics.load()[T]; tt = {a["u"].split("?")[0]: a["ti"] for a in AX.J(T, "base")["articles"]}
    pool = [(tt.get(x["u"].split("?")[0], ""), " ".join(c["text"].split())[:150]) for x in rows(f"{v['d']}/full_comments.jsonl") for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
    rg = np.random.default_rng([109, zlib.crc32(T.encode())]); return [pool[i] for i in rg.choice(len(pool), min(NSAMP, len(pool)), replace=False)]


def ask(items):
    body = "\n".join(f"{k + 1}. [기사 제목] {t[:80]} [댓글] {c}" for k, (t, c) in enumerate(items))
    r = llm(f"""뉴스 댓글 {len(items)} 개다. 댓글마다 이 댓글이 **지지하거나 반대하는 대상 하나**를 찾아라.
- 대상 = 사람 (정치인 · 공직자 등), 정당 · 정파, 기관 (법원 · 검찰 · 정부 · 지자체 등), 이름 붙은 정책 · 법안. 언론사 · 지명 · 일반 명사 · 사건 자체는 대상이 아니다.
- target = 댓글 또는 기사 제목에 **쓰인 글자 그대로** 한 구절. 글에 없는 이름을 지어내지 않는다. 댓글이 다른 대상으로 옮겨 가 추론하지 않는다.
- 대상이 둘 이상이면 가장 뚜렷한 하나. 지지하거나 반대하는 대상이 없으면 target 은 null, dir 은 "0".
- dir = "+" 지지 · "-" 반대 · "0" 입장 없음 (또는 대상 없음)

{body}

출력은 JSON 하나만: {{"items": [{{"i": 1, "target": "..." 또는 null, "dir": "+" 또는 "-" 또는 "0"}}, ...]}} (댓글 {len(items)} 개 모두)""")
    return (r or {}).get("items") if isinstance(r, dict) else None


def run_pass(T, tag, order, S, C):
    batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]; todo = [(b, idx) for b, idx in enumerate(batches) if f"{tag}{b}" not in C]
    print(f"{T} {tag}: 묶음 {len(batches)} 중 할 것 {len(todo)}", flush=True)
    def one(a):
        b, idx = a; res = ask([S[i] for i in idx])
        if res is None: return
        with _L: C[f"{tag}{b}"] = dict(idx=[int(i) for i in idx], res=res); json.dump(C, open(f"{CD}/open_{T}.json", "w", encoding="utf-8"), ensure_ascii=False)
    with cf.ThreadPoolExecutor(NTH) as ex: list(ex.map(one, todo))


def labels(T, tag, S, C):
    """댓글 번호 -> (target 또는 None, dir). target 이 댓글 · 제목에 글자 그대로 없으면 버림 (지어냄)"""
    out = {}; fab = 0
    for k, v in C.items():
        if not k.startswith(tag): continue
        for it in v["res"]:
            try: j = v["idx"][int(it["i"]) - 1]
            except (KeyError, ValueError, IndexError, TypeError): continue
            tg = it.get("target"); d = str(it.get("dir", "0"))
            if d not in ("+", "-", "0"): d = "0"
            if isinstance(tg, str) and tg.strip():
                tg = tg.strip()
                if tg not in S[j][1] and tg not in S[j][0]: fab += 1; tg = None; d = "0"
            else: tg = None; d = "0"
            if tg is None: d = "0"
            out[j] = (tg, d)
    return out, fab


def kappa(a, b):
    ks = sorted(set(a) | set(b)); n = len(a)
    if not n: return None
    po = sum(x == y for x, y in zip(a, b)) / n; ca, cb = Counter(a), Counter(b); pe = sum(ca[k] * cb[k] for k in ks) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - h) / d, (c + h) / d)


def group(T, names, C):
    if "group" in C: return C["group"]
    cnt = Counter(names)
    r = llm(f"""뉴스 주제 '{T}' 댓글에서 뽑은 '지지하거나 반대하는 대상' 이름 목록과 나온 횟수다. 같은 대상을 가리키는 이름끼리 묶어라 (예: 이름 · 줄임말 · 한자 약칭 · 직함 붙은 이름 · 별명).
- 목록에 있는 이름을 **글자 그대로** members 에 넣는다. 목록에 없는 이름을 지어내지 않는다. 같은 대상이 확실하지 않으면 묶지 않는다.
- 묶음이 아닌 이름은 혼자 묶음으로 둔다. 모든 이름이 정확히 한 묶음에 들어간다.

{chr(10).join(f'{n}: {c}' for n, c in cnt.most_common())}

출력은 JSON 하나만: {{"groups": [{{"name": "대표 이름", "members": ["이름", ...]}}, ...]}}""")
    if r and r.get("groups"): C["group"] = r["groups"]; json.dump(C, open(f"{CD}/open_{T}.json", "w", encoding="utf-8"), ensure_ascii=False)
    return C.get("group")


def main():
    os.makedirs(CD, exist_ok=True); order = sys.argv[1:] or ORDER; R = {}
    for T in order:
        cp = f"{CD}/open_{T}.json"; C = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}; S = sample(T)
        run_pass(T, "a", list(range(len(S))), S, C)
        rg = np.random.default_rng(114 + zlib.crc32(T.encode()) % 1000); run_pass(T, "b", [int(i) for i in rg.permutation(len(S))], S, C)
        L1, fab = labels(T, "a", S, C); L2, _ = labels(T, "b", S, C)
        names = [t for t, d in L1.values() if t]; G = group(T, names, C) if names else []
        R[T] = dict(n=len(S), got=len(L1), fab=fab, L1=L1, L2=L2, G=G)
    L = ["# 지지도 열린 대상 뽑기 시범 결과 (D114)", "", "`python pipeline/support_open_targets.py`. 설계 = [support_open_targets_design.md](support_open_targets_design.md). 표본 = D109 C 와 같은 댓글 300 / 주제, 자체 서버 Qwen3.8, 한 호출 10. **목록 · 방향을 눈으로 확인할 것 (사람 대조 전).**", ""]
    for T, o in R.items():
        L1, L2, G = o["L1"], o["L2"], o["G"] or []; n = o["got"]; mem = {m: g["name"] for g in G for m in g.get("members", [])}
        L += [f"## {T} - 판정 받은 댓글 {n} / {o['n']} · 지어낸 이름 버림 {o['fab']}", ""]
        if not n: L += ["판정 없음", ""]; continue
        has = [(mem.get(t, t), d) for t, d in L1.values() if t]
        L += [f"입장 있는 댓글 (대상 있음) {len(has)} ({len(has) / n:.0%}) · 입장 없음 {n - len(has)}", ""]
        c = Counter(g for g, d in has); tot = sum(c.values())
        if tot:
            p = np.array(list(c.values())) / tot; H = float(-(p * np.log(p)).sum()); neff = float(np.exp(H)); hn = H / np.log(len(p)) if len(p) > 1 else 0
            L += [f"대상 집중도: 서로 다른 대상 {len(c)} · 유효 대상 수 exp(H) {neff:.1f} · 정규화 엔트로피 {hn:.2f} · 위 3 개 몫 {sum(sorted(p, reverse=True)[:3]):.0%}", "",
                  "| 대상 (묶음) | 댓글 | 몫 (입장 있는 댓글 중) | 구간 | + | − | 0 | 순지지 (+ − −) ÷ n | 묶인 이름 |", "|---|---|---|---|---|---|---|---|---|"]
            dd = {g: Counter(d for gg, d in has if gg == g) for g in c}
            for g, k in c.most_common(15):
                lo, hi = wilson(k, tot); mm = [m for m, x in mem.items() if x == g and m != g]
                L.append(f"| {g} | {k} | {k / tot:.0%} | {lo:.0%} ~ {hi:.0%} | {dd[g]['+']} | {dd[g]['-']} | {dd[g]['0']} | {(dd[g]['+'] - dd[g]['-']) / k:+.2f} | {' · '.join(mm[:6]) or '-'} |")
            L.append("")
        old = os.path.exists(f"{CD}/{T}.json") and (json.load(open(f"{CD}/{T}.json", encoding="utf-8")).get("B") or {}).get("targets")
        if old: L += ["옛 제목 기반 목록 (D109 B, 5% 규칙 앞): " + " · ".join(t["name"] for t in old), ""]
        both = sorted(set(L1) & set(L2))
        if both:
            a = [(L1[j][1] if L1[j][0] else "없음") for j in both]; b = [(L2[j][1] if L2[j][0] else "없음") for j in both]
            same = [j for j in both if L1[j][0] and L2[j][0]]; agree = sum(mem.get(L1[j][0], L1[j][0]) == mem.get(L2[j][0], L2[j][0]) for j in same)
            L += [f"재현 (같은 댓글 {len(both)} 개를 다른 묶음 구성으로 두 번): 입장 있음 · 방향 4 갈래 (없음 · + · − · 0) κ {kappa(a, b):.2f} · 둘 다 대상이 있는 {len(same)} 중 같은 대상 {agree}", ""]
    open("docs/support_open_targets_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
