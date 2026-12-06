# -*- coding: utf-8 -*-
"""
D109 지지도 대상 뽑기 A ~ E (설계 docs/support_targets_design.md, 규칙 a6112d2) - 입장 판정 (F) 은 사람 대조 뒤 따로
-> cache/support/{주제}.json · {SPLIT}/support_targets.json · docs/support_targets_report.md

A 후보 = 기사 제목 고유명사 + 한자 약칭 (Kiwi) 기사 몫 순 위 50
B 정리 = LLM 1 회 / 주제 (합치기 · 종류 · 대상 아닌 것 빼기) → 기사 몫 5% 이상, 최대 8
C 별칭 = LLM 이 댓글 표본 300 (씨앗 109) 에서 대상마다 부르는 말 → 댓글에 글자 그대로 있는 것만
D 기사 대상 = 제목에 이름 · 별칭 문자열 · E 대상 엉킴 = Σ(대상의 쟁점 수 − 1) ÷ 쟁점 이름표 섞기 100 평균
LLM = 자체 서버 Qwen3.8 (incivility_llm.post 와 같은 경로). 캐시가 있으면 다시 부르지 않음.
python pipeline/support_targets.py [주제 ...]
"""
import json, os, re, sys, time, unicodedata, zlib
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import requests
from dotenv import load_dotenv
import axes as AX
import topics
from social_mbti import clean
from multiview_raw import rows, ok

load_dotenv(); SPLIT = AX.SPLIT; CD = "cache/support"; MODEL = "Qwen3.8-Flash-Next-NVFP4"
URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/chat/completions"
NCAND, SHARE, MAXT, NSAMP, NPERM = 50, 0.05, 8, 300, 100
_kw = None


def ents(ti):
    """제목의 이름들 - 고유명사 (붙여 쓴 명사는 하나로, 두 글자 이상) + 한 글자 한자 약칭 (side_actors.ents 와 같음)"""
    global _kw
    if _kw is None:
        from kiwipiepy import Kiwi; _kw = Kiwi()
    ws, prev, t_ = [], None, unicodedata.normalize("NFKC", ti)
    for t in _kw.tokenize(re.sub(r"[^\w\s]", " ", t_)):
        if t.tag.startswith("NN") and prev is not None and t.start == prev[1]: ws[-1] = (ws[-1][0] + t.form, "NNP" if "NNP" in (ws[-1][1], t.tag) else t.tag)
        elif t.tag.startswith("NN"): ws.append((t.form, t.tag))
        prev = (t.start, t.start + t.len) if t.tag.startswith("NN") else None
    return {f for f, g in ws if g == "NNP" and len(f) >= 2} | {t.form for t in _kw.tokenize(t_) if t.tag == "SH" and len(t.form) == 1}


def llm(prompt):
    for t in range(10**9):                                    # 서버가 돌아올 때까지 무한 재시도 (키 문제 401 만 멈춤)
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, timeout=900,
                              json={"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 16000, "stream": False})
            if r.status_code == 401: sys.exit(f"401: {r.text[:100]}")
            if r.status_code == 200:
                ch = r.json()["choices"][0]; txt = ch["message"].get("content") or ""
                m = re.search(r"\{.*\}", txt, re.S)
                try:
                    if m: return json.loads(m.group(0))
                except ValueError: pass
                print("   답 못 읽음 (finish", ch.get("finish_reason"), "· 글자", len(txt), ") - 다시", flush=True); continue
            print("  ", r.status_code, r.text[:150], flush=True)
        except Exception as e: print("  다시", str(e)[:120], flush=True)
        time.sleep(min(2 ** min(t, 6), 60))
    return None


def run(T):
    os.makedirs(CD, exist_ok=True); cp = f"{CD}/{T}.json"; C = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}
    v = topics.load()[T]; B = AX.J(T, "base"); A = B["articles"]; n = len(A); kw = (v.get("kws") or [T])[0]
    # A 후보
    E = [ents(a["ti"]) for a in A]; df = Counter(w for e in E for w in e)
    cand = [(w, c) for w, c in df.most_common(NCAND)]
    # B 정리
    candB = [(w, c) for w, c in cand if c / n >= SHARE]       # D109 방법 변경 (12/01): 어차피 기사 몫 5% 밑은 대상이 못 되므로 LLM 에는 5% 이상 후보만 (입력 줄임, 새 값 없음)
    if C.get("B") is None and not candB: C["B"] = {"targets": []}
    if C.get("B") is None:
        ex = "\n".join(f"- {a['ti']}" for a in sorted(A, key=lambda a: -float(a.get("rc") or 0))[:15])
        C["B"] = llm(f"""뉴스 주제 '{T}' (검색 키워드 '{kw}') 기사 제목에서 많이 나온 이름 후보와 나온 기사 수다.
이 가운데 독자가 지지하거나 반대할 수 있는 '대상' 만 골라 정리하라.
- 대상 = 사람 (정치인 · 공직자 등), 정당 · 정파, 기관 (법원 · 검찰 · 선관위 · 정부 · 부처 · 지자체 등), 이름 붙은 정책 · 법안
- 빼는 것: 언론사, 지명만 (도시 · 지역 이름), 일반 명사, 사건 · 현상 자체, 동물 · 사물
- 같은 대상을 가리키는 후보는 하나로 합친다 (예: 한자 약칭 · 직함 붙은 이름 · 줄임말). 후보에 없는 것을 지어내지 않는다

[후보 (이름: 기사 수)]
{chr(10).join(f'{w}: {c}' for w, c in candB)}

[댓글 많은 기사 제목 예]
{ex}

출력은 JSON 하나만: {{"targets": [{{"name": "대표 이름", "type": "사람|정당|기관|정책", "members": ["합친 후보 이름들 (후보 목록에 있는 글자 그대로)"]}}]}}""")
        json.dump(C, open(cp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tg = []
    for t in (C["B"] or {}).get("targets", []):
        mem = [m for m in t.get("members", []) if m in df] or ([t["name"]] if t["name"] in df else [])
        if not mem: continue
        art = [i for i, e in enumerate(E) if e & set(mem)]
        tg.append(dict(name=t["name"], type=t.get("type"), members=mem, share=len(art) / n))
    tg = [t for t in sorted(tg, key=lambda t: -t["share"]) if t["share"] >= SHARE][:MAXT]
    # C 별칭 - 댓글 표본 300
    pool = [" ".join(c["text"].split())[:150] for x in rows(f"{v['d']}/full_comments.jsonl") for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
    rg = np.random.default_rng([109, zlib.crc32(T.encode())]); samp = [pool[i] for i in rg.choice(len(pool), min(NSAMP, len(pool)), replace=False)]
    if C.get("C") is None and tg:
        C["C"] = llm(f"""아래는 뉴스 주제 '{T}' 의 댓글 {len(samp)} 개와 대상 목록이다. 대상마다 댓글에서 그 대상을 가리키는 말 (이름 · 줄임말 · 별명 · 멸칭 · 직함) 을 댓글에 **쓰인 글자 그대로** 모두 뽑아라. 댓글에 없는 말은 넣지 않는다.

[대상] {', '.join(t['name'] for t in tg)}

[댓글]
{chr(10).join(f'{i + 1}. {s}' for i, s in enumerate(samp))}

출력은 JSON 하나만: {{"aliases": {{"대상 이름": ["가리키는 말", ...]}}}}""")
        json.dump(C, open(cp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    big = "\n".join(samp)
    for t in tg:
        al = ((C.get("C") or {}).get("aliases") or {}).get(t["name"], [])
        t["aliases"] = sorted({a.strip() for a in al if isinstance(a, str) and len(a.strip()) >= 1 and a.strip() in big and a.strip() not in t["members"]})
        t["hallucinated"] = sorted({a for a in al if isinstance(a, str) and a.strip() not in big})
    # D 기사 대상 (제목 문자열)
    names = {t["name"]: set(t["members"]) | set(t["aliases"]) | {t["name"]} for t in tg}
    art_t = [{nm for nm, ws in names.items() if any(w in a["ti"] for w in ws if len(w) >= 2) or (E[i] & set(ws))} for i, a in enumerate(A)]
    for t in tg: t["n_art"] = sum(t["name"] in s for s in art_t)
    # E 대상 엉킴
    g = np.array([int(a.get("g", -1)) for a in A]); keep = g >= 0
    def S(lab): return sum(len({lab[i] for i in range(n) if keep[i] and t["name"] in art_t[i]}) - 1 for t in tg if any(keep[i] and t["name"] in art_t[i] for i in range(n)))
    obs = S(g); rgp = np.random.default_rng([1090, zlib.crc32(T.encode())]); null = []
    for _ in range(NPERM):
        lab = g.copy(); lab[keep] = rgp.permutation(g[keep]); null.append(S(lab))
    out = dict(topic=T, n_art=n, k=int(B["issues"]["k"]), cand=cand[:20], targets=tg, tangle=obs / np.mean(null) if np.mean(null) else None, tangle_obs=int(obs), tangle_null=float(np.mean(null)),
               per_target_issues={t["name"]: int(len({g[i] for i in range(n) if keep[i] and t["name"] in art_t[i]})) for t in tg})
    print(f"{T}: 대상 {[(t['name'], round(t['share'], 2)) for t in tg]} · 대상 엉킴 {out['tangle'] if out['tangle'] is None else round(out['tangle'], 2)}", flush=True)
    return out


def main():
    order = sys.argv[1:] or json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    res = {T: run(T) for T in order}
    json.dump(clean(res), open(f"{SPLIT}/support_targets.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# D109 지지도 대상 (A ~ E) - 대상 목록 · 별칭 · 대상 엉킴", "", "`python pipeline/support_targets.py` 가 만든다. 규칙 = [pipeline_gates.md](pipeline_gates.md) D109 (a6112d2). **대상 목록은 개발자가 눈으로 확인** (빠진 대상 · 잘못 든 것).", ""]
    for T, o in res.items():
        L += [f"## {T} (기사 {o['n_art']} · 쟁점 {o['k']})", "", f"대상 엉킴 = {o['tangle']:.2f} (실제 {o['tangle_obs']} ÷ 섞음 {o['tangle_null']:.1f}; 1 = 대상이 쟁점을 가리지 않음)" if o["tangle"] is not None else "대상 엉킴 = -", "",
              "| 대상 | 종류 | 기사 몫 | 제목 이름 (합침) | 댓글 별칭 (댓글에 있는 것만) | 걸친 쟁점 수 |", "|---|---|---|---|---|---|"]
        for t in o["targets"]:
            L.append(f"| {t['name']} | {t['type']} | {t['share']:.0%} | {' · '.join(t['members'])} | {' · '.join(t['aliases']) or '-'} | {o['per_target_issues'][t['name']]} |")
        hal = [a for t in o["targets"] for a in t["hallucinated"]]
        L += ["", f"후보 위 20: {' · '.join(f'{w} {c}' for w, c in o['cand'])}", ""] + ([f"댓글에 없어 버린 별칭: {' · '.join(hal)}", ""] if hal else [])
    open("docs/support_targets_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
