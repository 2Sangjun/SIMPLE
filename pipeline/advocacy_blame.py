# -*- coding: utf-8 -*-
"""
옹호와 비난 (12/07, 설계 docs/advocacy_blame_design_1207.md). 지지도 (대상별 순값) 대신 댓글마다 '비난 대상' · '옹호 대상' 이름을 따로 받는다.
자체 서버 Qwen4-35B-A3B-NVFP4 (돈 0). 호출 · 재시도 · 중단 보호장치는 llm_unified.ask 를 그대로 쓰고 프롬프트만 바꾼다
(정서 · 요구 · VAD 를 같이 안 묻는 짧은 출력 -> 건당 시간이 줄 것으로 기대, smoke 로 확인).
  python pipeline/advocacy_blame.py smoke [N]   -> 형식 · 속도 확인만 (정확도 아님). cache/unified/ab_smoke.json
  python pipeline/advocacy_blame.py issue [N]   -> 이슈 표본 (llm_issue_items.json 4,800) 중 앞 N 건. 이어달리기. cache/unified/ab_issue.jsonl   (서버 시간 · 승인 필요)
  python pipeline/advocacy_blame.py fold        -> cache/landscape/ab_issue.json (이슈별 비난 몫 · 옹호 몫 · 대상표 · 몰림 · 맞붙음 · 시각 6 칸 · 구간). 서버 안 씀.
집계 규칙 (고정): 대상 이름 = 댓글 원문에 있는 것만 (없으면 버림), 같은 이름 = 공백 · 끝 호칭 (대통령 · 의원 · 대표 · 씨 · 님) 뗀 같은 글자.
 인용구 (quote) 는 원문에 있는지 비율만 보고하고 센 값에는 안 씀 (설계 4절은 '이름 · 인용구 둘 다' 였으나, 말바꿔 쓴 인용구 때문에 맞는 대상까지 잃을 수 있어 이름만 필수로 함 - 승인 시 확인).
"""
import json, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ITEMS = "cache/landscape/llm_issue_items.json"
RAW = "cache/unified/ab_issue.jsonl"
SMOKE = "cache/unified/ab_smoke.json"
OUT = "cache/landscape/ab_issue.json"
NB, SEED = 200, 1207
SHOW, MIN_SHOW, MIN_CLASH = 6, 5, 10          # 대상표 줄 수 · 표시 문턱 (비난 + 옹호 댓글 수) · 맞붙음 문턱 (설계 4절, 제안값)
HON = re.compile(r"(대통령|의원|대표|씨|님)$")

GUIDE = """너는 뉴스 댓글을 코딩하는 연구 보조다. 댓글 하나를 읽고 아래 둘을 판정한다. 기사 제목은 맥락일 뿐, 판정 대상은 **댓글을 쓴 사람이 댓글에서 드러낸 것**이다. 댓글에 없는 것을 짐작해서 채우지 않는다.

[비난] 댓글이 잘못이나 책임을 돌리고 탓하는 대상. blame 에 적는다 (여럿이면 모두, 최대 3).
[옹호] 댓글이 편들고 감싸고 두둔하고 칭찬하며 지키는 대상. advocate 에 적는다 (여럿이면 모두, 최대 3).
 - name = 댓글에 나온 이름 · 호칭을 **댓글에 쓰인 글자 그대로**. quote = 근거가 된 댓글 속 구절 (원문 그대로).
 - 대상이 댓글에 직접 나오지 않으면 빈 목록 []. 이름을 추정해서 만들지 않는다.
 - name 은 **구체적인 사람 · 기관 · 정당 · 집단의 이름**만. 제도 · 사건 · 행위 · 일반어 (대통령 직책만, 계엄, 투표, 재판, 정부, 본인, 인간들, 가짜) 와 문장 조각은 이름이 아니므로 적지 않는다. 직책만 있어도 누구인지 댓글에서 분명하면 (예: 대통령 = 이재명) 쓰인 글자 그대로 적는다.
 - 한 대상을 비난했다고 다른 대상을 옹호한다고 보지 않고, 한 대상을 옹호했다고 다른 대상을 비난한다고 보지 않는다. 한 댓글에 둘 다 있을 수 있다.
 - 겉으로는 칭찬이지만 비꼬는 말이면 말하는 뜻대로 (조롱 = 비난). 사실만 전하거나 질문만 하면 둘 다 [].

출력은 JSON 하나만:
{"blame": [{"name": "", "quote": ""}], "advocate": [{"name": "", "quote": ""}]}"""


def prompt(x):
    return f"{GUIDE}\n\n[기사 제목] {x['title']}\n[댓글] {' '.join(x['text'].split())}"


def norm(n):
    s = re.sub(r"\s+", "", str(n))
    t = HON.sub("", s)
    return t if len(t) >= 2 else s


def clean(a, x):
    """한 댓글의 답 -> (비난 이름 집합, 옹호 이름 집합, 인용구 확인 (맞은 수, 전체), 이름 확인 (버린 수, 전체), 인용 예시)."""
    txt = "".join(x["text"].split()); res = {}; q_ok = q_all = d_all = d_bad = 0; ex = []
    for key in ("blame", "advocate"):
        S = set()
        for b in (a.get(key) or []) if isinstance(a.get(key) or [], list) else []:
            if not isinstance(b, dict) or not b.get("name"): continue
            d_all += 1; nm = "".join(str(b["name"]).split())
            if nm not in txt: d_bad += 1; continue
            S.add(norm(b["name"])); q = "".join(str(b.get("quote") or "").split())
            if q: q_all += 1; q_ok += (q in txt)
            if b.get("quote") and q in txt: ex.append((key, norm(b["name"]), " ".join(str(b["quote"]).split())[:80]))
        res[key] = S
    return res["blame"], res["advocate"], (q_ok, q_all), (d_bad, d_all), ex


def load_items():
    return json.load(open(ITEMS, encoding="utf-8"))["items"]


def run(items, path, tag):
    import threading, time
    from concurrent.futures import ThreadPoolExecutor
    import llm_unified as U
    U.prompt = prompt                                   # ask() 는 전역 prompt 를 부름
    done = set()
    if os.path.exists(path): done = {json.loads(l)["id"] for l in open(path, encoding="utf-8") if l.strip()}
    todo = [x for x in items if x["id"] not in done]
    print(f"{tag}: 전체 {len(items)} · 이미 {len(items) - len(todo)} · 남음 {len(todo)}", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True); t0 = time.time(); k = 0
    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(U.WORKERS) as ex:
        try:
            for o in ex.map(U.ask, todo):
                f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush(); k += 1
                if k % 50 == 0: print(f"  {k}/{len(todo)} · {time.time() - t0:.0f}초", flush=True)
        except U.ServerDown as e:
            print(f"중단: {e} (저장된 {k} 건은 남음, 다시 돌리면 이어서)"); return
    print(f"끝: {k} 건 · {time.time() - t0:.0f}초 (건당 {(time.time() - t0) / max(k, 1):.1f}초)")


def interleave(items, n=None):
    by = {}
    for x in items: by.setdefault(x["issue"], []).append(x)
    order = [x for grp in zip(*by.values()) for x in grp]       # 이슈마다 한 건씩 번갈아 (중간에 멈춰도 이슈별 표본 크기가 비슷)
    return order[:n] if n else order


def smoke(n):
    items = interleave(load_items(), n)
    p = "cache/unified/ab_smoke.jsonl"
    if os.path.exists(p): os.remove(p)
    run(items, p, "smoke")
    raw = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]; X = {x["id"]: x for x in items}
    ok = [o for o in raw if o["a"]]; secs = sorted(o["sec"] for o in raw if o["sec"]); toks = sorted(o["tokens"] for o in raw if o["tokens"])
    print(f"파싱 {len(ok)}/{len(raw)} · 건당 중앙 {secs[len(secs)//2] if secs else '-'}초 · 토큰 중앙 {toks[len(toks)//2] if toks else '-'}")
    out = []
    for o in raw:
        x = X[o["id"]]
        if o["a"]: b, a, q, d, ex = clean(o["a"], x); out.append(dict(id=o["id"], text=x["text"][:200], blame=sorted(b), advocate=sorted(a), 이름버림=d))
        else: out.append(dict(id=o["id"], text=x["text"][:200], 파싱실패=o["raw"][:100]))
    json.dump(out, open(SMOKE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in out[:12]: print("-", " ".join(r["text"].split())[:50], "|", r.get("blame"), r.get("advocate"))
    print("->", SMOKE)


def boot(idx_by_art, arts, y, rnd):
    """기사 단위 다시 뽑기로 몫의 95% 구간."""
    bs = []
    for _ in range(NB):
        pick = [i for a in rnd.choice(arts, len(arts)) for i in idx_by_art[a]]
        bs.append(y[pick].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return [float(lo), float(hi)]


def eff(c):
    v = np.array([x for x in c.values() if x > 0], float)
    if not len(v): return None
    p = v / v.sum(); return float(np.exp(-(p * np.log(p)).sum()))


def fold():
    from llm_issue_fold import slope_ci, day
    items = {x["id"]: x for x in load_items()}; raw = {}
    for l in open(RAW, encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            if o["id"] not in raw or (o["a"] and not raw[o["id"]]["a"]): raw[o["id"]] = o
    by = defaultdict(list); fail = Counter(); qa = Counter()
    for i, x in items.items():
        o = raw.get(i)
        if not o: continue
        if not o["a"]: fail[x["issue"]] += 1; continue
        b, a, q, d, ex = clean(o["a"], x); qa["q_ok"] += q[0]; qa["q_all"] += q[1]; qa["d_bad"] += d[0]; qa["d_all"] += d[1]
        by[x["issue"]].append(dict(x, b=b, a=a, ex=ex))
    rnd = np.random.RandomState(SEED); res = {}
    for k, L in by.items():
        n = len(L); t0 = min(day(x["date"]) for x in L); t = np.array([day(x["date"]) - t0 for x in L]); arts = [x["url"] for x in L]
        yb = np.array([1.0 if x["b"] else 0.0 for x in L]); ya = np.array([1.0 if x["a"] else 0.0 for x in L])
        cb = Counter(nm for x in L for nm in x["b"]); ca = Counter(nm for x in L for nm in x["a"])
        names = sorted(set(cb) | set(ca), key=lambda w: -(cb[w] + ca[w]))
        shown = [w for w in names if cb[w] + ca[w] >= MIN_SHOW][:SHOW]
        tg = [[w, cb[w], ca[w]] for w in shown]
        rest = [sum(cb[w] for w in names if w not in shown), sum(ca[w] for w in names if w not in shown)]
        clash = {w: min(cb[w], ca[w]) / (cb[w] + ca[w]) for w in names if cb[w] + ca[w] >= MIN_CLASH}
        ex = {}
        for x in L:
            for side, nm, q in x["ex"]:
                if nm in shown: ex.setdefault(nm, {"blame": [], "advocate": []})[side] += [q] if len(ex.get(nm, {"blame": [], "advocate": []})[side]) < 2 else []
        idx = defaultdict(list)
        for i, a_ in enumerate(arts): idx[a_].append(i)
        ua = sorted(set(arts)); order = np.argsort(t); tb = []
        for b_ in np.array_split(order, 6):
            tb.append(dict(from_day=float(t[b_].min()), to_day=float(t[b_].max()), n=len(b_), b=float(yb[b_].mean()), a=float(ya[b_].mean())))
        res[k] = dict(n=n, 파싱실패=fail[k], first=datetime.fromtimestamp(t0 * 86400).strftime("%Y-%m-%d"), 기간_일=float(t.max()),
                      B=float(yb.mean()), A=float(ya.mean()), B_ci=boot(idx, ua, yb, rnd), A_ci=boot(idx, ua, ya, rnd),
                      targets=tg, rest=rest, conc_b=(max(cb.values()) / sum(cb.values())) if cb else None, conc_a=(max(ca.values()) / sum(ca.values())) if ca else None,
                      eff_b=eff(cb), eff_a=eff(ca), clash=clash, ex=ex, bins=tb,
                      slope={"B": slope_ci(t, yb, arts, rnd), "A": slope_ci(t, ya, arts, rnd)})
        print(f"{k}: n {n} · 비난 {yb.mean():.0%} · 옹호 {ya.mean():.0%} · 대상 {[(w, cb[w], ca[w]) for w in shown[:3]]}", flush=True)
    meta = dict(built_at=datetime.now().strftime("%Y-%m-%d %H:%M"), source=RAW, model="Qwen4-35B-A3B-NVFP4",
                status="초벌 - 사람 대조 (κ ≥ .61) 전, 표본 값 (이슈마다 n 표시)",
                검사=dict(인용구_원문_있음=qa["q_ok"] / max(qa["q_all"], 1), 이름_원문_없어_버림=qa["d_bad"] / max(qa["d_all"], 1)),
                규칙=f"대상표 {SHOW} 줄 · 표시 문턱 {MIN_SHOW} · 맞붙음 문턱 {MIN_CLASH} (제안값, 승인 전)")
    json.dump(dict(meta=meta, issues=res), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("검사", meta["검사"], "->", OUT)


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else ""
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if m == "smoke": smoke(n or 20)
    elif m == "issue": run(interleave(load_items(), n), RAW, "issue")
    elif m == "fold": fold()
    else: sys.exit(__doc__)
