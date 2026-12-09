# -*- coding: utf-8 -*-
"""LLM 이슈 표본 집계 (12/07, 비용 없음). cache/unified/issue.jsonl (llm_unified.py issue) + llm_issue_items.json
-> cache/landscape/llm_issue.json : 이슈별 '표본 값' (n 표시), 사람 대조 전 초벌.
값: 정서 1순위 6 범주 몫 · 분노 1순위 몫 · 감정 없음 몫 · VAD 평균 · 요구 몫 (애매 몫 따로) · 책임 댓글 몫 · 많이 나온 책임 대상.
시간: 댓글 시각 6 칸별 몫 (칸마다 n) + 경과 일 OLS 기울기 (하루당 %p) 구간 = 기사 단위 다시 뽑기 200 (D151 와 같음, 0 걸치면 뚜렷한 변화 없음).
fold 정의는 llm_unified.fold (집계 규칙 고정). python pipeline/llm_issue_fold.py
"""
import json, os, re, sys
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "cache/landscape/llm_issue.json"
NB, SEED = 200, 1207


def day(s):
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").timestamp() / 86400


def slope(t, y):
    t = np.asarray(t, float); y = np.asarray(y, float)
    if len(t) < 10 or t.std() < 1e-9: return None
    return float(np.polyfit(t, y, 1)[0])


def slope_ci(t, y, arts, rnd):
    s0 = slope(t, y)
    if s0 is None: return None
    ua = sorted(set(arts)); idx = defaultdict(list)
    for i, a in enumerate(arts): idx[a].append(i)
    bs = []
    for _ in range(NB):
        pick = [i for a in rnd.choice(ua, len(ua)) for i in idx[a]]
        b = slope(t[pick], y[pick])
        if b is not None: bs.append(b)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [s0 * 100, float(lo) * 100, float(hi) * 100]          # 하루당 %p


def norm_name(n):
    return re.sub(r"\s+", "", str(n))


def main():
    from llm_unified import fold
    from emotion_cats import CAT2NAME
    items = {x["id"]: x for x in json.load(open("cache/landscape/llm_issue_items.json", encoding="utf-8"))["items"]}
    raw = {}
    for l in open("cache/unified/issue.jsonl", encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            if o["id"] not in raw or (o["a"] and not raw[o["id"]]["a"]): raw[o["id"]] = o
    by = defaultdict(list); fail = Counter()
    for i, x in items.items():
        o = raw.get(i)
        if not o or not o["a"]: fail[x["issue"]] += 1; continue
        f = fold(o["a"])
        by[x["issue"]].append(dict(x, f=f, a=o["a"]))
    rnd = np.random.RandomState(SEED); res = {}
    for k, L in by.items():
        n = len(L); t0 = min(day(x["date"]) for x in L)
        t = np.array([day(x["date"]) - t0 for x in L]); arts = [x["url"] for x in L]
        emo = Counter(x["f"]["emo1"] for x in L)
        vad = np.array([[x["a"].get("vad", {}).get(c, np.nan) for c in "vad"] for x in L], float)
        req = [x["f"]["req"] for x in L]; rq = [r for r in req if r is not None]
        bl = [x["a"].get("blame") or [] for x in L]
        bn = Counter(norm_name(b.get("name")) for B in bl for b in B if b.get("name"))
        y = dict(요구=np.array([1.0 if r == 1 else 0.0 for r in req]), 분노=np.array([1.0 if x["f"]["anger1"] else 0.0 for x in L]),
                 책임=np.array([1.0 if B else 0.0 for B in bl]))
        # 시각 6 칸 (표본이 칸마다 같은 개수라 칸 사이 몫을 바로 견줄 수 있음)
        order = np.argsort(t); bins = np.array_split(order, 6); tb = []
        for b in bins:
            tb.append(dict(from_day=float(t[b].min()), to_day=float(t[b].max()), n=len(b),
                           요구=float(y["요구"][b].mean()), 분노=float(y["분노"][b].mean()), 책임=float(y["책임"][b].mean())))
        res[k] = dict(n=n, 파싱실패=fail[k], 첫날=datetime.fromtimestamp(t0 * 86400).strftime("%Y-%m-%d"), 기간_일=float(t.max()),
            정서={CAT2NAME.get(c, c): v / n for c, v in emo.most_common()}, 분노1순위=float(y["분노"].mean()),
            VAD=dict(v=float(np.nanmean(vad[:, 0])), a=float(np.nanmean(vad[:, 1])), d=float(np.nanmean(vad[:, 2]))),
            요구=float(np.mean([r == 1 for r in rq])) if rq else None, 요구_애매=float(np.mean([x["f"]["req_ambig"] for x in L])),
            책임_있음=float(y["책임"].mean()), 책임_대상=[[a, c] for a, c in bn.most_common(8)],
            시각칸=tb, 기울기={m: slope_ci(t, y[m], arts, rnd) for m in y})
        print(f"{k}: n {n} · 분노1순위 {y['분노'].mean():.0%} · 요구 {res[k]['요구']:.0%} · 책임 {y['책임'].mean():.0%} · 요구 기울기 {res[k]['기울기']['요구'] and round(res[k]['기울기']['요구'][0],2)}", flush=True)
    meta = dict(built_at=datetime.now().strftime("%Y-%m-%d %H:%M"), source="cache/unified/issue.jsonl", model="Qwen4-35B-A3B-NVFP4",
                status="초벌 - 사람 대조 (κ ≥ .61) 전, 표본 값 (이슈마다 n 표시)", 기울기="하루당 %p, [값, 구간 하한, 상한], 기사 단위 다시 뽑기 200 · 95%")
    json.dump(dict(meta=meta, issues=res), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("->", OUT)


if __name__ == "__main__":
    main()
