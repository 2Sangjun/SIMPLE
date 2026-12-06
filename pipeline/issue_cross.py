# -*- coding: utf-8 -*-
"""
12/03 이슈 간 상호작용 탐색 (등급 = 탐색, 새 수집 없음, LLM 없음) -> cache/landscape/issue_cross.json · docs/issue_cross_report.md
같은 말뭉치 안 이슈 쌍마다 (말뭉치끼리는 시기가 겹치지 않아 안 봄):
 A 시간 선후: 이슈별 6 시간 댓글 수 (댓글 작성 시각, 이슈 main 기사) 의 시차 상관. 시차 -6 ~ +6 칸 (±36 시간), 최대 |상관| 시차.
   기준 = 한 이슈 곡선을 원형으로 밀어 본 값 (무작위 밀기 500 번), 표본 수 부족하면 판정 안 함.
 B 같은 작성자: 가림 ID (앞 4 글자 + ****) 로 이슈 둘에 다 댓글 단 사람 몫, 기준 = 말뭉치 전체 ID 에서 같은 크기로 무작위 두 번 뽑음 (500 번), 배수 = 관측 ÷ 기대.
   가림 ID 는 충돌이 있어 사람 수가 아니라 '겹침 정도' 비교로만.
python pipeline/issue_cross.py
"""
import json, os, sys
from datetime import datetime
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import topics
from issue_keywords import SRC_ALL, members

STEP = 6; PD = 24 // 6; LAGS = range(-6, 7); NP = 500; MINN = 200   # 6 시간 칸 · 시차 ±6 칸 · 기준 500 번 · 이슈 댓글 200 미만이면 안 봄 (탐색용)


def rows(p):
    with open(p, encoding="utf-8") as f:
        for l in f:
            if l.strip(): yield json.loads(l)


def comments_by_url(ts):
    T = topics.load(); out = {}
    for t in ts:
        for x in rows(f"{T[t]['d']}/full_comments.jsonl"):
            u = (x.get("u") or "").split("?")[0]
            if u in out: continue
            cs = []
            for c in x.get("comments", []):
                if str(c.get("deleted")) == "True" or not c.get("date") or not c.get("text"): continue
                try: ts_ = datetime.strptime(c["date"][:19], "%Y-%m-%dT%H:%M:%S")
                except Exception: continue
                cs.append((ts_, (c.get("author_masked_id") or "")))
            out[u] = cs
    return out


def xcorr(a, b, lag):
    """lag > 0: a 가 b 보다 lag 칸 앞섬 (a[t] 와 b[t + lag])"""
    if lag > 0: x, y = a[:-lag], b[lag:]
    elif lag < 0: x, y = a[-lag:], b[:lag]
    else: x, y = a, b
    if len(x) < 8 or x.std() == 0 or y.std() == 0: return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def best(a, b):
    r = [(xcorr(a, b, l), l) for l in LAGS]; r = [z for z in r if np.isfinite(z[0])]
    return max(r, key=lambda z: abs(z[0])) if r else (np.nan, 0)


def main():
    F = members("main"); rg = np.random.default_rng(1203); res = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        C = comments_by_url(ts); iss = {}
        for i, v in F[name].items():
            ev = [e for u in v for e in C.get(u, [])]
            if len(ev) >= MINN: iss[i] = ev
        if len(iss) < 2: continue
        t0 = min(e[0] for ev in iss.values() for e in ev); t1 = max(e[0] for ev in iss.values() for e in ev)
        nb = int((t1 - t0).total_seconds() // (STEP * 3600)) + 1
        ser = {}; ids = {}; pool = {a for ev in iss.values() for _, a in ev if a}; plist = sorted(pool)
        for i, ev in iss.items():
            s = np.zeros(nb)
            for t, _ in ev: s[int((t - t0).total_seconds() // (STEP * 3600))] += 1
            ser[i] = s; ids[i] = {a for _, a in ev if a}
        pairs = []
        for a, b in combinations(iss, 2):
            r, lag = best(ser[a], ser[b]); null = []
            for k in range(1, nb // PD):   # 하루 단위로만 밀어 하루 리듬은 지킴 (가능한 밀기 전부)
                rr, _l = best(ser[a], np.roll(ser[b], k * PD)); null.append(abs(rr) if np.isfinite(rr) else 0)
            p_t = float((1 + (np.array(null) >= abs(r)).sum()) / (1 + len(null))) if np.isfinite(r) else None
            A, B = ids[a], ids[b]; both = len(A & B); exp = len(A) * len(B) / max(1, len(pool)); lift = both / exp if exp else None
            nul = []
            for _ in range(NP):
                sa = set(rg.choice(plist, len(A), replace=False)); sb = set(rg.choice(plist, len(B), replace=False)); nul.append(len(sa & sb))
            p_s = float((1 + (np.array(nul) >= both).sum()) / (1 + NP)); both = both / max(1, len(A | B)); nul = [x / max(1, len(A | B)) for x in nul]
            pairs.append(dict(a=a, b=b, nc_a=len(iss[a]), nc_b=len(iss[b]), r=r, lag_steps=lag, lead=("a 먼저" if lag > 0 else "b 먼저" if lag < 0 else "동시"),
                              p_time=p_t, shared=both, shared_null=float(np.mean(nul)), p_shared=p_s, lift=lift, ids_a=len(A), ids_b=len(B)))
        res[name] = dict(bins=nb, step_h=STEP, start=t0.isoformat(), issues={i: len(ev) for i, ev in iss.items()}, pairs=pairs)
        print(name, nb, {i: len(e) for i, e in iss.items()})
    json.dump(res, open("cache/landscape/issue_cross.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# 이슈 간 상호작용 탐색 (12/03, 등급 = 탐색)", "", "새 수집 없음. 같은 말뭉치 안 이슈 쌍만. A = 6 시간 댓글 수 시차 상관 (기준 = 하루 단위 원형 밀기 전부, 하루 수 적으면 p 하한이 큼), B = 두 이슈 다 댓글 단 가림 ID 몫 (기준 = 말뭉치 전체 ID 무작위 뽑기, 많이 쓰는 사람이 여러 이슈에 다 쓰는 효과는 못 가려냄). 가림 ID 충돌 있음.", ""]
    for n, r in res.items():
        L += [f"## {n}", f"6 시간 칸 {r['bins']} · 이슈 댓글 수 {r['issues']}", "", "| 이슈 a | 이슈 b | 시차 상관 | 먼저 | 칸 | p(시간) | 같은 ID 몫 | 기준 | 배수 | p(ID) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(r["pairs"], key=lambda z: z["p_time"] if z["p_time"] is not None else 9):
            L.append(f"| {p['a']} | {p['b']} | {p['r']:.2f} | {p['lead']} | {p['lag_steps']} | {p['p_time']} | {p['shared']:.3f} | {p['shared_null']:.3f} | {p['lift']:.1f} | {p['p_shared']:.3f} |")
        L.append("")
    open("docs/issue_cross_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
