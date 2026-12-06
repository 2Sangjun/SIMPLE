# -*- coding: utf-8 -*-
"""
D91 보도 쪽 곡선 (설계 docs/press.md, 결과 보기 전에 고정해 커밋 36ae87d) -> {SPLIT}/press.json · docs/press_report.md   (요청 없음, LLM 없음)

관심 규모 = 기사당 댓글 분포 (c ≥ 1 ~ 4096), 판정 = 중앙값 log(c+1), 정치 섹션 뺀 기사, 0 기사 없는 표본은 1 이상만.
보도 다원성 = 실질 언론사 수 exp(H) 희소화 곡선, 판정 = 함께 있는 가장 큰 격자 n. 날마다 = 가장 적은 날 기사 수로 맞춤.
이슈 확장 = 키워드 거리 R 분포 · 날마다 · 기울기 (기준 없음). 감정화 = 각성 분포 · 날마다 (탐색, 판정 없음).
python pipeline/press.py   (ref_sections.py 다음)
"""
import json, os, re, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import tol, verdict
from interaction import is_pol

NOZERO = {"지방선거"}
SPLIT = AX.SPLIT; CG = 2 ** np.arange(13); NG = [10, 20, 50, 100, 200, 500, 1000, 2000]; MIX = 20000; DMIN = 10


def heff(x):
    _, c = np.unique(x, return_counts=True); p = c / c.sum(); return float(np.exp(-(p * np.log(p)).sum()))


def oid(u):
    m = re.search(r"/article/(\d+)/", u or ""); return m.group(1) if m else None


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; CEN, _ = centroids()
    RA = [json.loads(l) for l in open(f"{REF}/articles.jsonl", encoding="utf-8")]
    cnt = {}
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cnt[r["u"]] = ((r.get("count") or {}).get("comment")) or 0
    RS = {s: dict(c=np.array([cnt[a["u"]] for a in RA if a["sec"] == s and a["u"] in cnt], float), o=np.array([oid(a["u"]) for a in RA if a["sec"] == s and oid(a["u"])])) for s in SEC}
    print("기준 섹션 " + " · ".join(f"{s} 댓글 파일 {len(RS[s]['c'])} · 기사 {len(RS[s]['o'])}" for s in SEC))
    rg = np.random.default_rng([91, 0]); TOP = {}
    for T in order:
        A = AX.J(T, "base")["articles"]; E = topic_emb(T)
        # 11/25 고침: 기사 목록의 rc 는 원댓글 + 답글 - 기준 말뭉치 (count.comment = 원댓글) 와 같은 단위로 댓글창의 count.comment 를 씀 (없는 기사는 모두 rc 0)
        CC = {}
        for l in open(f"{topics.load()[T]['d']}/full_comments.jsonl", encoding="utf-8-sig"):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("count"): CC[r["u"]] = (r["count"].get("comment") or 0)
        rt = np.random.default_rng([91, zlib.crc32(T.encode())]); X = []
        for a in A:
            e = E.get(a.get("u")); es = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))] if e is not None else None
            X.append(dict(c=float(CC[a.get("u")] if a.get("u") in CC else (a.get("rc_adj") if a.get("rc_adj") is not None else (a.get("rc") or 0))), s=a.get("s") or "?", sec=es, pol=is_pol(a.get("u"), es),
                          R=a.get("R"), aro=(a.get("va") or [None, None])[1], h=a.get("h")))
        o = {}
        # 1. 관심 규모
        cond = T in NOZERO;   # 설계: 0 기사 없는 표본 = 수집이 댓글 있는 기사만 받은 주제 (topics.py - 지방선거 옛 표본, 삭제 댓글로 0 이 된 기사 1 건이 있어도)
        J = [x for x in X if x["pol"] is False]; J = J if len(J) >= 5 else X
        if cond: J = [x for x in J if x["c"] >= 1]
        lab = [x["sec"] for x in J if x["sec"]]; w = {s: lab.count(s) / max(len(lab), 1) for s in SEC}
        y = np.log(np.array([x["c"] for x in J]) + 1); ccdf = lambda c: np.array([(c >= g).mean() for g in CG])
        RC = {s: (RS[s]["c"][RS[s]["c"] >= 1] if cond else RS[s]["c"]) for s in SEC}
        def mix(M, r):
            return np.concatenate([RC[s][r.integers(0, len(RC[s]), int(round(w[s] * M)))] for s in SEC if w[s] > 0 and len(RC[s])])
        big = mix(MIX, rg); ref_med = float(np.median(np.log(big + 1))); TB, RB, TC, RCc = [], [], [], []
        for _ in range(NB):
            t = y[rt.integers(0, len(y), len(y))]; r = mix(len(y), rg); TB.append(np.median(t)); RB.append(np.median(np.log(r + 1))); TC.append(ccdf(np.exp(t) - 1)); RCc.append(ccdf(r))
        D = np.array(TB) - np.array(RB); dl = float(np.std([np.median(np.log(RC[s] + 1)) for s in SEC if len(RC[s])], ddof=1)); lo, hi = np.quantile(D, [.025, .975])
        DC = np.array(TC) - np.array(RCc); clo, chi = np.quantile(DC, .025, axis=0), np.quantile(DC, .975, axis=0)
        o["scale"] = dict(cond=cond, n=len(J), judge="그 밖" if J is not X and any(x["pol"] is False for x in X) else "모두", topic=float(np.median(y)), ref=ref_med, d=float(np.median(y) - ref_med), d_ci=[float(lo), float(hi)], delta=dl,
                          verdict=verdict(float(lo), float(hi), dl), curve=dict(c=CG, topic=ccdf(np.exp(y) - 1), ref=ccdf(big), differ=[int(np.sign(a) if a * b > 0 else 0) for a, b in zip(clo, chi)]),
                          all_median=float(np.median(np.log(np.array([x["c"] for x in X]) + 1))))
        # 2. 보도 다원성
        so = np.array([x["s"] for x in X]); lab = [x["sec"] for x in X if x["sec"]]; w2 = {s: lab.count(s) / max(len(lab), 1) for s in SEC}
        nmax_ref = min(len(RS[s]["o"]) / w2[s] for s in SEC if w2[s] > 0); grid = [n for n in NG if n <= len(so)]
        def rdraw(n, r):
            parts = [RS[s]["o"][r.choice(len(RS[s]["o"]), min(len(RS[s]["o"]), int(round(w2[s] * n))), replace=False)] for s in SEC if w2[s] > 0]
            return heff(np.concatenate(parts))
        tc = {n: [heff(so[rt.choice(len(so), n, replace=False)]) for _ in range(NB)] for n in grid}
        rc_ = {n: [rdraw(n, rg) for _ in range(NB)] for n in grid if n <= nmax_ref}
        ns = max(rc_); D = np.array(tc[ns]) - np.array(rc_[ns]); lo, hi = np.quantile(D, [.025, .975])
        dl = float(np.std([np.mean([heff(RS[s]["o"][rg.choice(len(RS[s]["o"]), ns, replace=False)]) for _ in range(50)]) for s in SEC if len(RS[s]["o"]) >= ns], ddof=1))
        days = {}
        for x in X:
            if x["h"] is not None: days.setdefault(int(x["h"] // 24), []).append(x["s"])
        dd = {d: np.array(v) for d, v in sorted(days.items()) if len(v) >= DMIN}; nd = min(len(v) for v in dd.values()) if dd else None
        o["plural"] = dict(n_art=len(so), outlets=int(len(set(so))), grid=grid, topic=[float(np.mean(tc[n])) for n in grid], ref=[float(np.mean(rc_[n])) if n in rc_ else None for n in grid],
                           n_star=ns, t_star=float(np.mean(tc[ns])), r_star=float(np.mean(rc_[ns])), d_ci=[float(lo), float(hi)], delta=dl, verdict=verdict(float(lo), float(hi), dl),
                           day_n=nd, day=[dict(d=d, v=float(np.mean([heff(v[rt.choice(len(v), nd, replace=False)]) for _ in range(50)])), n=int(len(v))) for d, v in dd.items()])
        # 3 · 4. 이슈 확장 · 감정화 (주제만)
        for key, f in (("expand", "R"), ("emo", "aro")):
            Z = [(x["h"] / 24, x[f]) for x in X if x[f] is not None and x["h"] is not None]; t = np.array([z[0] for z in Z]); v = np.array([z[1] for z in Z], float)
            tcn = t - t.mean(); sl = float(tcn.dot(v - v.mean()) / tcn.dot(tcn)); B = []
            for _ in range(NB):
                j = rt.integers(0, len(v), len(v)); tt = t[j] - t[j].mean(); B.append(tt.dot(v[j] - v[j].mean()) / tt.dot(tt))
            lo, hi = np.quantile(B, [.025, .975]); db = {}
            for tt, vv in zip(t, v): db.setdefault(int(tt), []).append(vv)
            o[key] = dict(n=len(v), mean=float(v.mean()), q=np.quantile(v, np.linspace(.05, .95, 19)), slope=sl, slope_ci=[float(lo), float(hi)],
                          slope_read=("넓어짐" if key == "expand" else "올라감") if lo > 0 else ("좁아짐" if key == "expand" else "내려감") if hi < 0 else "0 을 걸침",
                          day=[dict(d=d, m=float(np.mean(z)), e=float(1.96 * np.std(z, ddof=1) / np.sqrt(len(z))) if len(z) > 1 else None, n=len(z)) for d, z in sorted(db.items()) if len(z) >= 5])
        TOP[T] = o; s_, p_ = o["scale"], o["plural"]
        print(f"{T}: 관심 규모 중앙값 {np.exp(s_['topic']) - 1:.0f} vs {np.exp(s_['ref']) - 1:.0f} 댓글 {s_['verdict']}{' (1 이상만)' if cond else ''} ({s_['judge']} {s_['n']}) | 다원성 n {ns}: {p_['t_star']:.1f} vs {p_['r_star']:.1f} 곳 {p_['verdict']} | 확장 기울기 {o['expand']['slope']:+.4f}/일 {o['expand']['slope_read']} | 감정화 (탐색) {o['emo']['slope']:+.4f}/일 {o['emo']['slope_read']}")
    json.dump(clean(tol(dict(D="D91", topic=TOP, order=order))), open(f"{SPLIT}/press.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    report(TOP, order)


def report(TOP, order):
    L = ["# D91 보도 쪽 곡선 - 결과", "", "`python pipeline/press.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [press.md](press.md) (결과 보기 전에 고정, 커밋 36ae87d). 네 주제 = 개발용 (D65).", "",
         "## 관심 규모 - 기사당 댓글 (판정 = 중앙값, 같은 섹션 구성 보통 뉴스 D82, 정치 섹션 뺀 기사 D87)", "",
         "| 주제 | 판정 기사 | 중앙값 주제 · 보통 뉴스 (댓글) | 차이 log [95%] | 판정 | 댓글 달린 몫 · 10 이상 · 100 이상 · 1000 이상 (주제 · 보통 뉴스) |", "|---|---|---|---|---|---|"]
    for T in order:
        s = TOP[T]["scale"]; c = s["curve"]; ix = [0, 4, 7, 10]
        L.append(f"| {T} | {s['judge']} {s['n']}{' (1 이상만 - 0 기사 없는 표본)' if s['cond'] else ''} | {np.exp(s['topic']) - 1:.0f} · {np.exp(s['ref']) - 1:.0f} | {s['d']:+.2f} [{s['d_ci'][0]:+.2f}, {s['d_ci'][1]:+.2f}] | **{s['verdict']}** | " + " · ".join(f"{c['topic'][j]:.2f} / {c['ref'][j]:.2f}" for j in ix) + " |")
    L += ["", "## 보도 다원성 - 실질 언론사 수 (기사 n 개를 뽑았을 때, 희소화 곡선)", "", "| 주제 | 기사 · 언론사 | 곡선 (n: 주제 / 보통 뉴스) | 판정 n | 주제 · 보통 뉴스 | 판정 |", "|---|---|---|---|---|---|"]
    for T in order:
        p = TOP[T]["plural"]
        L.append(f"| {T} | {p['n_art']} · {p['outlets']} | " + " · ".join(f"{n}: {a:.1f}/{'—' if b is None else f'{b:.1f}'}" for n, a, b in zip(p["grid"], p["topic"], p["ref"])) + f" | {p['n_star']} | {p['t_star']:.1f} · {p['r_star']:.1f} [{p['d_ci'][0]:+.1f}, {p['d_ci'][1]:+.1f}] | **{p['verdict']}** |")
    L += ["", "날마다 실질 언론사 수 (그날 기사를 가장 적은 날 수로 맞춤):", ""]
    for T in order:
        p = TOP[T]["plural"]; L.append(f"- {T} (n {p['day_n']}): " + " ".join(f"{z['d'] + 1}일 {z['v']:.1f}" for z in p["day"]))
    L += ["", "## 이슈 확장 (키워드 거리) · 감정화 (각성, 탐색) - 날이 갈수록 (주제만, 보통 뉴스 기준 없음)", "", "| 주제 | 확장: 기울기 / 일 [95%] | 읽기 | 감정화 (탐색): 기울기 / 일 [95%] | 읽기 |", "|---|---|---|---|---|"]
    for T in order:
        e, m = TOP[T]["expand"], TOP[T]["emo"]
        L.append(f"| {T} | {e['slope']:+.4f} [{e['slope_ci'][0]:+.4f}, {e['slope_ci'][1]:+.4f}] | {e['slope_read']} | {m['slope']:+.4f} [{m['slope_ci'][0]:+.4f}, {m['slope_ci'][1]:+.4f}] | {m['slope_read']} |")
    L += ["", "이슈 확장은 검색어 · 거르기 (D08 · D09) 에 좌우됨. 감정화는 수렴 검사를 못 넘어 결론에 쓰지 않음 (arousal_check_report.md)."]
    open("docs/press_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
