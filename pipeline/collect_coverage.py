# -*- coding: utf-8 -*-
"""
D77 수집 기록 보고서 (설계 docs/coverage.md, 결과 보기 전에 고정해 커밋 acce0e6) -> {SPLIT}/coverage.json · docs/coverage_report.md   (요청 없음, 받아 둔 자료만)

기사 (D70 기사 = index_arts.json) 마다 최상위 댓글 수 (삭제 포함) · 받은 자리 · 수집 몫 · 작성자 삭제 몫 · 관찰 시간.
주제마다 삭제 추이 (전부 받은 기사, 후반 − 전반) · M5 Manski 경계 (삭제 댓글 유해 0 / 1).
python pipeline/collect_coverage.py   (index_data.py · social_mbti.py 다음)
"""
import json, os, sys, zlib
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import NB, clean

SPLIT = AX.SPLIT


def half_diff(h, x):
    """시각 순서로 반 나눠 x (NaN 빼고) 후반 평균 − 전반 평균, 반마다 5 개 이상 (D70 M5 와 같은 규칙)"""
    o = np.argsort(h, kind="stable"); x = x[o]; k = len(x) // 2; a, b = x[:k], x[k:]
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return float(b.mean() - a.mean()) if len(a) >= 5 and len(b) >= 5 else np.nan


def boot(v, rg):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 5: return dict(n=int(len(v)), mean=None, ci=None)
    B = [v[rg.integers(0, len(v), len(v))].mean() for _ in range(NB)]
    return dict(n=int(len(v)), mean=float(v.mean()), ci=[float(np.quantile(B, .025)), float(np.quantile(B, .975))])


def run(T):
    import topics
    b = json.load(open(f"{SPLIT}/{T}/base.json", encoding="utf-8")); A = b["articles"]; t0 = datetime.fromisoformat(b["issue"]["t0"])
    hours = lambda s: (datetime.fromisoformat(s[:19]) - t0).total_seconds() / 3600
    d = topics.load()[T]["d"]; X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); want = {x["u"]: x for x in X}
    IC = json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8")); Tc = IC["Tc"]
    RAW = {}
    for line in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
        r = json.loads(line)
        if r.get("u") in want and "comments" in r: RAW[r["u"]] = r
    rows = []
    for u, x in want.items():
        r = RAW.get(u)
        if r is None: rows.append(dict(i=x["i"], miss=True)); continue
        c = r.get("count") or {}; cs = [z for z in r["comments"] if z.get("level", 1) in (1, None) or not z.get("parent_no")]
        dele = [z for z in cs if str(z.get("deleted")) == "True"]
        C = int(c.get("comment") or 0); G = len(cs)
        vis = IC["a"].get(str(x["i"]), []); hv = np.array([v[0] for v in vis if v[0] is not None], float)
        sv = np.array([np.nan if v[5] is None else v[5] for v in vis if v[0] is not None], float)
        hd = np.array([hours(z["date"]) for z in dele if z.get("date")], float)
        dl = np.array([v[1] for v in vis if v[1] is not None], float)
        row = dict(i=x["i"], big=x["big"], C=C, expose=int(c.get("exposeCount") or 0), del_user=int(c.get("delCommentByUser") or 0), del_mon=int(c.get("delCommentByMon") or 0),
                   blind=int(c.get("blindCommentByUser") or 0), G=G, G_del=len(dele), cov=G / C if C else None, full=bool(C and G >= C),
                   del_share=(c.get("delCommentByUser") or 0) / C if C else None, obs=float(Tc - x["h"]) if x.get("h") is not None else None,
                   late48=float((dl > 48).mean()) if len(dl) else None)
        if row["full"] and len(hv) + len(hd):
            h = np.concatenate([hv, hd]); isd = np.concatenate([np.zeros(len(hv)), np.ones(len(hd))])
            row["del_trend"] = half_diff(h, isd)
            row["m5_obs"] = half_diff(hv, sv)
            row["m5_lo"] = half_diff(h, np.concatenate([sv, np.zeros(len(hd))]))
            row["m5_hi"] = half_diff(h, np.concatenate([sv, np.ones(len(hd))]))
        rows.append(row)
    R = [r for r in rows if not r.get("miss")]; rg = np.random.default_rng([77, zlib.crc32(T.encode())])
    tot = lambda k, S=R: int(sum(r[k] for r in S))
    full = [r for r in R if r["full"]]; big = [r for r in R if r["big"]]
    S = dict(n=len(rows), matched=len(R), C=tot("C"), G=tot("G"), del_user=tot("del_user"), del_mon=tot("del_mon"), blind=tot("blind"),
             full_share=len(full) / len(R) if R else None, C_full_share=tot("C", full) / tot("C") if R else None, C_big_share=tot("C", big) / tot("C") if R else None,
             cov_big_med=float(np.median([r["cov"] for r in big if r["cov"] is not None])) if big else None,
             del_share=tot("del_user") / tot("C") if R else None, del_share_med=float(np.median([r["del_share"] for r in R if r["del_share"] is not None])),
             obs_min=float(min(r["obs"] for r in R if r["obs"] is not None)), obs_lt48=sum(1 for r in R if r["obs"] is not None and r["obs"] < 48),
             late48=float(np.nanmean([r["late48"] for r in R if r["late48"] is not None])), Tc=Tc, Tc_src=IC.get("Tc_src"))
    for k in ("del_trend", "m5_obs", "m5_lo", "m5_hi"): S[k] = boot([r.get(k, np.nan) for r in full], rg)
    print(f"{T}: 기사 {S['matched']}/{S['n']} · 전부 받음 {100 * S['full_share']:.0f}% (댓글 몫 {100 * S['C_full_share']:.0f}%) · 큰 기사 댓글 몫 {100 * S['C_big_share']:.0f}% · 큰 기사 수집 몫 가운데 {S['cov_big_med']}"
          f" · 작성자 삭제 {100 * S['del_share']:.1f}% · 운영 삭제 {S['del_mon']} · 가림 {S['blind']} · 관찰 최소 {S['obs_min']:.0f}h (<48h {S['obs_lt48']}) · 삭제 추이 {S['del_trend']['mean']} {S['del_trend']['ci']}"
          f" · M5 관찰 {S['m5_obs']['mean']} · 경계 [{S['m5_lo']['mean']}, {S['m5_hi']['mean']}]")
    return S, rows


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    out = {T: run(T) for T in order}
    json.dump(clean(dict(D="D77", topic={T: out[T][0] for T in order}, articles={T: out[T][1] for T in order}, order=order)), open(f"{SPLIT}/coverage.json", "w", encoding="utf-8"), ensure_ascii=False)
    report({T: out[T][0] for T in order}, order)


def report(S, order):
    p = lambda v, k=0: "—" if v is None else f"{100 * v:.{k}f}%"
    f = lambda v, k=3: "—" if v is None else f"{v:+.{k}f}"
    ci = lambda o: "—" if o["mean"] is None else f"{f(o['mean'])} [{f(o['ci'][0])}, {f(o['ci'][1])}] (기사 {o['n']})"
    L = ["# D77 수집 기록 보고서", "", "`python pipeline/collect_coverage.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [coverage.md](coverage.md) (결과 보기 전에 고정, 커밋 acce0e6). 기사 = D70 기사 (댓글 30 이상). 받아 둔 자료만 씀 (요청 없음).", "",
         "## 얼마나 받았나", "", "| 주제 | 기사 | 최상위 댓글 (삭제 포함) | 받은 자리 | 전부 받은 기사 | 그 기사들의 댓글 몫 | 큰 기사 댓글 몫 | 큰 기사 수집 몫 가운데 |", "|---|---|---|---|---|---|---|---|"]
    for T in order:
        s = S[T]; L.append(f"| {T} | {s['matched']} / {s['n']} | {s['C']:,} | {s['G']:,} | {p(s['full_share'])} | {p(s['C_full_share'])} | {p(s['C_big_share'])} | {p(s['cov_big_med'])} |")
    L += ["", "## 지워진 것 · 관찰 시간", "", "| 주제 | 작성자 삭제 (몫) | 기사 삭제 몫 가운데 | 운영 삭제 · 가림 | Tc (출처) | 관찰 최소 · 48h 미만 기사 | 받은 댓글 중 지연 48h 넘는 몫 |", "|---|---|---|---|---|---|---|"]
    for T in order:
        s = S[T]; L.append(f"| {T} | {s['del_user']:,} ({p(s['del_share'], 1)}) | {p(s['del_share_med'], 1)} | {s['del_mon']} · {s['blind']} | {s['Tc']:.0f}h ({s['Tc_src']}) | {s['obs_min']:.0f}h · {s['obs_lt48']} | {p(s['late48'], 1)} |")
    L += ["", "## 삭제가 지수를 얼마나 흔들 수 있나 (전부 받은 기사)", "", "삭제 추이 = 삭제 자리 몫 후반 − 전반 (삭제 포함 시각 순서). M5 경계 = 삭제 댓글 유해 점수를 0 / 1 로 넣고 같은 반 나누기 - 가정 없는 최대 폭. 관찰 = 지금 방식 (보이는 댓글만).", "",
          "| 주제 | 삭제 추이 | M5 관찰 | M5 아래 경계 (삭제 = 0) | M5 위 경계 (삭제 = 1) |", "|---|---|---|---|---|"]
    for T in order:
        s = S[T]; L.append(f"| {T} | {ci(s['del_trend'])} | {ci(s['m5_obs'])} | {ci(s['m5_lo'])} | {ci(s['m5_hi'])} |")
    L.append("")
    open("docs/coverage_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
