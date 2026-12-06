# -*- coding: utf-8 -*-
"""
D80 판단은 '무엇에 비해' (설계 docs/compare_ref.md, 결과 보기 전에 고정해 커밋 48380b1) -> {SPLIT}/ref_levels.json · docs/ref_levels_report.md   (요청 없음, LLM 없음)

아무 뉴스 = 기준 말뭉치 v2 (10/28 얼림) 의 댓글 30 이상 기사에 주제와 같은 계산 (D78 수준 · 기울기, M1 · M2 기사 값) → REML / 평균 + 다시 뽑기.
주제와의 차이 = 짝지은 다시 뽑기 (각 200) 차의 95%.
python pipeline/ref_levels.py   (curves.py 다음)
"""
import json, os, sys, zlib
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import MINC, NB, clean
from multilevel import reml
from curves import level, slope, FLOOR

SPLIT = AX.SPLIT; REF = os.getenv("REF_DIR", "cache/ref/v2")
LV = ["rep", "draw", "host"]; SL = ["rep", "host"]; AXS = ["time", "rank"]


def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)


def ref_articles():
    pub, body = {}, {}
    for line in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(line)
        if x.get("published"): pub[x["u"]] = datetime.fromisoformat(str(x["published"])[:19])
        if x.get("text"): body[x["u"]] = x["text"]
    zc = np.load(f"{REF}/bge_comment.npz", allow_pickle=True); EC = {str(k): v for k, v in zip(zc["keys"], zc["emb"])}
    za = np.load(f"{REF}/bge_article.npz", allow_pickle=True); EA = {str(k): v for k, v in zip(za["keys"], za["emb"])}
    HS = json.load(open("cache/hostile/scores.json", encoding="utf-8")); arts = []
    for line in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(line); p = pub.get(r["u"])
        cs = sorted([c for c in r.get("comments", []) if c.get("text") and str(c.get("deleted")) != "True" and c.get("date")], key=lambda c: c["date"])
        if p is None or len(cs) < MINC: continue
        dl = np.array([max((datetime.fromisoformat(c["date"][:19]) - p).total_seconds() / 3600, 0.0) for c in cs]); n = len(cs)
        a = EA.get(body.get(r["u"], ""))
        draw = np.full(n, np.nan)
        if a is not None:
            a = unit(np.asarray(a, "float32"))
            for j, c in enumerate(cs):
                if c["text"] in EC: draw[j] = 1 - float(unit(np.asarray(EC[c["text"]], "float32")) @ a)
        L = np.array([c.get("likes") or 0 for c in cs], float); k = n // 2
        arts.append(dict(u=r["u"], rep=np.array([1.0 if (c.get("reply_count") or 0) > 0 else 0.0 for c in cs]), draw=draw,
                         host=np.array([HS[c["text"]][1] if c["text"] in HS else np.nan for c in cs], float),
                         ax=dict(time=np.log2(np.maximum(dl, FLOOR)), rank=(np.arange(n) + .5) / n),
                         M1=float(np.log(max(np.median(dl[dl <= 48]), FLOOR))) if (dl <= 48).sum() >= 10 else np.nan,
                         M2=float(L[:k].sum() / L.sum() - .5) if L.sum() > 0 else np.nan))
    return arts


def boot_pool(v, s, rg):
    """REML μ + 기사 다시 뽑기 200 의 μ 들"""
    y, s2 = np.array(v), np.array(s) ** 2; mu, t2, _ = reml(y, s2); B = []
    for _ in range(NB):
        j = rg.integers(0, len(y), len(y)); B.append(reml(y[j], s2[j])[0])
    return float(mu), np.array(B), float(np.sqrt(t2)), len(y)


def boot_mean(v, rg):
    y = np.array([z for z in v if np.isfinite(z)]); return float(y.mean()), np.array([y[rg.integers(0, len(y), len(y))].mean() for _ in range(NB)]), len(y)


def summ(mu, B, n, tau=None):
    return dict(mu=mu, ci=[float(np.quantile(B, .025)), float(np.quantile(B, .975))], n=n, **({"tau": tau} if tau is not None else {}))


def diff(a, b):
    d = a[1] - b[1]; return dict(d=a[0] - b[0], ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    R = ref_articles(); print(f"아무 뉴스 기사 (댓글 {MINC} 이상) {len(R)}")
    rg = np.random.default_rng([80, 0]); ref, refB = dict(level={}, slope={a: {} for a in AXS}), {}
    for f in LV:
        v, s = [], []
        for A in R:
            y = A[f][np.isfinite(A[f])]
            if len(y) >= (10 if f == "draw" else MINC): val, se = level(f, y); v.append(val); s.append(se)
        mu, B, tau, n = boot_pool(v, s, rg); ref["level"][f] = summ(mu, B, n, tau); refB[("level", f)] = (mu, B)
    for ax in AXS:
        for f in SL:
            v, s = [], []
            for A in R:
                m = np.isfinite(A[f]); r = slope(A["ax"][ax][m], A[f][m], f == "rep") if m.sum() >= MINC else None
                if r: v.append(r[0]); s.append(r[1])
            mu, B, tau, n = boot_pool(v, s, rg); ref["slope"][ax][f] = summ(mu, B, n, tau); refB[("slope", ax, f)] = (mu, B)
    for k in ("M1", "M2"):
        mu, B, n = boot_mean([A[k] for A in R], rg); ref[k] = summ(mu, B, n); refB[k] = (mu, B)
    cmp = {}
    for T in order:
        X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); rt = np.random.default_rng([80, zlib.crc32(T.encode())]); c = dict(level={}, slope={a: {} for a in AXS})
        for f in LV:
            P = [x["cv"]["lv"][f] for x in X if x.get("cv") and f in x["cv"]["lv"]]
            mu, B, _, _ = boot_pool([p["v"] for p in P], [p["se"] for p in P], rt); c["level"][f] = diff((mu, B), refB[("level", f)])
        for ax in AXS:
            for f in SL:
                P = [x["cv"]["sl"][ax][f] for x in X if x.get("cv") and f in x["cv"]["sl"].get(ax, {})]
                mu, B, _, _ = boot_pool([p["v"] for p in P], [p["se"] for p in P], rt); c["slope"][ax][f] = diff((mu, B), refB[("slope", ax, f)])
        for k in ("M1", "M2"):
            mu, B, _ = boot_mean([x["v"].get(k) if x["v"].get(k) is not None else np.nan for x in X], rt); c[k] = diff((mu, B), refB[k])
        cmp[T] = c
        g = lambda o: f"{o['d']:+.4f} [{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}]"
        print(f"{T} - 아무 뉴스: 수준 " + " · ".join(f"{f} {g(c['level'][f])}" for f in LV) + " · M1 " + g(c["M1"]) + " · M2 " + g(c["M2"]))
    json.dump(clean(dict(D="D80", ref=ref, compare=cmp, n_ref=len(R), order=order)), open(f"{SPLIT}/ref_levels.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(ref, cmp, order, len(R))


def report(ref, cmp, order, n):
    g = lambda o: f"{o['d']:+.4f} [{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}]" + (" **" + ("높음" if o["ci"][0] > 0 else "낮음") + "**" if o["ci"][0] > 0 or o["ci"][1] < 0 else " 구별 안 됨")
    r = lambda o: f"{o['mu']:+.4f} [{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}] (기사 {o['n']})"
    L = ["# D80 아무 뉴스와 견주기 결과", "", f"`python pipeline/ref_levels.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [compare_ref.md](compare_ref.md) (결과 보기 전에 고정, 커밋 48380b1). 아무 뉴스 = 기준 말뭉치 v2 댓글 30 이상 기사 {n} 개. 차이 = 주제 − 아무 뉴스, 짝지은 다시 뽑기 95%.", "",
         "## 아무 뉴스 값", "", "| 값 | 아무 뉴스 |", "|---|---|"]
    for f in LV: L.append(f"| 수준 {f} | {r(ref['level'][f])} |")
    for ax in AXS:
        for f in SL: L.append(f"| 기울기 {ax} {f} | {r(ref['slope'][ax][f])} |")
    for k in ("M1", "M2"): L.append(f"| {k} 기사 평균 | {r(ref[k])} |")
    L += ["", "## 주제 − 아무 뉴스", "", "| 값 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for f in LV: L.append(f"| 수준 {f} | " + " | ".join(g(cmp[T]["level"][f]) for T in order) + " |")
    for ax in AXS:
        for f in SL: L.append(f"| 기울기 {ax} {f} | " + " | ".join(g(cmp[T]["slope"][ax][f]) for T in order) + " |")
    for k in ("M1", "M2"): L.append(f"| {k} | " + " | ".join(g(cmp[T][k]) for T in order) + " |")
    L += ["", "조심: 기준 말뭉치의 답글 받음 = reply_count > 0 (지운 답글 포함일 수 있음), 원거리 = 임베딩 있는 댓글 (기사마다 무작위 20 까지) 만. 기준 말뭉치도 같은 수집 방식 (정렬별 앞 · 뒤 쪽).", ""]
    open("docs/ref_levels_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
