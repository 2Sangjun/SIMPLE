# -*- coding: utf-8 -*-
"""
SIMPLE Index 기사 지수 + 관계 (D71, 11/21 - 설계 docs/article_index.md, 결과 보기 전에 고정해 커밋 7b98063) -> {SPLIT}/article_index.json · docs/article_index_report.md   (LLM 없음)

단위 = 키워드 주제. 기사를 시각 순서로, 전반부 · 후반부 = 기사 수로 반씩.
  A1 보도 집중성   B = (σ−μ)/(σ+μ) 기사 사이 간격    기준 = 하루 중 시각 그대로 · 날짜만 무작위 1,000 번   고른 보도 ↔ 보도 물결
  A2 이슈 관심 주기     log((후반부 기사당 댓글+1)/(전반부+1))   0   관심 쇠퇴 ↔ 관심 고조
  A3 이슈 확장     R 뒤 − 앞                           0   범위 축소 ↔ 범위 확장
  A4 보도 각성 추이 각성 뒤 − 앞                         0   각성 하강 ↔ 각성 상승
  A5 출처 다양성 추이 언론사 엔트로피 뒤 − 앞 (분모 log 주제 언론사 수)  0  출처 집중 ↔ 출처 다원화
A2 ~ A5 구간 = 반마다 기사 다시 뽑기 200 번 95%.
관계: 댓글 30 이상 기사 (D70 index_arts.json) 의 기사 특성 넷 → M1 ~ M6, 주제 안 순위 ρ, 순열 1,000, BH q.
python pipeline/article_index.py   (social_mbti.py 다음)
"""
import json, os, sys, zlib
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import clean, HALF

RCK = "rc_adj"                                           # D73: A2 는 오른쪽 잘림 바로잡은 기사당 댓글
SPLIT = AX.SPLIT; NB = 200; NNULL = 1000; NPERM = 1000
rng = np.random.default_rng(71)
IDX = [("A1", "보도 집중성", "burstiness / news wave", ("고른 보도", "보도 물결")),        # 이름 = docs/simple_terms.md (D72)
       ("A2", "이슈 관심 주기", "issue-attention cycle", ("관심 쇠퇴", "관심 고조")),
       ("A3", "이슈 확장", "issue expansion", ("범위 축소", "범위 확장")),
       ("A4", "보도 각성 추이", "emotional arousal", ("각성 하강", "각성 상승")),
       ("A5", "출처 다양성 추이", "source diversity", ("출처 집중", "출처 다원화"))]
PROP = [("aro", "각성"), ("R", "키워드 거리"), ("crowd", "붐빔 (보도 밀도)"), ("pos", "이슈 안 위치")]
MS = ["M1", "M2", "M3", "M4", "M5", "M6"]


def tc(T):
    """수집 시각 (index_data.py: collected_at, 없으면 마지막 댓글 = 하한, D73)"""
    return json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8"))["Tc"]


def fref():
    from ref_null import load
    return np.sort(np.concatenate([np.array(v, float) for v in load()["pace"].values()]))


FREF = fref()


def burst(h):
    g = np.diff(np.sort(h)); m, s = g.mean(), g.std()
    return float((s - m) / (s + m)) if s + m > 0 else np.nan


def ent(src, K):
    _, c = np.unique(src, return_counts=True); p = c / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(K)) if K > 1 else 0.0


def half_stats(A, K):
    """A = 시각 순서 기사 목록 → (앞, 뒤) 값 dict"""
    def one(S):
        va = np.array([a["va"][1] for a in S if a.get("va")], float)
        return dict(A2=float(np.mean([a.get(RCK) or 0 for a in S])), A3=float(np.mean([a["R"] for a in S if a.get("R") is not None])),
                    A4=float(va.mean()) if len(va) else np.nan, A5=ent(np.array([a.get("s") or "?" for a in S]), K))
    k = len(A) // 2; return one(A[:k]), one(A[k:])


def diff(e, l):
    return dict(A2=float(np.log((l["A2"] + 1) / (e["A2"] + 1))), A3=l["A3"] - e["A3"], A4=l["A4"] - e["A4"], A5=l["A5"] - e["A5"])


AXI = ("time", "rank")


def ols(x, y):
    xm = x.mean(); S = ((x - xm) ** 2).sum()
    return float(((x - xm) * (y - y.mean())).sum() / S) if S > 0 else np.nan


def bins79(x, ax):
    return np.floor(x).astype(int) if ax == "time" else np.minimum((x * 10).astype(int), 9)


def d79(T, A, H, K):
    """D79 (docs/article_curves.md): 기사 값 수준 + OLS 기울기 (축 둘) + 칸 곡선, A5 = 칸 곡선만. 기사 다시 뽑기 200, 판정 없음"""
    rg = np.random.default_rng([79, zlib.crc32(T.encode())]); n = len(A)
    X = dict(time=H / 24.0, rank=(np.arange(n) + .5) / n)                  # time = 주제 시작부터 날 (선형), rank = 기사 순위
    V = dict(A2=np.log(np.array([a.get("rc_adj") or 0 for a in A], float) + 1), A3=np.array([np.nan if a.get("R") is None else a["R"] for a in A], float),
             A4=np.array([a["va"][1] if a.get("va") else np.nan for a in A], float))
    src = np.array([a.get("s") or "?" for a in A]); q = lambda B: [float(np.nanquantile(B, .025)), float(np.nanquantile(B, .975))]
    out = dict(level={}, slope={ax: {} for ax in AXI}, curve={ax: {} for ax in AXI}, n=n, span_days=float(H.max() / 24))
    for k, y in V.items():
        ok = np.isfinite(y); yy = y[ok]
        out["level"][k] = dict(n=int(ok.sum()), mean=float(yy.mean()), ci=q([yy[rg.integers(0, len(yy), len(yy))].mean() for _ in range(NB)]))
        for ax in AXI:
            x = X[ax][ok]; Bs = []
            for _ in range(NB):
                j = rg.integers(0, len(yy), len(yy)); Bs.append(ols(x[j], yy[j]))
            out["slope"][ax][k] = dict(v=ols(x, yy), ci=q(Bs))
            rows, bb = [], bins79(x, ax)
            for c in np.unique(bb):
                w = yy[bb == c]
                if len(w) < 5: continue
                rows.append(dict(k=int(c), x=float(c + .5) if ax == "time" else float((c + .5) / 10), m=float(w.mean()), n=int(len(w)), share=float(len(w) / len(yy)),
                                 **dict(zip(("lo", "hi"), q([w[rg.integers(0, len(w), len(w))].mean() for _ in range(NB)])))))
            out["curve"][ax][k] = rows
    out["level"]["A5"] = dict(n=n, mean=ent(src, K), ci=q([ent(src[rg.integers(0, n, n)], K) for _ in range(NB)]))
    for ax in AXI:
        rows, bb = [], bins79(X[ax], ax)
        for c in np.unique(bb):
            w = src[bb == c]
            if len(w) < 5: continue
            rows.append(dict(k=int(c), x=float(c + .5) if ax == "time" else float((c + .5) / 10), m=ent(w, K), n=int(len(w)), share=float(len(w) / n),
                             **dict(zip(("lo", "hi"), q([ent(w[rg.integers(0, len(w), len(w))], K) for _ in range(NB)])))))
        out["curve"][ax]["A5"] = rows
    return out


def topic(T, b):
    rng = np.random.default_rng([71, zlib.crc32(T.encode())])                  # 주제마다 씨앗 고정 - 주제 순서 · 수와 무관하게 재현
    A = sorted([a for a in b["articles"] if a.get("h") is not None], key=lambda a: a["h"])
    t0 = datetime.fromisoformat(b["issue"]["t0"]); K = len({a.get("s") or "?" for a in A}); k = len(A) // 2
    H = np.array([a["h"] for a in A])
    # D73: 수집 시각 하한 T_c = 마지막 댓글 시각, 기사당 댓글 = rc ÷ F(T_c − 기사 시각) (F = 기준 말뭉치 지연 누적)
    Tc = tc(T); Fo = np.searchsorted(FREF, Tc - H, side="right") / len(FREF)
    for a, f in zip(A, Fo): a["rc_adj"] = (a.get("rc") or 0) / max(f, 1e-3)
    global RCK
    RCK = "rc"; e0, l0 = half_stats(A, K); a2_raw = float(np.log((l0["A2"] + 1) / (e0["A2"] + 1))); RCK = "rc_adj"
    e, l = half_stats(A, K); v = diff(e, l)
    # A1: 하루 중 시각 그대로, 날짜만 무작위
    tod = np.array([(t0.hour + t0.minute / 60 + h) % 24 for h in H]); day0 = -(t0.hour + t0.minute / 60); nd = int(np.ceil((H.max() - day0) / 24))
    null = []
    for _ in range(NNULL):
        hs = day0 + 24 * rng.integers(0, nd, len(H)) + tod; hs = hs[(hs >= 0) & (hs <= H.max())]
        null.append(burst(hs))
    v["A1"] = burst(H); q = np.quantile(null, [.025, .5, .975])
    L = {"A1": IDX[0][3][1] if v["A1"] > q[2] else IDX[0][3][0] if v["A1"] < q[0] else "판별 안 됨"}
    ci = {"A1": [float(q[0]), float(q[2])]}
    E, Lt = A[:k], A[k:]; B = {m: [] for m in ("A2", "A3", "A4", "A5")}
    for _ in range(NB):
        bs = diff(*[one for one in half_stats([E[i] for i in rng.integers(0, len(E), len(E))] + [Lt[i] for i in rng.integers(0, len(Lt), len(Lt))], K)])
        for m in B: B[m].append(bs[m])
    for aid, _, _, poles in IDX[1:]:
        c = [float(np.nanquantile(B[aid], .025)), float(np.nanquantile(B[aid], .975))]; ci[aid] = c
        L[aid] = poles[1] if c[0] > 0 else poles[0] if c[1] < 0 else "판별 안 됨"
    # 대표 기사 = 반마다 댓글 가장 많은 기사
    rep = lambda S: (lambda a: dict(i=a.get("_i"), ti=a.get("ti") or "", s=a.get("s"), h=a["h"], rc=a.get("rc") or 0, u=a.get("u") or "", R=a.get("R"), aro=(a.get("va") or [None, None])[1]))(max(S, key=lambda a: a.get("rc") or 0))
    # 화면 근거 (지수와 같은 정의): 6 시간마다 ±12 시간 창 값 · 시간당 기사 수
    ts = np.arange(0, H.max() + 6, 6); win = []
    for t in ts:
        S = [a for a, h in zip(A, H) if abs(h - t) <= HALF]
        if len(S) < 5: win.append(dict(t=float(t), n=len(S))); continue
        va = np.array([a["va"][1] for a in S if a.get("va")], float)
        win.append(dict(t=float(t), n=len(S), cpa=float(np.mean([a.get("rc_adj") or 0 for a in S])), R=float(np.mean([a["R"] for a in S if a.get("R") is not None])),
                        aro=float(va.mean()) if len(va) else None, ent=ent(np.array([a.get("s") or "?" for a in S]), K)))
    hourly = np.bincount(np.floor(H).astype(int)).tolist()
    D79 = d79(T, A, H, K)
    # 지표 공간 화면용 기사 값 (url → A2 = log(rc_adj+1) · A3 = 키워드 거리 R · A4 = 각성) - d79 의 V 와 같은 값
    json.dump({a["u"]: dict(A2=float(np.log((a.get("rc_adj") or 0) + 1)), A3=a.get("R"), A4=(a.get("va") or [None, None])[1]) for a in A if a.get("u")},
              open(f"{SPLIT}/{T}/art_vals.json", "w", encoding="utf-8"), ensure_ascii=False)
    out = dict(d79=D79, Tc=float(Tc), F_last=float(Fo.min()), A2_raw=a2_raw, early_raw_A2=e0["A2"], late_raw_A2=l0["A2"], n=len(A), outlets=K, win=win, hourly=hourly, split_h=float(H[k]), span=float(H.max()), v=v, ci=ci, L=L, null_mid=float(q[1]),
               early=e, late=l, rep=dict(early=rep(E), late=rep(Lt)), t0=b["issue"]["t0"])
    print(f"{T}: 기사 {len(A)} · 경계 {H[k]:.0f}h · " + " · ".join(f"{a} {L[a]}" for a, *_ in IDX))
    return out, A


def relation(order, ALL):
    rows = []
    for T in order:
        f = f"{SPLIT}/{T}/index_arts.json"
        if not os.path.exists(f): continue
        A = ALL[T]; H = np.array([a["h"] for a in A]); byi = {a["_i"]: a for a in A}
        for x in json.load(open(f, encoding="utf-8")):
            a = byi.get(x["i"])
            if a is None: continue
            rows.append(dict(T=T, aro=(a.get("va") or [np.nan, np.nan])[1], R=a.get("R", np.nan), crowd=float((np.abs(H - a["h"]) <= HALF).sum() - 1),
                             pos=float((H < a["h"]).mean()), **{m: (x["v"].get(m) if x["v"].get(m) is not None else np.nan) for m in MS}))
    Ts = np.array([r["T"] for r in rows])
    def prank(vals):                                         # 주제마다 순위 0 ~ 1 (NaN 그대로)
        out = np.full(len(vals), np.nan)
        for T in order:
            m = (Ts == T) & np.isfinite(vals)
            if m.sum() > 1: out[m] = (np.argsort(np.argsort(vals[m])) + .5) / m.sum()
        return out
    res, ps = [], []
    for p, pn in PROP:
        x = prank(np.array([r[p] if r[p] is not None else np.nan for r in rows], float))
        for m in MS:
            y = prank(np.array([r[m] for r in rows], float)); ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 30: res.append(dict(prop=p, name=pn, m=m, n=int(ok.sum()), rho=None, p=None)); ps.append(np.nan); continue
            r0 = float(np.corrcoef(x[ok], y[ok])[0, 1]); xs, ys, ts = x[ok], y[ok], Ts[ok]; cnt = 0
            for _ in range(NPERM):
                xp = xs.copy()
                for T in order:
                    mm = ts == T; xp[mm] = rng.permutation(xp[mm])
                cnt += abs(np.corrcoef(xp, ys)[0, 1]) >= abs(r0)
            pv = (cnt + 1) / (NPERM + 1); res.append(dict(prop=p, name=pn, m=m, n=int(ok.sum()), rho=r0, p=pv)); ps.append(pv)
    ps = np.array(ps); ok = np.isfinite(ps); q = np.full(len(ps), np.nan)
    if ok.any():
        pv = ps[ok]; o = np.argsort(pv); qq = pv[o] * len(pv) / (np.arange(len(pv)) + 1); qq = np.minimum.accumulate(qq[::-1])[::-1]; tmp = np.empty(len(pv)); tmp[o] = np.minimum(qq, 1); q[ok] = tmp
    for r, qv in zip(res, q): r["q"] = None if not np.isfinite(qv) else float(qv); r["sig"] = r["q"] is not None and r["q"] < .05
    return dict(n=len(rows), cells=res)


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; TP, ALL = {}, {}
    for T in order:
        b = AX.J(T, "base")
        for i, a in enumerate(b["articles"]): a["_i"] = i
        TP[T], _ = topic(T, b); ALL[T] = [a for a in b["articles"] if a.get("h") is not None]
    REL = relation(order, ALL)
    for c in REL["cells"]:
        if c["sig"]: print(f"관계 {c['name']} → {c['m']}: ρ {c['rho']:+.2f} · q {c['q']:.3f}")
    json.dump(clean(dict(D="D71", index=[dict(id=a, name=n, term=t, poles=p) for a, n, t, p in IDX], topics=TP, relation=REL, order=order, props=PROP)),
              open(f"{SPLIT}/article_index.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(TP, REL, order)


def report(TP, REL, order):
    f = lambda v, k=2: "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:+.{k}f}"
    L = ["# SIMPLE Index 기사 지수 첫 결과 (D71)", "", "`python pipeline/article_index.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [article_index.md](article_index.md) (결과 보기 전에 고정, 커밋 7b98063). 네 주제 = 개발용 (D65).", "",
         "## 기사 지수 - 주제마다 유형 (값 · 95% 구간, A1 은 하루 주기 지킨 무작위 B 의 2.5 ~ 97.5 분위)", "", "| 지수 | 양 끝 | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    for a, n, t, p in IDX:
        L.append(f"| {a} {n} ({t}) | {p[0]} ↔ {p[1]} | " + " | ".join(f"**{TP[T]['L'][a]}** {f(TP[T]['v'][a])} [{f(TP[T]['ci'][a][0])}, {f(TP[T]['ci'][a][1])}]" for T in order) + " |")
    L += ["", "조심: A1 은 네 주제 모두 보도 물결 - 주제끼리 가르지 못함 (하루 주기를 빼도 보도는 몰려 나옴). A2 오른쪽 잘림은 D73 으로 바로잡음 (아래). A3 · A5 는 효과가 작음 (± .01 ~ .07).",
          "", "D73 A2 오른쪽 잘림 바로잡음 (수집 시각 하한 T_c = 마지막 댓글, F = 기준 말뭉치 지연 누적): " + " · ".join(f"{T} T_c {TP[T]['Tc']:.0f}h · 가장 늦은 기사 F {TP[T]['F_last']:.2f} · 바로잡기 전 {TP[T]['A2_raw']:+.2f} → {TP[T]['v']['A2']:+.2f}" for T in order) + " - 잘림은 작음.", "", "| 주제 | 기사 | 전반부 · 후반부 경계 | 기사당 댓글 앞 → 뒤 | R 앞 → 뒤 | 각성 앞 → 뒤 | 언론사 엔트로피 앞 → 뒤 |", "|---|---|---|---|---|---|---|"]
    for T in order:
        e, l = TP[T]["early"], TP[T]["late"]
        L.append(f"| {T} | {TP[T]['n']} | {TP[T]['split_h']:.0f}h / {TP[T]['span']:.0f}h | {e['A2']:.0f} → {l['A2']:.0f} | {e['A3']:.3f} → {l['A3']:.3f} | {e['A4']:.3f} → {l['A4']:.3f} | {e['A5']:.3f} → {l['A5']:.3f} |")
    L += ["", "## D79 기사 지수 - 분포의 성질 (docs/article_curves.md, 판정 없음 · 값 [95%])", "", "| 지수 | 축 | " + " | ".join(order) + " |", "|---|---|" + "---|" * len(order)]
    nm = dict(A2="log(기사당 댓글+1)", A3="키워드 거리 R", A4="기사 각성", A5="언론사 엔트로피/ln K")
    for k in ("A2", "A3", "A4", "A5"):
        L.append(f"| {k} {nm[k]} 수준 | - | " + " | ".join(f"{TP[T]['d79']['level'][k]['mean']:.3f} [{TP[T]['d79']['level'][k]['ci'][0]:.3f}, {TP[T]['d79']['level'][k]['ci'][1]:.3f}]" for T in order) + " |")
        if k == "A5": continue
        for ax, an in (("time", "하루마다"), ("rank", "첫 → 끝 기사")):
            L.append(f"| {k} 기울기 | {an} | " + " | ".join(f"{f(TP[T]['d79']['slope'][ax][k]['v'], 4)} [{f(TP[T]['d79']['slope'][ax][k]['ci'][0], 4)}, {f(TP[T]['d79']['slope'][ax][k]['ci'][1], 4)}]" for T in order) + " |")
    L += ["", f"## 관계 - 기사 특성 → 댓글 지표 (댓글 30 이상 기사 {REL['n']}, 주제 안 순위 ρ, BH q) · 전부 탐색", "", "| 기사 특성 | " + " | ".join(MS) + " |", "|---|" + "---|" * len(MS)]
    for p, pn in PROP:
        cs = {c["m"]: c for c in REL["cells"] if c["prop"] == p}
        L.append(f"| {pn} | " + " | ".join(("**" if cs[m]["sig"] else "") + f"{f(cs[m]['rho'])}" + (f" (q {cs[m]['q']:.3f})**" if cs[m]["sig"] else "") for m in MS) + " |")
    L += ["", "M1 주의 감쇠 속도 (클수록 느린 감쇠) · M2 선착 집중 · M3 상호작용성 추이 · M4 주제 이탈 · M5 유해 표현 추이 · M6 의견 양극화 추이. 굵게 = q < .05. 원인 주장 아님.", ""]
    open("docs/article_index_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
