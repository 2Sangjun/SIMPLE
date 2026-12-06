# -*- coding: utf-8 -*-
"""
Social MBTI (D70, 11/21 - 설계 docs/social_mbti.md, 결과 보기 전에 고정해 커밋 ef7d0f5) -> {SPLIT}/social_mbti.json · docs/social_mbti_report.md   (LLM 없음)

단위 = 기사 (댓글 30 이상). 기사 시간 = 댓글 순서, 전반부 · 후반부.
  M1 주의 감쇠 속도   log(첫 48 시간 댓글 지연 가운데값)            기준 = log(아무 뉴스 반감 2.92 시간, ref_null.py)  빠른 감쇠 ↔ 느린 감쇠
  M2 선착 집중 전반부 공감 몫 − 0.5                              기준 0   고른 분배 ↔ 선착 집중
  M3 상호작용성 추이  답글 받은 몫 뒤 − 앞                              기준 0   상호작용 감소 ↔ 상호작용 증가
  M4 주제 이탈    기사-댓글 거리 d 뒤 − 앞                          기준 0   주제 유지 ↔ 주제 이탈
  M5 무례 추이     D50 유해성 뒤 − 앞 (반마다 점수 5 이상)              기준 0   완화 ↔ 격화
  M6 의견 양극화 추이   4p(1−p) 뒤 − 앞 (편 판정 30 이상 기사, 반마다 판정 댓글로) 기준 0  수렴 ↔ 양극화
유형: 기사 안 댓글 다시 뽑기 200 번 95% 구간이 기준점 위 = 오른쪽 극, 아래 = 왼쪽 극, 걸치면 '판별 안 됨'.
축 수: 지표끼리 순위 상관 (변별 .70) + 평행 분석 (Horn 1965, 95 분위).
기사들 자체의 경향: 주제 안 6 시간마다 ±12 시간 창 - 기사 수 · 기사당 댓글 · 키워드 거리 R · 기사 정서 va · 언론사 다양성 · 기사 유형 몫.
python pipeline/social_mbti.py
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr, rankdata
import axes as AX

SPLIT = AX.SPLIT; MINC = 30; NB = 200; REF_HALF = 2.92; STEP, HALF = 6, 12; NPA = 1000
rng = np.random.default_rng(70)
ASP = [("M1", "주의 감쇠 속도", "collective attention decay", ("빠른 감쇠", "느린 감쇠"), np.log(REF_HALF)),     # 이름 = docs/simple_terms.md (D72)
       ("M2", "선착 집중", "cumulative advantage / social influence bias", ("고른 분배", "선착 집중"), 0.0),
       ("M3", "상호작용성 추이", "interactivity", ("상호작용 감소", "상호작용 증가"), 0.0),
       ("M4", "주제 이탈", "topic decay", ("주제 유지", "주제 이탈"), 0.0),
       ("M5", "유해 표현 추이", "toxicity escalation", ("완화", "격화"), 0.0),
       ("M6", "의견 양극화 추이", "opinion polarization", ("수렴", "양극화"), 0.0)]


def summ(C):
    """C = 기사 댓글 배열 dict (시각 순서로 정렬된 h, delay, d, likes, nrep, host, side) → 지표 값 6"""
    n = len(C["h"]); k = n // 2; a, b = slice(0, k), slice(k, n); out = {}
    dl = C["delay"][(C["delay"] >= 0) & (C["delay"] <= 48)]
    out["M1"] = float(np.log(max(np.median(dl), 1 / 60))) if len(dl) >= 10 else np.nan
    L = C["likes"]; out["M2"] = float(L[a].sum() / L.sum() - 0.5) if L.sum() > 0 else np.nan
    r = C["nrep"] > 0; out["M3"] = float(r[b].mean() - r[a].mean())
    d = C["d"]; da, db = d[a][np.isfinite(d[a])], d[b][np.isfinite(d[b])]
    out["M4"] = float(db.mean() - da.mean()) if len(da) >= 5 and len(db) >= 5 else np.nan
    hs = C["host"]; ha, hb = hs[a][np.isfinite(hs[a])], hs[b][np.isfinite(hs[b])]
    out["M5"] = float(hb.mean() - ha.mean()) if len(ha) >= 5 and len(hb) >= 5 else np.nan
    s = C["side"]; lab = s != 0
    if lab.sum() >= MINC:
        sa, sb = s[a][lab[a]], s[b][lab[b]]
        con = lambda x: 4 * (x == 1).mean() * (1 - (x == 1).mean()) if len(x) >= 5 else np.nan
        out["M6"] = float(con(sb) - con(sa))
    else: out["M6"] = np.nan
    return out


def clean(o):
    """NaN · inf → None (브라우저 JSON 은 NaN 을 못 읽음), numpy → 파이썬"""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


def series(C):
    """화면 근거: 댓글 순서 열 칸마다 값 + 도착 곡선 (댓글 몫 0 ~ 100% 의 지연)"""
    n = len(C["h"]); bins = np.array_split(np.arange(n), 10); L = C["likes"].sum(); out = []
    nz = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 4)
    for b in bins:
        s = C["side"][b]; lab = s != 0; d = C["d"][b]; hs = C["host"][b]
        out.append(dict(k=int(b[0]), n=len(b), delay=nz(np.nanmedian(C["delay"][b])) if np.isfinite(C["delay"][b]).any() else None, likes=nz(C["likes"][b].sum() / L) if L else None,
                        rep=nz((C["nrep"][b] > 0).mean()), d=nz(np.nanmean(d)) if np.isfinite(d).any() else None, host=nz(np.nanmean(hs)) if np.isfinite(hs).any() else None,
                        ga=nz((s[lab] == 1).mean()) if lab.sum() >= 3 else None, nlab=int(lab.sum())))
    dl = np.sort(C["delay"][np.isfinite(C["delay"])])
    arr = [round(float(np.quantile(dl, q)), 3) for q in np.linspace(0, 1, 21)] if len(dl) else []
    return dict(bins=out, arrive=arr, half=n // 2)


def samples(R, k):
    """사례: 전반부 · 후반부 공감 많은 댓글 셋씩 [지연, 공감, 답글 수, 편, 글 80 자]"""
    f = lambda S: [[round(r[1], 2) if r[1] is not None else None, r[4] or 0, r[9] or 0, r[6] or "", r[7] or ""] for r in sorted(S, key=lambda r: -(r[4] or 0))[:3]]
    return dict(early=f(R[:k]), late=f(R[k:]))


def articles(T):
    """index_data.py 의 index_comments.json (쟁점 없이 기사 전부) 을 읽음. 줄을 예전 cm 칸 [h, 지연, d, -, 공감, -, 편, 글, -, 답글] 로 옮겨 아래 식은 그대로"""
    b = AX.J(T, "base"); A = b["articles"]; out = []
    IC = json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8"))
    for i, rows in IC["a"].items():
            R = [[r[0], r[1], r[2], None, r[3], None, r[6], r[7], None, r[4], r[5]] for r in rows if r[0] is not None]
            if len(R) < MINC: continue
            R.sort(key=lambda r: r[0]); a = A[int(i)]
            C = dict(h=np.array([r[0] for r in R], float), delay=np.array([r[1] if r[1] is not None else np.nan for r in R], float),
                     d=np.array([r[2] if r[2] is not None else np.nan for r in R], float), likes=np.array([r[4] or 0 for r in R], float),
                     nrep=np.array([r[9] or 0 for r in R], float), host=np.array([np.nan if r[10] is None else r[10] for r in R], float),
                     side=np.array([1 if r[6] == "가" else -1 if r[6] == "나" else 0 for r in R]))
            v = summ(C); B = {m: [] for m in v}; rg = np.random.default_rng([70, zlib.crc32(T.encode()), int(i)])   # 기사마다 씨앗 고정 - 읽는 순서 · 다른 주제와 무관하게 재현
            for _ in range(NB):
                ix = np.sort(rg.integers(0, len(R), len(R))); bs = summ({k: x[ix] for k, x in C.items()})
                for m in v: B[m].append(bs[m])
            ci = {m: [float(np.nanquantile(B[m], .025)), float(np.nanquantile(B[m], .975))] if np.isfinite(B[m]).sum() > 100 else None for m in v}
            se = {m: float(np.nanstd(B[m], ddof=1)) if np.isfinite(B[m]).sum() > 100 else None for m in v}   # D76 다층 추정의 s_i (같은 뽑기)
            out.append(dict(T=T, i=int(i), g=a.get("g"), h=a.get("h"), s=a.get("s"), rc=a.get("rc") or 0, n=len(R), big=(a.get("rc") or 0) > 200, v=v, ci=ci, se=se, eu=ehi(len(R)),
                            ti=a.get("ti") or "", u=a.get("u") or "", series=series(C), cm=samples(R, len(R) // 2)))
    return out


def ehi(n):
    """D73 노출 띠 위끝: 공감 ∝ 뒤에 들어온 댓글 수 (n−1−i) 일 때 전반부 기대 몫"""
    w = n - 1 - np.arange(n); return float(w[:n // 2].sum() / w.sum()) if w.sum() > 0 else 0.5


def letter(x, ci, ref, poles, eu=None):
    if not np.isfinite(x) or ci is None: return None
    if eu is not None:                  # D73 M2: 기준 = 노출 띠 [0.5, eu] (요약값은 몫 − 0.5)
        return poles[1] if ci[0] + .5 > eu else poles[0] if ci[1] + .5 < .5 else "판별 안 됨"
    return poles[1] if ci[0] > ref else poles[0] if ci[1] < ref else "판별 안 됨"


def trends(T, AR):
    """주제 안 기사들의 경향 - 창마다 (전수 기사 + 유형 몫)"""
    A = [a for a in AX.J(T, "base")["articles"] if a.get("h") is not None]
    H = np.array([a["h"] for a in A]); ts = np.arange(0, H.max() + STEP, STEP); rows = []
    TA = [x for x in AR if x["T"] == T]; TH = np.array([x["h"] for x in TA]) if TA else np.array([])
    for t in ts:
        m = np.abs(H - t) <= HALF; S = [A[k] for k in np.nonzero(m)[0]]
        if not S: rows.append(dict(t=float(t), n=0)); continue
        src = np.array([a.get("s") or "?" for a in S]); _, cnt = np.unique(src, return_counts=True); p = cnt / cnt.sum()
        ent = float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
        va = np.array([a["va"] for a in S if a.get("va")], float)
        r = dict(t=float(t), n=len(S), cpa=float(np.mean([a.get("rc") or 0 for a in S])), R=float(np.mean([a["R"] for a in S if a.get("R") is not None])) if any(a.get("R") is not None for a in S) else None,
                 val=float(va[:, 0].mean()) if len(va) else None, aro=float(va[:, 1].mean()) if len(va) else None, outlet_div=ent, types={})
        tm = np.abs(TH - t) <= HALF if len(TH) else np.array([], bool)
        for aid, *_ in ASP:
            L = [TA[k]["L"][aid] for k in np.nonzero(tm)[0] if TA[k]["L"][aid] is not None]
            if len(L) >= 3: r["types"][aid] = {x: L.count(x) / len(L) for x in set(L)} | {"n": len(L)}
        rows.append(r)
    return rows


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    AR = [x for T in order for x in articles(T)]
    for x in AR:
        x["L"] = {aid: letter(x["v"][aid], x["ci"][aid], ref, poles, x["eu"] if aid == "M2" else None) for aid, _, _, poles, ref in ASP}
        x["L70"] = letter(x["v"]["M2"], x["ci"]["M2"], 0.0, ASP[1][3])          # D70 기준 (50% 점) - 비교용
    L70 = [x["L70"] for x in AR if x["L70"]]; print("M2 D70 기준이었다면: " + " · ".join(f"{p} {100 * L70.count(p) / len(L70):.0f}%" for p in (ASP[1][3][0], "판별 안 됨", ASP[1][3][1])) + f" · 노출 띠 위끝 가운데 {np.median([x['eu'] for x in AR]):.3f}")
    print(f"기사 {len(AR)} (댓글 {MINC} 이상)")
    S = {}
    for aid, name, term, poles, ref in ASP:
        L = [x["L"][aid] for x in AR if x["L"][aid] is not None]; v = np.array([x["v"][aid] for x in AR if np.isfinite(x["v"][aid])])
        S[aid] = dict(name=name, term=term, poles=poles, ref=float(ref), n=len(L), share={p: L.count(p) / len(L) if L else 0 for p in (poles[0], "판별 안 됨", poles[1])},
                      median=float(np.median(v)) if len(v) else None, by_topic={T: (lambda Lt: {p: Lt.count(p) / len(Lt) if Lt else 0 for p in (poles[0], "판별 안 됨", poles[1])} | {"n": len(Lt)})([x["L"][aid] for x in AR if x["T"] == T and x["L"][aid] is not None]) for T in order})
        print(f"{aid} {name:<8} 기사 {len(L)} · " + " · ".join(f"{p} {100 * S[aid]['share'][p]:.0f}%" for p in (poles[0], "판별 안 됨", poles[1])))
    TL, TF = topic_level(AR, order)
    ids = [a[0] for a in ASP]; Rm = np.full((6, 6), np.nan); Nm = np.zeros((6, 6), int)
    for i in range(6):
        for j in range(6):
            a = np.array([x["v"][ids[i]] for x in AR]); b = np.array([x["v"][ids[j]] for x in AR]); m = np.isfinite(a) & np.isfinite(b)
            if m.sum() > 20: Rm[i, j] = spearmanr(a[m], b[m]).correlation; Nm[i, j] = m.sum()
    core = ids[:5]; X = np.array([[x["v"][k] for k in core] for x in AR]); X = X[np.isfinite(X).all(1)]
    Rk = np.apply_along_axis(rankdata, 0, X); ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Rk.T)))[::-1]
    null = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(np.column_stack([rng.permutation(c) for c in Rk.T]).T)))[::-1] for _ in range(NPA)])
    thr = np.quantile(null, .95, 0); nf = int(np.argmax(ev <= thr)) if (ev <= thr).any() else len(ev)
    grp = {}
    if nf:
        w, U = np.linalg.eigh(np.corrcoef(Rk.T)); U = U[:, np.argsort(w)[::-1]][:, :nf]
        for c in range(len(core)): grp.setdefault(int(np.argmax(np.abs(U[c]))), []).append(core[c])
    pa = dict(aspects=core, n=len(X), eig=ev.round(3).tolist(), thr=thr.round(3).tolist(), factors=nf, groups=list(grp.values()))
    print("평행 분석:", pa["factors"], "요인 · 묶음", pa["groups"], "· 고유값", pa["eig"], "· 95 분위", pa["thr"])
    TR = {T: trends(T, AR) for T in order}
    for T in order:                     # 화면용 기사 자료 (/data/{T}/index_arts.json)
        json.dump(clean([{k: x[k] for k in ("i", "g", "h", "s", "rc", "n", "big", "v", "ci", "se", "L", "eu", "ti", "u", "series", "cm")} for x in AR if x["T"] == T]),
                  open(f"{SPLIT}/{T}/index_arts.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(clean(dict(D="D70", minc=MINC, aspects=S, topic=TL, topic_flow=TF, corr=dict(ids=ids, r=np.round(Rm, 3).tolist(), n=Nm.tolist()), pa=pa, trends=TR,
                   order=order, n_articles=len(AR))),
              open(f"{SPLIT}/social_mbti.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(S, ids, Rm, Nm, pa, TR, AR, order, TL)


def topic_level(AR, order):
    """D74 주제 단위: 기사 요약값 평균 (무게 없음) · 기사 다시 뽑기 95% 구간 · 기사와 같은 기준 (M2 = 노출 띠). 창 흐름 = 6 시간마다 ±12 시간 창 평균 · 구간 (분류 안 함)"""
    TL, TF = {}, {}
    for T in order:
        X = [x for x in AR if x["T"] == T]; rg = np.random.default_rng([74, zlib.crc32(T.encode())]); TL[T], TF[T] = {}, {}
        H = np.array([x["h"] for x in X], float)
        for aid, _, _, poles, ref in ASP:
            v = np.array([x["v"][aid] for x in X], float); ok = np.isfinite(v); v, h = v[ok], H[ok]
            Ls = [x["L"][aid] for x in X if x["L"][aid] is not None]; res = sum(L != "판별 안 됨" for L in Ls) / len(Ls) if Ls else None
            if len(v) < 5: TL[T][aid] = dict(n=int(len(v)), mean=None, ci=None, L=None, resolved=res); continue
            B = np.array([v[rg.integers(0, len(v), len(v))].mean() for _ in range(NB)]); ci = [float(np.quantile(B, .025)), float(np.quantile(B, .975))]
            eu = float(np.mean([x["eu"] for x in X])) if aid == "M2" else None
            TL[T][aid] = dict(n=int(len(v)), mean=float(v.mean()), ci=ci, L=letter(float(v.mean()), ci, ref, poles, eu), resolved=res, eu=eu)
            rows = []
            for t in np.arange(0, (h.max() if len(h) else 0) + STEP, STEP):
                w = v[np.abs(h - t) <= HALF]
                if len(w) < 5: continue
                bw = np.array([w[rg.integers(0, len(w), len(w))].mean() for _ in range(NB)])
                rows.append(dict(t=float(t), n=int(len(w)), m=float(w.mean()), lo=float(np.quantile(bw, .025)), hi=float(np.quantile(bw, .975))))
            TF[T][aid] = rows
        print(f"{T} 주제 지수: " + " · ".join(f"{a} {TL[T][a]['L']}" for a, *_ in ASP))
    return TL, TF


def report(S, ids, Rm, Nm, pa, TR, AR, order, TL=None):
    f = lambda v, k=2: "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{k}f}"
    L = ["# SIMPLE Index 댓글 지수 첫 결과 (D70, 이름 D72)", "", "`python pipeline/social_mbti.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [social_mbti.md](social_mbti.md) (결과 보기 전에 고정, 커밋 ef7d0f5). 네 주제 = 개발용. 자료 = 보이는 댓글의 69 ~ 95% (큰 기사는 정렬별 앞 · 뒤 쪽).", "",
         f"## 기사 유형 - 지표마다 유형 몫 (댓글 {MINC} 이상 기사 {len(AR)} 개, 큰 기사 {sum(x['big'] for x in AR)} 개 포함)", "",
         "| 지표 | 극 | 기사 수 | 왼쪽 극 | 판별 안 됨 | 오른쪽 극 | 요약값 가운데값 (기준) | " + " | ".join(order) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(order)]
    for aid, s in S.items():
        p0, p1 = s["poles"]
        L.append(f"| {aid} {s['name']} ({s['term']}) | {p0} ↔ {p1} | {s['n']} | {100 * s['share'][p0]:.0f}% | {100 * s['share']['판별 안 됨']:.0f}% | {100 * s['share'][p1]:.0f}% | {f(s['median'], 3)} ({f(s['ref'], 3)}) | "
                 + " | ".join(f"{100 * s['by_topic'][T][p0]:.0f} / {100 * s['by_topic'][T]['판별 안 됨']:.0f} / {100 * s['by_topic'][T][p1]:.0f} (n {s['by_topic'][T]['n']})" for T in order) + " |")
    L70 = [x["L70"] for x in AR if x.get("L70")]; p0, p1 = S["M2"]["poles"]
    L += ["", f"D73: M2 기준 = 노출 띠 [50%, e_hi] (e_hi 가운데 {np.median([x['eu'] for x in AR]):.3f}). D70 기준 (50% 점) 이었다면 {p0} {100 * L70.count(p0) / len(L70):.0f}% · 판별 안 됨 {100 * L70.count('판별 안 됨') / len(L70):.0f}% · {p1} {100 * L70.count(p1) / len(L70):.0f}%."]
    L += ["", "주제 칸 = 왼쪽 / 판별 안 됨 / 오른쪽 % . 판별 안 됨 = 기사 안 댓글 다시 뽑기 95% 구간이 기준점에 걸침 (유형 없음).", "",
          "## 주제 단위 댓글 지수 (D74) - 기사 요약값 평균 [95% 구간] → 분류 · 기사 판별률", "", "| 지표 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for aid, s in S.items():
        L.append(f"| {aid} {s['name']} | " + " | ".join((f"**{TL[T][aid]['L']}** {f(TL[T][aid]['mean'], 3)} [{f(TL[T][aid]['ci'][0], 3)}, {f(TL[T][aid]['ci'][1], 3)}] · 판별률 {100 * TL[T][aid]['resolved']:.0f}%" if TL[T][aid]['mean'] is not None else "—") for T in order) + " |")
    L += ["", "판별률 = 기사 하나로 분류된 몫 (판별 안 됨이 아닌 것). M2 기준 = 노출 띠 [50%, 주제 e_hi 평균] (D73).", "",
          "## 지표끼리 겹치나 (순위 상관, 기사)", "", "| | " + " | ".join(ids) + " |", "|---|" + "---|" * len(ids)]
    for i, a in enumerate(ids): L.append(f"| {a} | " + " | ".join(f"{f(Rm[i, j])}" for j in range(len(ids))) + " |")
    L += ["", f"## 축 수 - 평행 분석 (M1 ~ M5, 기사 {pa['n']})", "", f"고유값 {pa['eig']} · 섞은 자료 95 분위 {pa['thr']} → 요인 {pa['factors']} · 같은 요인에 실린 지표 {pa['groups']}", "",
          "## 기사들 자체의 경향 (주제 안, 6 시간마다 ±12 시간) - 처음 · 가장 큰 때 · 끝", "", "| 주제 | 기사 수 | 기사당 댓글 | 키워드 거리 R | 기사 각성 | 언론사 다양성 |", "|---|---|---|---|---|---|"]
    for T in order:
        R = [r for r in TR[T] if r.get("n")]
        def se(k):
            v = [(r["t"], r[k]) for r in R if r.get(k) is not None]
            if not v: return "—"
            mx = max(v, key=lambda x: x[1]); return f"{f(v[0][1])} → 최대 {f(mx[1])} ({mx[0]:.0f}h) → {f(v[-1][1])}"
        L.append(f"| {T} | " + " | ".join(se(k) for k in ("n", "cpa", "R", "aro", "outlet_div")) + " |")
    L += ["", "읽기: 기사 유형은 기사 하나에 댓글이 달려 가는 몇 시간의 전개. 기사들의 경향은 주제 안 며칠 동안 나온 기사들 (전수 - 잡음 검사 없이 그대로). 창마다 기사 유형 몫은 social_mbti.json trends 에.", ""]
    open("docs/social_mbti_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
