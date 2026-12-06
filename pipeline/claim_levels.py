# -*- coding: utf-8 -*-
"""
말할 수 있는 수준 (D68, 11/20 - 규칙은 docs/time_axes.md 4-2, 결과 보기 전에 고정해 커밋 579985d) -> {SPLIT}/claim_levels.json · docs/claim_levels_report.md   (LLM 없음)
validate.py 를 먼저 돌려야 함.

흔들림 나누기 (일반화가능도, 겹친 무작위 효과 적률 추정): 기사 값 y = 쟁점 + 쟁점 안 하루 칸 + 칸 안 기사
  σ²_기사 = MS_A · σ²_시간 = (MS_B − MS_A) / n0_B · σ²_쟁점 = (MS_I − MS_A − n0' σ²_시간) / n0''  (불균형 계수, Sokal & Rohlf)
  시간 G = σ²_시간 ÷ (σ²_시간 + σ²_기사 / 칸당 기사 조화평균) - 칸마다 읽기
  기사 보정 = 주제 안 언론사 고정 효과 (기사 3 이상 언론사) 를 뺀 값으로 같은 분해 - 언론사는 구성 성분 (방해 변수) 으로만
전후: 쟁점마다 기사 시각 가운데값 앞 · 뒤 평균 차 (각 3 이상), 차의 쟁점 사이 신뢰도 1 − 평균 SE² ÷ 분산
수준 = 칸마다 → 전후 → 쟁점 견주기 (D59) → 방향만 (D65) → 숨김, 위에서 처음 넘는 것 (네 주제 모아, 문턱 D59)
python pipeline/claim_levels.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import validate as VA

SPLIT = AX.SPLIT; MIN_ART = 20; BIN = 24; MIN_OUT = 3; MIN_SIDE = 5
ASPECT = {"div_issue": ("T3", "의제 일치"), "art_gap": ("T4", "속성 의제 설정"), "con": ("T5", "의견 양극화"), "talk": ("T6", "상호작용성"),
          "conc": ("T7", "관심 집중 (공감 지니)"), "top_share": ("T7", "관심 집중 (위 10 개 몫)"), "vis_emo": ("T8", "지각된 여론 분위기")}
LEVELS = ["숨김", "방향만", "쟁점 견주기", "전후", "칸마다"]


def art_values(T, D, ST):
    """측정마다 [(쟁점, 시각, 언론사, 값)] - 쟁점 기사 MIN_ART 이상만"""
    A = D["A"]; ok = [i for i, a in enumerate(A) if a.get("g") is not None and a.get("h") is not None]
    big = {q for q in D["G"] if (D["g"] == q).sum() >= MIN_ART}; out = {m: [] for m in ASPECT}
    for m in ASPECT:
        if m in ("div_issue", "con"): continue
        for q, (H, S, I) in ST[m].items():
            if q not in big: continue
            v = AX._fval(m, S)
            for h, x, i in zip(H, v, I):
                if np.isfinite(x): out[m].append((q, h, A[i].get("s") or "?", float(x)))
    h, rc = D["h"], D["rc"]
    for k, i in enumerate(ok):
        q = D["g"][k]
        if q not in big: continue
        win = np.abs(h - h[k]) <= 12; out["div_issue"].append((q, h[k], A[i].get("s") or "?", float(np.log1p(rc[k]) - np.log1p(rc[win].mean()))))
        n = D["sa"][k] + D["sb"][k]
        if n >= MIN_SIDE: out["con"].append((q, h[k], A[i].get("s") or "?", float(D["sa"][k] / n)))
    return out


def adjust(rows):
    """언론사 고정 효과 빼기 (주제 안, 기사 3 이상 언론사)"""
    y = np.array([r[3] for r in rows]); s = np.array([r[2] for r in rows]); m = y.mean(); y2 = y.copy()
    for o in set(s):
        k = s == o
        if k.sum() >= 3: y2[k] = y[k] - (y[k].mean() - m)
    return [(r[0], r[1], r[2], float(v)) for r, v in zip(rows, y2)]


def comps(rows):
    """겹친 분산 성분 - 쟁점 ⊃ 하루 칸 ⊃ 기사"""
    if len(rows) < 10: return None
    iss = np.array([r[0] for r in rows]); b = np.array([int(r[1] // BIN) for r in rows]); y = np.array([r[3] for r in rows]); N = len(y)
    m = y.mean(); SSA = SSB = SSI = 0.0; sum_nib2_ni = 0.0; sum_nib2 = 0.0; ni2 = 0.0; B = 0; nb = []
    I_ = sorted(set(iss.tolist()))
    for q in I_:
        yi = y[iss == q]; bi = b[iss == q]; mi = yi.mean(); SSI += len(yi) * (mi - m) ** 2; ni2 += len(yi) ** 2; s2 = 0.0
        for c in set(bi.tolist()):
            yc = yi[bi == c]; SSA += ((yc - yc.mean()) ** 2).sum(); SSB += len(yc) * (yc.mean() - mi) ** 2; s2 += len(yc) ** 2; B += 1; nb.append(len(yc))
        sum_nib2_ni += s2 / len(yi); sum_nib2 += s2
    dfA, dfB, dfI = N - B, B - len(I_), len(I_) - 1
    if dfA <= 0 or dfB <= 0 or dfI <= 0: return None
    MSA, MSB, MSI = SSA / dfA, SSB / dfB, SSI / dfI
    n0B = (N - sum_nib2_ni) / dfB; n0p = (sum_nib2_ni - sum_nib2 / N) / dfI; n0pp = (N - ni2 / N) / dfI
    sA = MSA; sB = (MSB - MSA) / n0B; sI = (MSI - MSA - n0p * sB) / n0pp
    return dict(N=N, issues=len(I_), bins=B, sI=float(sI), sB=float(sB), sA=float(sA), nh=float(len(nb) / sum(1 / x for x in nb)))


def pool(C):
    C = [c for c in C if c]
    if not C: return None
    w = np.array([c["N"] for c in C], float); f = lambda k: float((w * np.array([c[k] for c in C])).sum() / w.sum())
    nh = float(sum(c["bins"] for c in C) / sum(c["bins"] / c["nh"] for c in C))
    return dict(N=int(w.sum()), sI=f("sI"), sB=f("sB"), sA=f("sA"), nh=nh)


def g_time(P):
    sB = max(P["sB"], 0.0); R = sB / (sB + P["sA"] / P["nh"]) if sB + P["sA"] > 0 else 0.0
    G = np.sqrt(R / (1 - R)) if R < 1 else 99
    return float(R), float((4 * G + 1) / 3)


def halves(rows):
    """쟁점마다 앞 · 뒤 평균 차와 SE²"""
    out = []
    for q in sorted({r[0] for r in rows}):
        x = sorted([(r[1], r[3]) for r in rows if r[0] == q]); md = np.median([t for t, _ in x])
        a = np.array([v for t, v in x if t <= md]); b = np.array([v for t, v in x if t > md])
        if len(a) >= MIN_OUT and len(b) >= MIN_OUT: out.append((b.mean() - a.mean(), a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    return out


def rel(d):
    if len(d) < 10: return None, None
    v = np.array([x for x, _ in d]); s = np.array([y for _, y in d]); R = 1 - s.mean() / v.var(ddof=1)
    G = np.sqrt(max(R, 0) / (1 - R)) if R < 1 else 99
    return float(R), float((4 * G + 1) / 3)


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    VJ = json.load(open(f"{SPLIT}/validity.json", encoding="utf-8")); V, GATE = VJ["measures"], VJ["gate"]
    rows = {m: {} for m in ASPECT}
    for T in order:
        D = VA.load(T); ST = AX.art_stats(T, D["A"], D["G"], idx=True); R = art_values(T, D, ST)
        for m in ASPECT: rows[m][T] = R[m]
        print(f"{T}: 기사 값 " + " · ".join(f"{m} {len(R[m])}" for m in ASPECT))
    out = {}
    for m, (aid, an) in ASPECT.items():
        raw = {T: comps(rows[m][T]) for T in order}; adj = {T: comps(adjust(rows[m][T])) if rows[m][T] else None for T in order}
        P0, P1 = pool(raw.values()), pool(adj.values())
        g0, s0 = g_time(P0); g1, s1 = g_time(P1)
        d = [x for T in order if rows[m][T] for x in halves(adjust(rows[m][T]))]; rc, sc = rel(d)
        C = V[m]["checks"]; cmp_ok = C["content"]["ok"] and C.get("reliability", {}).get("ok", False) and C.get("robust", {}).get("ok", True) and C.get("discriminant", {"ok": True})["ok"]
        sg = [V[m]["topics"][T]["level_use"]["sign"] for T in order]; sg = [x for x in sg if x and x.get("base") is not None]
        dir_ok = bool(sg) and all(bool(x["ok"]) for x in sg)
        chk = {"칸마다": g1 >= GATE["rel"] and s1 >= GATE["strata"], "전후": rc is not None and rc >= GATE["rel"] and sc >= GATE["strata"], "쟁점 견주기": cmp_ok, "방향만": dir_ok}
        lv = next((k for k in ["칸마다", "전후", "쟁점 견주기", "방향만"] if chk[k]), "숨김")
        hum = [V[m]["topics"][T].get("human", {}).get("ok") for T in order] if V[m]["card"]["llm"] else None
        tot = lambda P: max(P["sI"], 0) + max(P["sB"], 0) + P["sA"]
        share = lambda P: {k: round(100 * max(P[k], 0) / tot(P), 1) for k in ("sI", "sB", "sA")}
        out[m] = dict(aspect=aid, name=an, measure=V[m]["card"]["name"], raw=raw, adj=adj, pooled_raw=P0, pooled_adj=P1, share_raw=share(P0), share_adj=share(P1),
                      G_time_raw=g0, strata_raw=s0, G_time_adj=g1, strata_adj=s1, change_R=rc, change_strata=sc, n_change=len(d),
                      mean_change=float(np.mean([x for x, _ in d])) if d else None, checks=chk, level=lv, human=hum)
        print(f"{aid} {an:<14} 몫 쟁점/시간/기사 {share(P0)} → 보정 {share(P1)} · 시간 G {g0:.2f} → {g1:.2f} · 전후 R {rc if rc is None else round(rc, 2)} · 수준 {lv}")
    json.dump(dict(D="D68", gate=GATE, bin=BIN, measures=out), open(f"{SPLIT}/claim_levels.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)
    report(out, GATE)


def report(out, GATE):
    f = lambda v, k=2: "—" if v is None else f"{v:.{k}f}"; ck = lambda b: "✔" if b else "✘"
    L = ["# 말할 수 있는 수준 (D68)", "", "`python pipeline/claim_levels.py` 가 만든다 - 손으로 고치지 말 것. 규칙 = [time_axes.md](time_axes.md) 4-2 (결과 보기 전에 고정, 커밋 579985d). 네 주제 = 개발용 (D65).", "",
         "## 흔들림은 어디서 오나 (분산 몫 %, 네 주제 모음)", "", "| 측면 · 측정 | 쟁점 사이 | 시간 (쟁점 안 하루 칸) | 기사 (칸 안) | 기사 보정 뒤 쟁점 / 시간 / 기사 |", "|---|---|---|---|---|"]
    for m, r in out.items():
        a, b = r["share_raw"], r["share_adj"]
        L.append(f"| {r['aspect']} {r['name']} · {r['measure']} | {a['sI']} | {a['sB']} | {a['sA']} | {b['sI']} / {b['sB']} / {b['sA']} |")
    L += ["", "## 수준 사다리", "", f"기준 = D59 (신뢰도 ≥ {GATE['rel']} · 층 ≥ {GATE['strata']:.0f}). 위에서부터 처음 넘는 것이 수준.", "",
          "| 측면 · 측정 | 칸마다: 시간 G (보정 전 → 후) | 전후: 앞 · 뒤 차 신뢰도 | 쟁점 견주기 (D59) | 방향만 (D65) | **수준** | 믿음 (사람 대조) |", "|---|---|---|---|---|---|---|"]
    for m, r in out.items():
        c = r["checks"]; h = "해당 없음" if r["human"] is None else ("주제 " + str(sum(1 for x in r["human"] if x)) + "/4 통과" if any(r["human"]) else "사람 대조 전")
        L.append(f"| {r['aspect']} {r['name']} · {r['measure']} | {f(r['G_time_raw'])} → {f(r['G_time_adj'])} · 층 {f(r['strata_adj'], 1)} {ck(c['칸마다'])} | {f(r['change_R'])} · 층 {f(r['change_strata'], 1)} (쟁점 {r['n_change']}, 평균 차 {f(r['mean_change'], 3)}) {ck(c['전후'])} | {ck(c['쟁점 견주기'])} | {ck(c['방향만'])} | **{r['level']}** | {h} |")
    L += ["", "읽기: 분산 몫 = 기사 값의 흔들림이 쟁점끼리 다름 · 같은 쟁점 안 시간 (하루 칸) · 같은 칸 안 기사끼리 다름 (댓글 표본 잡음 포함) 에 얼마씩 나뉘나. 시간 G = 하루 칸 평균이 기사 구성의 우연을 넘어 시간 차이를 담는 정도. 기사 보정 = 언론사 고정 효과를 뺀 뒤 (방해 변수로만).", ""]
    open("docs/claim_levels_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
