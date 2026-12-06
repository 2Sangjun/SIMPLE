# -*- coding: utf-8 -*-
"""
D83 지표가 너무 많은가 - 자료로 가리기 (설계 docs/indicator_audit.md, 결과 보기 전에 고정해 커밋 580e941) -> {SPLIT}/indicator_audit.json · docs/indicator_audit_report.md   (요청 없음, LLM 없음)

C1 기사 신호 몫 (.70) · C2 중복 (주제 평균 뺀 기사 값 상관, 잡음 보정 |r*| ≥ .85 + 평행 분석) · C3 주제에 대해 말하나 · C4 주제끼리 가르나
결정 = 내림 (C3 넷 다 못함 + C4 0) · 같은 것을 잼 (같은 측면, 대표 아닌 쪽) · 대표는 안 바꿈 · 그 밖 보조
python pipeline/indicator_audit.py   (ref_sections.py · article_index.py 다음)
"""
import json, os, sys
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX

SPLIT = AX.SPLIT; REL_OK = .70; DUP = .85; NPA = 1000; AXS = ("time", "rank")
# 지표 17 (화면 aspectRows 와 같음): id → (측면, 이름, 대표?)
IND = {
    "M1": ("관심", "댓글 반감", True), "A2.lv": ("관심", "기사당 댓글 - 수준", False), "A2.sl": ("관심", "기사당 댓글 - 기울기", False),
    "M2": ("동조", "먼저 단 댓글 공감 몫", True),
    "lv.rep": ("대화", "답글 받은 몫 - 수준", True), "sl.rep": ("대화", "답글 받은 몫 - 기울기", False),
    "lv.draw": ("초점", "댓글-기사 원거리 - 수준", True), "sl.draw": ("초점", "댓글-기사 원거리 - 기울기", False), "A3.lv": ("초점", "보도 키워드 범위 - 수준", False), "A3.sl": ("초점", "보도 키워드 범위 - 기울기", False),
    "lv.host": ("거칢", "유해 점수 - 수준", True), "sl.host": ("거칢", "유해 점수 - 기울기", False),
    "A4.lv": ("보도", "보도 감정 (각성) - 수준", True), "A4.sl": ("보도", "보도 감정 - 기울기", False), "A1": ("보도", "보도 몰림", False), "A5": ("보도", "출처 다양성", False),
    "lv.side": ("갈림", "논쟁성 - 수준", True),
}
J = lambda f: json.load(open(f"{SPLIT}/{f}", encoding="utf-8"))


def art_values(T, AI):
    """기사 (D70, 댓글 30 이상) 마다 C2 변수: 댓글 지표 + 기사 지표 (A2 = log(rc_adj+1), A3 = R, A4 = 각성) - url 로 이음"""
    import article_index as AIX
    b = AX.J(T, "base"); Tc = AIX.tc(T); base = {}
    for a in b["articles"]:
        if a.get("h") is None or not a.get("u"): continue
        f = np.searchsorted(AIX.FREF, Tc - a["h"], side="right") / len(AIX.FREF)
        base[a["u"]] = {"A2": float(np.log((a.get("rc") or 0) / max(f, 1e-3) + 1)), "A3": a.get("R"), "A4": (a.get("va") or [None, None])[1]}
    rows = []
    for x in J(f"{T}/index_arts.json"):
        v = {"M1": (x.get("v") or {}).get("M1"), "M2": (x.get("v") or {}).get("M2")}
        cv = x.get("cv") or {}
        for f in ("rep", "draw", "host", "side"): v["lv." + f] = ((cv.get("lv") or {}).get(f) or {}).get("v")
        for ax in AXS:
            for f in ("rep", "draw", "host"): v[f"sl.{ax}.{f}"] = (((cv.get("sl") or {}).get(ax) or {}).get(f) or {}).get("v")
        a = base.get(x.get("u")) or {}
        for k in ("A2", "A3", "A4"): v[k] = a.get(k)
        rows.append({k: (np.nan if z is None else float(z)) for k, z in v.items()})
    return rows


def main():
    order = J("meta.json")["order"]; SM, CV, ML, AI, RS = J("social_mbti.json"), J("curves.json"), J("multilevel.json"), J("article_index.json"), J("ref_sections.json")
    # ---- C1 기사 신호 몫 (네 주제 가운데값)
    def rel(var):
        if var in ("A2", "A3", "A4"): return 1.0
        if var in ("M1", "M2"): r = [ML["topic"][T][var].get("rel_med") for T in order]
        elif var.startswith("lv."): r = [(CV["topic"][T]["level"].get(var[3:]) or {}).get("rel_med") for T in order]
        else: _, ax, f = var.split("."); r = [((CV["topic"][T]["slope"].get(ax) or {}).get(f) or {}).get("rel_med") for T in order]
        r = [z for z in r if z is not None]; return float(np.median(r)) if r else None
    # ---- C2 중복
    VARS = ["M1", "M2", "lv.rep", "lv.draw", "lv.host", "lv.side"] + [f"sl.{ax}.{f}" for ax in AXS for f in ("rep", "draw", "host")] + ["A2", "A3", "A4"]
    D = []
    for T in order:
        R = art_values(T, AI); X = np.array([[r[k] for k in VARS] for r in R], float)
        X = X - np.nanmean(X, axis=0, keepdims=True)                                   # 주제 평균 빼기
        D.append(X)
    X = np.vstack(D); RL = {k: rel(k) for k in VARS}; pairs = []
    for i, j in combinations(range(len(VARS)), 2):
        m = np.isfinite(X[:, i]) & np.isfinite(X[:, j])
        if m.sum() < 100: continue
        r = float(np.corrcoef(X[m, i], X[m, j])[0, 1]); ri, rj = RL[VARS[i]], RL[VARS[j]]
        rs = r / np.sqrt(ri * rj) if ri and rj else None
        pairs.append(dict(a=VARS[i], b=VARS[j], n=int(m.sum()), r=r, rstar=None if rs is None else float(rs), dup=bool(rs is not None and abs(rs) >= DUP)))
    # 평행 분석 (완전한 기사만, 절반 넘게 빈 변수는 뺌)
    keep = [k for i, k in enumerate(VARS) if np.isfinite(X[:, i]).mean() >= .5]; Xc = X[:, [VARS.index(k) for k in keep]]; Xc = Xc[np.isfinite(Xc).all(1)]
    ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Xc, rowvar=False)))[::-1].astype(float); rg = np.random.default_rng(83)
    nul = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(rg.standard_normal(Xc.shape), rowvar=False)))[::-1] for _ in range(NPA)])
    q95 = np.quantile(nul, .95, axis=0); kpa = int(np.argmax(ev <= q95)) if (ev <= q95).any() else len(ev)
    PA = dict(vars=keep, n=int(len(Xc)), eig=ev.tolist(), null95=q95.tolist(), k=kpa)
    # ---- C3 · C4 (주제 단위)
    def topic_stat(ind, T, ax=None):
        """(값, 구간, D82 판단) - 없으면 None"""
        cmpk = None
        if ind in ("M1", "M2"): o = SM["topic"][T].get(ind) or {}; v, ci, cmpk = o.get("mean"), o.get("ci"), ind
        elif ind.startswith("lv."): o = CV["topic"][T]["level"].get(ind[3:]) or {}; v, ci = o.get("mu"), o.get("mu_ci"); cmpk = ind if ind != "lv.side" else None
        elif ind.startswith("sl."): o = (CV["topic"][T]["slope"].get(ax) or {}).get(ind[3:]) or {}; v, ci, cmpk = o.get("mu"), o.get("mu_ci"), f"sl.{ax}.{ind[3:]}"
        else:
            k, kind = ind.split("."); d = AI["topics"][T].get("d79") or {}
            if kind == "lv": o = (d.get("level") or {}).get(k) or {}; v, ci = o.get("mean"), o.get("ci")
            else: o = ((d.get("slope") or {}).get(ax) or {}).get(k) or {}; v, ci = o.get("v"), o.get("ci")
        if v is None: return None
        c = (RS["topic"][T]["compare"].get(cmpk) if cmpk else None)
        return dict(v=v, ci=ci, verdict=c["verdict"] if c else None)
    over = lambda a, b: a[0] <= b[1] and b[0] <= a[1]
    OUT = {}
    for ind, (asp, nm, rep) in IND.items():
        axes_ = AXS if ind.startswith("sl.") or ind.endswith(".sl") else (None,)
        says = {T: [] for T in order}; c4 = 0
        if ind == "A1":
            L = {T: AI["topics"][T]["L"]["A1"] for T in order}
            for T in order:
                if L[T] != "구별 안 됨": says[T].append(f"무작위와 견줘 {L[T]}")
            c4 = sum(1 for a, b in combinations(order, 2) if L[a] != L[b])
        elif ind == "A5":
            st = {T: topic_stat("A5.lv", T) for T in order}
            for T in order:
                if st[T] and st[T]["ci"] and any(st[U] and st[U]["ci"] and not over(st[T]["ci"], st[U]["ci"]) for U in order if U != T): says[T].append("다른 주제와 구간 안 겹침")
            c4 = sum(1 for a, b in combinations(order, 2) if st[a] and st[b] and st[a]["ci"] and st[b]["ci"] and not over(st[a]["ci"], st[b]["ci"]))
        else:
            for ax in axes_:
                st = {T: topic_stat(ind, T, ax) for T in order}; tag = f" ({ax})" if ax else ""
                for T in order:
                    s = st[T]
                    if not s or not s["ci"]: continue
                    if s["verdict"] in ("높음", "낮음", "같은 자리"): says[T].append(f"보통 뉴스와 {s['verdict']}{tag}")
                    if ax and (s["ci"][0] > 0 or s["ci"][1] < 0): says[T].append(f"0 을 안 걸침{tag}")
                    if not ax and s["verdict"] is None and any(st[U] and st[U]["ci"] and not over(s["ci"], st[U]["ci"]) for U in order if U != T): says[T].append("다른 주제와 구간 안 겹침")
                c4 = max(c4, sum(1 for a, b in combinations(order, 2) if st[a] and st[b] and st[a]["ci"] and st[b]["ci"] and not over(st[a]["ci"], st[b]["ci"])))
        c1v = [rel(f"sl.{ax}.{ind[3:]}") for ax in AXS] if ind.startswith("sl.") else [rel(ind)] if ind in ("M1", "M2") or ind.startswith("lv.") else []
        c1v = [z for z in c1v if z is not None]
        OUT[ind] = dict(aspect=asp, name=nm, rep=rep, c1=max(c1v) if c1v else None, c1_ok=bool(max(c1v) >= REL_OK) if c1v else None,
                        says={T: says[T] for T in order}, n_says=sum(1 for T in order if says[T]), c4=c4)
    # ---- 결정
    v2i = lambda v: {"A2": "A2.lv", "A3": "A3.lv", "A4": "A4.lv"}.get(v, "sl." + v.split(".")[2] if v.startswith("sl.") else v)
    for z in OUT.values(): z.update(decision="보조", dup_with=[], note=[])
    for ind, z in OUT.items():
        if z["n_says"] == 0 and z["c4"] == 0:
            if z["rep"]: z["note"].append("대표가 지금 자료로 말 못 함 (바꾸지 않음)")
            else: z["decision"] = "내림"
    cross = []
    for p in pairs:
        if not p["dup"]: continue
        a, b = v2i(p["a"]), v2i(p["b"])
        if a == b: continue
        if OUT[a]["aspect"] != OUT[b]["aspect"]: cross.append(p); continue
        lo = b if OUT[a]["rep"] else a if OUT[b]["rep"] else (a if (OUT[a]["c1"] or 1) < (OUT[b]["c1"] or 1) else b); hi = b if lo == a else a
        if not OUT[lo]["rep"] and OUT[lo]["decision"] == "보조": OUT[lo]["decision"] = "같은 것을 잼"
        OUT[lo]["dup_with"].append(hi)
    for z in OUT.values():
        if z["rep"] and z["decision"] == "보조": z["decision"] = "대표"
    res = dict(D="D83", order=order, indicators=OUT, pairs=pairs, cross_dup=cross, pa=PA, rel={k: RL[k] for k in VARS}, thresholds=dict(rel=REL_OK, dup=DUP))
    json.dump(res, open(f"{SPLIT}/indicator_audit.json", "w", encoding="utf-8"), ensure_ascii=False)
    for k, z in OUT.items(): print(f"{k:8s} {z['aspect']} {z['decision']:6s} C1 {z['c1'] if z['c1'] is None else round(z['c1'], 2)} · C3 {z['n_says']}/4 · C4 {z['c4']}/6 {z['dup_with'] or ''}")
    print(f"평행 분석: 변수 {len(keep)} · 기사 {PA['n']} → {kpa} 갈래"); print("중복:", [(p['a'], p['b'], round(p['rstar'], 2)) for p in pairs if p['dup']])
    report(res)


def report(res):
    O, order = res["indicators"], res["order"]; f2 = lambda v: "—" if v is None else f"{v:.2f}"
    L = ["# D83 지표가 너무 많은가 - 결과", "", "`python pipeline/indicator_audit.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [indicator_audit.md](indicator_audit.md) (결과 보기 전에 고정, 커밋 580e941). 네 주제 = 개발용 (D65).", "",
         "## 지표마다", "", "| 측면 | 지표 | C1 신호 몫 | C3 말하는 주제 | C4 가르는 쌍 | 결정 | 같은 것을 잼 |", "|---|---|---|---|---|---|---|"]
    for k, z in O.items(): L.append(f"| {z['aspect']} | {z['name']} | {f2(z['c1'])}{' ✓' if z['c1_ok'] else ''} | {z['n_says']}/4 | {z['c4']}/6 | **{z['decision']}**{(' - ' + ' · '.join(z['note'])) if z['note'] else ''} | {', '.join(O[w]['name'] for w in z['dup_with'])} |")
    L += ["", "## 주제마다 무엇을 말하나 (C3)", ""]
    for k, z in O.items(): L.append(f"- {z['name']}: " + " · ".join(f"{T} {'/'.join(z['says'][T]) or '말 못 함'}" for T in order))
    pa = res["pa"]
    L += ["", f"## 중복 (C2, 기사 값 · 주제 평균 뺌 · 잡음 보정, 기준 |r*| ≥ {res['thresholds']['dup']})", "", "| 짝 | 기사 | r | r* |", "|---|---|---|---|"]
    for p in sorted(res["pairs"], key=lambda p: -abs(p["rstar"] or 0))[:15]:
        rs = "—" if p["rstar"] is None else f"{p['rstar']:+.2f}"
        L.append(f"| {p['a']} · {p['b']} | {p['n']} | {p['r']:+.2f} | {rs}{' **중복**' if p['dup'] else ''} |")
    L += ["", "축 둘 (time · rank) 의 같은 기울기 짝은 같은 지표라 결정에 쓰지 않음. r* 가 1 을 넘는 것은 기울기의 신호 몫이 낮아 (.16 ~ .47) 보정이 크게 부풀린 것 - 잡음 보정 상관의 알려진 한계."]
    L += ["", f"다른 측면끼리 중복: {', '.join(p['a'] + ' · ' + p['b'] for p in res['cross_dup']) or '없음'}", "",
          f"## 평행 분석 (Horn 1965)", "", f"변수 {len(pa['vars'])} 개 ({', '.join(pa['vars'])}) · 빈 칸 없는 기사 {pa['n']} → **{pa['k']} 갈래** (고윳값이 무작위 95 번째 백분위보다 큰 수).", "",
          "| 순서 | 고윳값 | 무작위 95% |", "|---|---|---|"] + [f"| {i + 1} | {e:.2f} | {q:.2f} |" for i, (e, q) in enumerate(zip(pa["eig"], pa["null95"])) if i < 8]
    L += ["", "C1 기사 신호 몫 (변수마다, 네 주제 가운데값): " + " · ".join(f"{k} {f2(v)}" for k, v in res["rel"].items()), ""]
    open("docs/indicator_audit_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
