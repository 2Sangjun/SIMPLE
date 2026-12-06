# -*- coding: utf-8 -*-
"""
시간 축 고르기 (D66, 11/20 - 절차는 docs/time_axes.md 4 절, 결과를 보기 전에 고정해 커밋 dfc3e0c) -> {SPLIT}/time_axes.json · docs/time_axes_report.md   (LLM 없음)
validate.py 를 먼저 돌려야 함 (모양 축은 D59 검사를 씀).

변화 축: axes.json time 의 쟁점 × 칸 값 · 95% 구간 (6 시간마다 ±12 시간 창)
  시간 신뢰도 R_t = 1 − 평균 SE² ÷ 쟁점 안 칸 사이 분산 (모은 값), SE = 구간 폭 ÷ 3.92 · 시간 층 = (4G+1)/3
  쟁점 값 = 쟁점 안 기울기 (하루당, 무게 1/SE²) - 변별 · 평행 분석에 씀
모양 축: validity.json 의 쟁점 사이 신뢰도 · 강건성 (D59 · D64)
python pipeline/time_axes.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr, rankdata
import axes as AX
import validate as VA

SPLIT = AX.SPLIT; MIN_ART = 20; MINC = 3; NPA = 1000
rng = np.random.default_rng(66)

# 후보 (docs/time_axes.md 2 절). src = time 열쇠 (변화 축), measures = 측정 카드
AXES = [
    dict(id="T1", name="이슈 관심 주기", term="issue-attention cycle", kind="모양", poles=("폭발형", "지속형"), measures=["dur_life", "dur_peak"], src="Downs 1972 · Lehmann 외 2012"),
    dict(id="T2", name="의제 설정 방향", term="agenda-setting ↔ reverse agenda-setting", kind="모양", poles=("미디어 주도", "공중 주도"), measures=["lead"], src="McCombs & Shaw 1972 · Neuman 외 2014"),
    dict(id="T3", name="의제 일치", term="agenda correspondence", kind="변화", poles=("수렴", "괴리"), measures=["div_issue"], series="lr", src="McCombs & Shaw 1972 · Pinto 외 2019"),
    dict(id="T4", name="속성 의제 설정", term="attribute agenda-setting", kind="변화", poles=("기사 따라감", "이탈"), measures=["art_gap"], series="m:art_gap", src="McCombs 외 1997"),
    dict(id="T5", name="의견 양극화", term="opinion polarization", kind="변화", poles=("합의", "양극화"), measures=["con"], series="con", src="DiMaggio 외 1996 · Jang 외 2017"),
    dict(id="T6", name="상호작용성", term="interactivity", kind="변화", poles=("독백", "대화"), measures=["talk"], series="m:talk", src="Ziegele 외 2014 · Freelon 2010"),
    dict(id="T7", name="관심 집중", term="attention concentration", kind="변화", poles=("분산", "집중"), measures=["conc", "top_share"], series="m:conc", src="Hagar & Shaw 2022"),
    dict(id="T8", name="지각된 여론 분위기", term="perceived opinion climate", kind="변화", poles=("대표", "왜곡"), measures=["vis_emo"], series="m:vis_emo", src="Noelle-Neumann 1974 · Zhou & Herring 2023"),
    dict(id="T9", name="침묵의 나선", term="spiral of silence", kind="변화", poles=("소수 의견 유지", "위축"), measures=[], series=None, src="Noelle-Neumann 1974"),
]


WS = [12, 24, 48]; NR2 = 100      # D67 창 (시간) · 다시 뽑기 · 섞기 수 (24 시간은 axes.json 200 번 그대로)


def time_at(T, D, W):
    """창 W 시간 (간격 W/4) 의 시간값 - axes.json time 과 같은 꼴. 24 시간 = axes.json 그대로, 나머지는 {T}/time_res.json 에 담아 둠"""
    if W == 24: return AX.J(T, "axes")["time"]
    f = f"{SPLIT}/{T}/time_res.json"; C = json.load(open(f, encoding="utf-8")) if os.path.exists(f) else {}
    if str(W) in C: return C[str(W)]
    step, half = W / 4, W / 2
    tm = AX.timeline(D["h"], D["rc"], D["g"], D["G"], D["sa"], D["sb"], step=step, half=half, nr=NR2)
    CMS = D.setdefault("CMS", AX.cm_sample(T, D["A"], D["G"]))
    tm.update(AX.contention_t(tm["t"], D["G"], CMS, half=half, nr=NR2))
    ST = D.setdefault("ST", AX.art_stats(T, D["A"], D["G"])); tm["m"] = {}
    for mid in AX.ART_T: tm["m"][mid] = AX.art_time(mid, tm["t"], ST[mid], half=half, nr=NR2, nb=NR2)
    keep = {k: tm[k] for k in ("t", "g", "a", "lr", "lr_lo", "lr_hi", "move_p", "con_i", "con_i_lo", "con_i_hi", "con_n", "con_move_p", "m")}
    C[str(W)] = keep; json.dump(C, open(f, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(f"  {T}: 창 {W} 시간 계산 · 칸 {len(tm['t'])}")
    return keep


def series(TM, key, g_ok):
    """쟁점 → (t 시간 배열, v, se). 칸 기사 MINC 미만 · 구간 없음은 뺌"""
    t = np.array(TM["t"], float); out = {}
    if key in ("lr", "con"):
        V, LO, HI = (TM["lr"], TM["lr_lo"], TM["lr_hi"]) if key == "lr" else (TM["con_i"], TM["con_i_lo"], TM["con_i_hi"])
        G = TM["g"]; N = TM["a"] if key == "lr" else TM.get("con_n")
        rows = [(str(g), V[j], LO[j], HI[j], N[j] if N else None) for j, g in enumerate(G)]
    else:
        M = TM["m"][key[2:]]; rows = [(str(g), M["v"][j], M["lo"][j], M["hi"][j], M["n"][j]) for j, g in enumerate(M["g"])]
    for g, v, lo, hi, n in rows:
        if g not in g_ok: continue
        x = [(t[k], v[k], (hi[k] - lo[k]) / 3.92) for k in range(min(len(t), len(v)))
             if v[k] is not None and lo[k] is not None and hi[k] is not None and hi[k] > lo[k] and (n is None or key == "con" or (n[k] or 0) >= MINC)]
        if len(x) >= 3: out[g] = tuple(np.array(c, float) for c in zip(*x))
    return out


def rel_t(S):
    """S = {쟁점: (t, v, se)} → R_t, 시간 층, 칸 수, 쟁점 수"""
    if not S: return None, None, 0, 0
    ss = sum(((v - v.mean()) ** 2).sum() for _, v, _ in S.values()); df = sum(len(v) - 1 for _, v, _ in S.values())
    se2 = np.mean(np.concatenate([s ** 2 for _, _, s in S.values()]))
    if df <= 0 or ss <= 0: return None, None, 0, len(S)
    R = 1 - se2 / (ss / df); G = np.sqrt(max(R, 0) / (1 - R)) if R < 1 else 99
    return float(R), float((4 * G + 1) / 3), int(sum(len(v) for _, v, _ in S.values())), len(S)


def slope(t, v, se):
    w = 1 / np.maximum(se, 1e-6) ** 2; d = t / 24.0; dm = np.average(d, weights=w); vm = np.average(v, weights=w)
    den = (w * (d - dm) ** 2).sum()
    return float((w * (d - dm) * (v - vm)).sum() / den) if den > 0 else np.nan


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    VJ = json.load(open(f"{SPLIT}/validity.json", encoding="utf-8")); V, GATE = VJ["measures"], VJ["gate"]
    DS = {T: VA.load(T) for T in order}
    g_ok = {T: {str(q) for q in DS[T]["G"] if (DS[T]["g"] == q).sum() >= MIN_ART} for T in order}
    TMW = {(T, W): time_at(T, DS[T], W) for T in order for W in WS}
    res = []
    for A in AXES:
        r = dict(A, steps={}, topics={}, score={})
        # 1. 이론 이름 · 카드
        if not A["measures"]:
            r["steps"]["1"] = dict(ok=False, why="측정 카드 없음 - 카드 먼저 (D59)"); res.append(r); continue
        lv = [V[m]["checks"]["content"]["level"] for m in A["measures"]]
        r["steps"]["1"] = dict(ok=True, why="출처 확인: " + " · ".join(lv))
        # 2. 시간 신호
        if A["kind"] == "변화":
            key = A["series"]; r["res"] = {}; r["resolution"] = None
            for W in WS:                       # D67: 작은 창부터, D66 기준을 처음 넘는 창 = 시간 해상도
                allS, tp, sc = {}, {}, {}
                for T in order:
                    TM = TMW[(T, W)]; S = series(TM, key, g_ok[T]); R_, st, nc, ni = rel_t(S)
                    p = TM["move_p"] if key == "lr" else TM.get("con_move_p") if key == "con" else TM["m"][key[2:]]["move_p"]
                    tp[T] = dict(R_t=R_, strata=st, cells=nc, issues=ni, shuffle_p=p)
                    allS.update({(T, g): x for g, x in S.items()})
                    for g, x in S.items(): sc[f"{T}|{g}"] = slope(*x)
                R_, st, nc, ni = rel_t(allS); ps = [x["shuffle_p"] for x in tp.values() if x["shuffle_p"] is not None]
                ok = R_ is not None and R_ >= GATE["rel"] and st >= GATE["strata"] and any(p < GATE["time_p"] for p in ps)
                r["res"][W] = dict(topics=tp, pooled=dict(R_t=R_, strata=st, cells=nc, issues=ni, shuffle_p_min=min(ps) if ps else None), ok=bool(ok))
                if ok and r["resolution"] is None: r["resolution"] = W; r["score"] = sc; r["topics"] = tp; r["pooled"] = r["res"][W]["pooled"]
            if r["resolution"] is None: r["topics"] = r["res"][24]["topics"]; r["pooled"] = r["res"][24]["pooled"]
            r["steps"]["2"] = dict(ok=r["resolution"] is not None, why=" · ".join(
                f"{W}h R_t {x['pooled']['R_t']:.2f} 층 {x['pooled']['strata']:.1f} p {x['pooled']['shuffle_p_min']:.3f} {'✔' if x['ok'] else '✘'}" for W, x in r["res"].items() if x["pooled"]["R_t"] is not None)
                + (f" → 시간 해상도 {r['resolution']} 시간" if r["resolution"] else " → 셋 다 못 넘음")
                + f" (기준 R_t ≥ {GATE['rel']} · 층 ≥ {GATE['strata']:.0f} · p < {GATE['time_p']})")
        else:
            keep = []
            for m in A["measures"]:
                C = V[m]["checks"]; rel = C.get("reliability", {}); rb_ok = all(V[m]["topics"][T].get("robust", C.get("robust", {})).get("ok", True) for T in order) if V[m]["card"]["kind"] == "test" else C.get("robust", {}).get("ok", True)
                ok = (rel.get("R") is not None and rel["R"] >= GATE["rel"] and rel.get("strata", 0) >= GATE["strata"] and rb_ok)
                r["topics"][m] = dict(R=rel.get("R"), strata=rel.get("strata"), robust=rb_ok, ok=ok)
                if ok: keep.append(m)
            r["keep"] = keep
            r["steps"]["2"] = dict(ok=bool(keep), why=" · ".join(f"{V[m]['card']['name']}: R {x['R']:.2f} · 층 {x['strata']:.1f} · 강건성 {'✔' if x['robust'] else '✘'}" if x["R"] is not None else f"{V[m]['card']['name']}: 쟁점 사이 신뢰도 못 잼 (관계 검정) · 강건성 {'✔' if x['robust'] else '✘'}" for m, x in r["topics"].items()))
            if keep:
                v, _, k = VA.issue_scores(keep[0], DS, {})
                r["score"] = {f"{T}|{g}": float(x) for (T, g), x in zip(k, v) if np.isfinite(x)}
        res.append(r)
    # 3. 변별
    P = [r for r in res if r["steps"].get("2", {}).get("ok")]
    pairs = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            k = sorted(set(P[i]["score"]) & set(P[j]["score"]))
            a = np.array([P[i]["score"][x] for x in k]); b = np.array([P[j]["score"][x] for x in k]); m = np.isfinite(a) & np.isfinite(b)
            rho = float(spearmanr(a[m], b[m]).correlation) if m.sum() > 5 else None
            pairs.append(dict(a=P[i]["id"], b=P[j]["id"], rho=rho, n=int(m.sum()), ok=rho is None or abs(rho) < GATE["discr"]))
    drop = set()
    for x in pairs:
        if not x["ok"]:
            A_, B_ = next(r for r in P if r["id"] == x["a"]), next(r for r in P if r["id"] == x["b"])
            lose = A_ if (A_.get("pooled", {}).get("R_t") or 0) < (B_.get("pooled", {}).get("R_t") or 0) else B_
            drop.add(lose["id"])
    for r in P: r["steps"]["3"] = dict(ok=r["id"] not in drop, why="; ".join(f"{x['a']}–{x['b']} ρ {x['rho']:+.2f} (쟁점 {x['n']})" for x in pairs if r["id"] in (x["a"], x["b"]) and x["rho"] is not None) or "견줄 축 없음")
    P = [r for r in P if r["id"] not in drop]
    # 4. 평행 분석
    pa = None
    if len(P) >= 2:
        k = sorted(set.intersection(*[set(r["score"]) for r in P]))
        X = np.array([[P[c]["score"][x] for c in range(len(P))] for x in k]); X = X[np.isfinite(X).all(1)]
        if len(X) >= 10:
            Rk = np.apply_along_axis(rankdata, 0, X); ev = np.sort(np.linalg.eigvalsh(np.corrcoef(Rk.T)))[::-1]
            null = np.array([np.sort(np.linalg.eigvalsh(np.corrcoef(np.column_stack([rng.permutation(c) for c in Rk.T]).T)))[::-1] for _ in range(NPA)])
            thr = np.quantile(null, .95, 0); nf = int(np.argmax(ev <= thr)) if (ev <= thr).any() else len(ev)
            # 문서 4 절 ④: 같은 요인에 실린 축만 묶음. 요인 0 개 = 축끼리 공통 요인 없음 (서로 독립) → 묶을 것 없음
            grp = {}
            if 0 < nf < len(P):
                w, U = np.linalg.eigh(np.corrcoef(Rk.T)); U = U[:, np.argsort(w)[::-1]][:, :nf]
                for c in range(len(P)): grp.setdefault(int(np.argmax(np.abs(U[c]))), []).append(P[c]["id"])
            pa = dict(n_issues=len(X), axes=[r["id"] for r in P], eig=ev.round(3).tolist(), thr=thr.round(3).tolist(), factors=nf, merge=[g for g in grp.values() if len(g) > 1])
    for r in P:
        mg = next((g for g in (pa or {}).get("merge", []) if r["id"] in g), None)
        r["steps"]["4"] = dict(ok=True, merged_with=mg, why=(f"요인 {pa['factors']} (쟁점 {pa['n_issues']}) - " + (f"{' · '.join(mg)} 가 한 요인에 실림 → 한 축으로 묶음" if mg else "다른 축과 같은 요인에 실리지 않음 → 따로 남김") if pa else "축이 하나뿐 - 상한 해당 없음"))
    out = dict(D="D66", gate=GATE, axes=res, pairs=pairs, pa=pa, chosen=[r["id"] for r in P])
    json.dump(out, open(f"{SPLIT}/time_axes.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)
    report(out, order)


def report(out, order):
    f = lambda v, k=2: "—" if v is None else f"{v:.{k}f}"
    L = ["# 시간 축 고르기 결과 (D66)", "", "`python pipeline/time_axes.py` 가 만든다 - 손으로 고치지 말 것. 절차 = [time_axes.md](time_axes.md) 4 절 (결과 보기 전에 고정, 커밋 dfc3e0c). 네 주제 = 개발용 (D65).", "",
         "## 단계마다", "", "| 축 | 꼴 | ① 이론 이름 | ② 시간 신호 | ③ 변별 | ④ 개수 상한 | 결과 |", "|---|---|---|---|---|---|---|"]
    for r in out["axes"]:
        s = r["steps"]; cell = lambda k: "—" if k not in s else f"{'✔' if s[k]['ok'] else '✘'} {s[k]['why']}"
        fin = "**고름**" if r["id"] in out["chosen"] else "뺌"
        L.append(f"| {r['id']} {r['name']} ({r['term']}) · {r['poles'][0]} ↔ {r['poles'][1]} | {r['kind']} | {cell('1')} | {cell('2')} | {cell('3')} | {cell('4')} | {fin} |")
    L += ["", "## 시간 해상도 (D67) - 창마다 모은 시간 신뢰도", "", "| 축 | " + " | ".join(f"창 {W} 시간" for W in WS) + " | 시간 해상도 |", "|---|" + "---|" * (len(WS) + 1)]
    for r in out["axes"]:
        if r["kind"] != "변화" or "res" not in r: continue
        L.append(f"| {r['id']} {r['name']} | " + " | ".join((lambda x: f"R_t {f(x['pooled']['R_t'])} · 층 {f(x['pooled']['strata'], 1)} · 섞기 p {f(x['pooled']['shuffle_p_min'], 3)} {'✔' if x['ok'] else '✘'}")(r["res"][W]) for W in WS) + f" | **{str(r['resolution']) + ' 시간' if r['resolution'] else '없음'}** |")
    L += ["", "## 변화 축 - 주제마다 시간 신뢰도 (해상도 창, 없으면 24 시간 창 · 보고만, 판정은 모은 값)", "", "| 축 | " + " | ".join(order) + " | 모음 |", "|---|" + "---|" * (len(order) + 1)]
    for r in out["axes"]:
        if r["kind"] != "변화" or not r["topics"]: continue
        L.append(f"| {r['id']} {r['name']} | " + " | ".join(f"R_t {f(x['R_t'])} · 층 {f(x['strata'], 1)} · 섞기 p {f(x['shuffle_p'], 3)} (쟁점 {x['issues']} · 칸 {x['cells']})" for x in r["topics"].values()) + f" | R_t {f(r['pooled']['R_t'])} · 층 {f(r['pooled']['strata'], 1)} |")
    if out["pa"]:
        p = out["pa"]; L += ["", "## 평행 분석", "", f"축 {', '.join(p['axes'])} · 쟁점 {p['n_issues']} · 고유값 {p['eig']} · 섞은 자료 95 분위 {p['thr']} → 요인 {p['factors']}"]
    L += ["", "읽기: 시간 신뢰도 R_t = 쟁점 안 시간 변화 가운데 표본 잡음이 아닌 몫. 시간 층 = 잡음 위로 구분되는 시간 수준의 수 (1 = 변화 없음, 2 = 전 · 후 두 국면). 섞기 p = 댓글을 쟁점 안 기사끼리 섞어 시간 순서를 지운 영분포 대비.", ""]
    open("docs/time_axes_report.md", "w", encoding="utf-8").write("\n".join(L))
    for r in out["axes"]:
        print(r["id"], r["name"], {k: v["ok"] for k, v in r["steps"].items()}, r["steps"].get("2", {}).get("why", ""))
    print("고름:", out["chosen"], "평행 분석:", out["pa"] and out["pa"]["factors"])


if __name__ == "__main__":
    main()
