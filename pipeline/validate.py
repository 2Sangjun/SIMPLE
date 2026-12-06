# -*- coding: utf-8 -*-
"""
검증 묶음 (D59) - measures.py 에 등록된 측정마다 같은 검사를 돌려 등급을 매긴다. LLM 없음.
  -> {SPLIT}/validity.json (화면이 읽음 - 배지 · 허용 문장) · docs/measures_report.md (측정 × 검사 표)

검사 (Jacobs & Wallach 2021 의 신뢰도 · 타당도 갈래 + 우리가 더한 셋)
  신뢰도   R = 1 − 평균 SE² ÷ 분산 (분리 신뢰도), 층 = (4G+1)/3 (Wright & Masters 1982). SE = 쟁점 안 기사 다시 뽑기 200 (기사 몫은 포아송 1/√n)
           쟁점 = 네 주제의 기사 20 이상 쟁점 (axes_eval 과 같은 거름). 주제 층 측정은 주제가 4 개라 못 잼 → 탐색
  내용     출처 확인 정도 (본문 · 초록 · 기억) - 기억이면 탐색 위로 못 감
  수렴     같은 축 짝 측정과 순위 상관, 기대 부호 (보고만)
  변별     다른 축 측정과 가장 큰 |순위 상관| < .70 - 넘으면 '다른 축과 겹침' 으로 탐색
  시간     화면에서 움직이는 측정만: axes.json 의 움직임 p < .05 그리고 미리 적은 대안 값에서도 같은 판정 → 아니면 견주기만
  강건성   미리 적은 대안 값 (measures.py robust): 쟁점 점수는 기본과 순위 상관 ≥ .80, 관계 검정은 유의 쟁점 집합 자카드 ≥ .50
  사람 대조 LLM 판정이 들어가면 사람 판정과 대조를 통과해야 탐색 위로
등급 (낮은 쪽이 이김): 숨김 (신뢰도 못 넘음) < 탐색 (내용 · 변별 · 강건성 · 사람 대조 중 하나라도 못 넘음) < 견주기만 (시간 못 넘음) < 확정
문턱 = measures.GATE (D59, 결과를 보기 전에 고정)
python pipeline/validate.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import axes as AX
from measures import MEASURES, BY, GATE, TIERS, HUMAN, RELS, CONTENTS, READS, CELLS, THEORY, THEORY_LOOSE

PEAK_GRID = [(12, 5), (12, 7), (24, 5), (24, 7)]   # D64 정점 몫 설정 넷 (칸 시간, 창 칸)
SPLIT = AX.SPLIT; MIN_ART = 20; NB = 200; NRT = 100   # 시간 검정 대안은 섞기 100 번 (기본 결과는 axes.json 의 200 번)
rng = np.random.default_rng(0)


def load(T):
    b = AX.J(T, "base"); A = b["articles"]; CR = AX.J(T, "cmrel").get("leaves", {}); nm = b["issues"]["names"]
    side = {}
    for v in CR.values():
        for i, (x, y) in (v.get("arts") or {}).items(): side[int(i)] = (x, y)
    ok = [i for i, a in enumerate(A) if a.get("g") is not None and a.get("h") is not None]
    D = dict(h=np.array([A[i]["h"] for i in ok], float), rc=np.array([A[i].get("rc") or 0 for i in ok], float), g=np.array([A[i]["g"] for i in ok]),
             sa=np.array([side.get(i, (0, 0))[0] for i in ok], float), sb=np.array([side.get(i, (0, 0))[1] for i in ok], float))
    D["G"] = sorted(set(D["g"].tolist())); D["A"] = A; D["names"] = nm; D["AXJ"] = AX.J(T, "axes")
    return D


def score(mid, D, I, p):
    """쟁점 하나 (기사 번호 I) 의 점수. p = 대안 값"""
    h, rc = D["h"][I], D["rc"][I]
    if len(I) == 0: return np.nan
    if mid == "att_media": return np.log(len(I) / len(D["h"]))
    if mid == "att_public": return np.log1p(rc.sum() / len(I))
    if mid == "div_issue": return np.log(max(rc.sum(), .5) / D["rc"].sum() / (len(I) / len(D["h"])))
    if mid == "dur_peak" and "bin" not in p:          # D64: 미리 적은 설정 넷의 평균
        v = [score(mid, D, I, {"bin": b_, "win": w_}) for b_, w_ in PEAK_GRID]; v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else np.nan
    if mid in ("dur_life", "dur_peak"):
        bn = p.get("bin", 12); wn = p.get("win", 7); nb = int(D["h"].max() // bn) + 1; k = (h // bn).astype(int)
        if mid == "dur_life": return np.log(len(np.unique(k)))
        cb = np.bincount(k, weights=rc, minlength=nb); pk = int(np.argmax(cb)); tot = cb[max(0, pk - wn):pk + wn + 1].sum()
        return cb[pk] / tot if tot else np.nan
    if mid == "con":
        a, b = D["sa"][I].sum(), D["sb"][I].sum(); n = a + b
        return 4 * a / n * (1 - a / n) if n >= p.get("nmin", 30) else np.nan
    raise KeyError(mid)


# 미리 잰 측정: id → (axes.json 열쇠, 값 칸, 대안 값 → alt 열쇠)
PRE = {"vis_skew": ("vis", "vis", lambda p: str(p["k"]) if "k" in p else None),
       "talk": ("talk", "v", lambda p: "rate" if p.get("stat") == "rate" else ("mn5" if p.get("mn") == 5 else None)),
       "conc": ("conc", "v", lambda p: "mn30" if p.get("mn") == 30 else ("log" if p.get("log") else None)),
       "vis_emo": ("vis_emo", "v", lambda p: str(p["k"]) if "k" in p else None),
       "art_gap": ("art_gap", "v", lambda p: "eq" if p.get("eq") else None),
       "cm_div": ("cm_div", "v", lambda p: "mn20" if p.get("mn") == 20 else ("w" if p.get("w") else None)),
       "top_share": ("top_share", "v", lambda p: str(p["k"]) if "k" in p else None),
       "aff": ("aff", "v", lambda p: "mn20" if p.get("mn") == 20 else None)}     # D64 쟁점 값


def issue_scores(mid, DS, p, se=False):
    vals, ses, keys = [], [], []
    if mid in PRE:                 # axes.py 가 미리 잰 쟁점 값 (기사 다시 뽑기 SE 포함) - 대안 값은 axes.json 의 alt
        key, fld, altk = PRE[mid]
        for T, D in DS.items():
            V = D["AXJ"].get(key, {})
            for q in D["G"]:
                if (D["g"] == q).sum() < MIN_ART: continue
                r = V.get("issues", {}).get(str(q)); ak = altk(p)
                v = (V.get("alt", {}).get(ak, {}).get(str(q)) if ak else r.get(fld)) if r else None
                vals.append(np.nan if v is None else v); keys.append((T, q)); ses.append(np.nan if not r or r.get("se") is None else r["se"])
        return np.array(vals, float), (np.array(ses, float) if se else None), keys
    for T, D in DS.items():
        for q in D["G"]:
            I = np.nonzero(D["g"] == q)[0]
            if len(I) < MIN_ART: continue
            v = score(mid, D, I, p); vals.append(v); keys.append((T, q))
            if se:
                if mid == "att_media": ses.append(1 / np.sqrt(len(I)))
                else:
                    bs = [score(mid, D, rng.choice(I, len(I)), p) for _ in range(NB)]; bs = [x for x in bs if np.isfinite(x)]
                    ses.append(np.std(bs) if len(bs) > 20 else np.nan)
    return np.array(vals, float), (np.array(ses, float) if se else None), keys


def reliability(v, s):
    m = np.isfinite(v) & np.isfinite(s)
    if m.sum() < 10: return None, None, int(m.sum())
    r = 1 - np.mean(s[m] ** 2) / np.var(v[m], ddof=1); G = np.sqrt(max(r, 0) / (1 - r)) if r < 1 else 99
    return float(r), float((4 * G + 1) / 3), int(m.sum())


def rho(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m]).correlation) if m.sum() > 5 else None


def time_check(kind, T, D, alt, mid=None):
    """화면 움직임 검정의 대안 값 판정 - kind: move (주목도 평면) · jsd · con · art (새 칸, axes.art_time)"""
    if kind == "art":
        ST = D.setdefault("ST", AX.art_stats(T, D["A"], D["G"]))
        return AX.art_time(mid, D["AXJ"]["time"]["t"], ST[mid], half=alt.get("half"), mina=alt.get("mina", 3), nr=NRT, nb=0)["move_p"]
    if kind in ("move", "jsd"):
        tm = AX.timeline(D["h"], D["rc"], D["g"], D["G"], D["sa"], D["sb"], half=alt.get("half"), mina=alt.get("mina", 3), nr=NRT)
        return tm["move_p" if kind == "move" else "jsd_p"]
    if kind == "con":
        CMS = D.setdefault("CMS", AX.cm_sample(T, D["A"], D["G"]))
        ts = np.arange(0, D["h"].max() + AX.STEP, AX.STEP)
        return AX.contention_t(ts, D["G"], CMS, half=alt.get("half"), nmin=alt.get("nmin", 30), nr=NRT)["con_move_p"]


def lead_sets(T, D, alt):
    """유의 쟁점 집합 (자카드, 보고만) + 쟁점마다 방향 점수 z (D64 강건성 판정): z = Φ⁻¹(1 − p_기사→댓글) − Φ⁻¹(1 − p_댓글→기사), + = 보도가 먼저"""
    from scipy.stats import norm
    CMS = D.setdefault("CMS", AX.cm_sample(T, D["A"], D["G"]))
    L = AX.leadlag(D["h"], D["g"], D["G"], CMS, lb=alt.get("lb"), lmax=alt.get("lmax"), tail=alt.get("tail", 24))
    cl = lambda p: min(max(p, 1e-12), 1 - 1e-12)
    z = {g: float(norm.isf(cl(r["a2c"])) - norm.isf(cl(r["c2a"]))) for g, r in L["issues"].items() if r.get("c2a") is not None and r.get("a2c") is not None}
    return {g for g, r in L["issues"].items() if (r.get("c2a_q") or 1) < .05}, L["n_test"], z


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    DS = {T: load(T) for T in order}; AXJ = {T: AX.J(T, "axes") for T in order}
    out = {"D": "D59", "gate": GATE, "tiers": TIERS, "measures": {}}
    base = {m["id"]: issue_scores(m["id"], DS, {}, se=True) for m in MEASURES if m["kind"] == "score"}
    for m in MEASURES:
        mid, R = m["id"], {"card": {k: (v if k != "not_" else v) for k, v in m.items() if k not in ("say",)}, "say": m["say"], "checks": {}, "topics": {}}
        C = R["checks"]; why = []
        # 내용
        C["content"] = {"source": m["source"][0], "level": m["source"][1], "ok": m["source"][1] != "기억"}
        if not C["content"]["ok"]: why.append("출처를 원문으로 확인 못 함")
        # 사람 대조 - 주제마다 (아래)
        C["human"] = {"state": "해당 없음" if not m["llm"] else "주제마다", "records": HUMAN.get(m["human"], {}) if m["llm"] else {}}
        tier = 3
        if m["kind"] == "score":
            v, s, kb = base[mid]; r, st, n = reliability(v, s)
            C["reliability"] = {"R": r, "strata": st, "n": n, "ok": r is not None and r >= GATE["rel"] and st >= GATE["strata"]}
            if not C["reliability"]["ok"]: tier = 0; why.insert(0, f"신뢰도 R {r:.2f} · 층 {st:.1f} (문턱 R {GATE['rel']} · 층 {GATE['strata']:.0f})")
            same = {m.get("same_as"), *[o["id"] for o in MEASURES if o.get("same_as") == mid]} - {None}   # 구조상 같은 양 (카드에 적음) 은 변별에서 빼고 따로 적음
            others = [(o["id"], rho(v, base[o["id"]][0])) for o in MEASURES if o["kind"] == "score" and o["axis"] != m["axis"] and o["id"] not in same]
            if same: C["same_as"] = [(o, rho(v, base[o][0])) for o in same]
            top = max(others, key=lambda x: abs(x[1] or 0))
            C["discriminant"] = {"with": top[0], "rho": top[1], "ok": abs(top[1] or 0) < GATE["discr"]}
            if not C["discriminant"]["ok"]: why.append(f"다른 축 ({BY[top[0]]['name']}) 과 겹침 ρ {top[1]:+.2f}")
            if m["convergent"]:
                pid, sg = m["convergent"]; rr = rho(v, base[pid][0])
                C["convergent"] = {"with": pid, "rho": rr, "expect": sg, "as_expected": rr is not None and (rr > 0) == (sg == "+")}
            rb = []; ALTV = []
            for alt in m["robust"]:
                va, _, _ = issue_scores(mid, DS, alt, se=False); rb.append({"alt": alt, "rho": rho(v, va)}); ALTV.append((alt, va))
            C["robust"] = {"alts": rb, "ok": all((x["rho"] or 0) >= GATE["robust_rho"] for x in rb)}
            if not C["robust"]["ok"]: why.append("대안 값에서 순위가 바뀜 " + ", ".join(f"{x['alt']} ρ {x['rho']:.2f}" for x in rb if (x['rho'] or 0) < GATE['robust_rho']))
        elif m["kind"] == "topic":
            C["reliability"] = {"R": None, "n": len(order), "ok": False, "note": "주제 4 개 - 신뢰도 못 잼, 95% 구간만"}
            why.append("주제 수가 적어 신뢰도를 못 잼"); C["robust"] = {"alts": [], "ok": True}
        if not C["content"]["ok"] or not C.get("discriminant", {"ok": True})["ok"] or not C.get("robust", {}).get("ok", True) or m["kind"] == "topic":
            tier = min(tier, 1)
        for T in order:
            D = DS[T]; t_tier, t_why = tier, list(why); TT = {}
            if m["llm"]:
                rec = HUMAN.get(m["human"], {}).get(T, []); hok = bool(rec) and all(x["kappa"] >= GATE["kappa"] for x in rec)
                TT["human"] = {"records": rec, "ok": hok}
                if not hok:
                    t_tier = min(t_tier, 1)
                    t_why.append("LLM 편 판정 - 사람 대조 " + ("없음" if not rec else ", ".join(f"{x['issue']} κ {x['kappa']:.2f}" for x in rec) + f" (문턱 {GATE['kappa']})"))
            if m["kind"] == "test":
                s0, n0, z0 = lead_sets(T, D, {}); js = []
                for alt in m["robust"]:
                    s1, _, z1 = lead_sets(T, D, alt); j = len(s0 & s1) / len(s0 | s1) if (s0 | s1) else 1.0
                    g_ = sorted(set(z0) & set(z1)); r_ = rho(np.array([z0[x] for x in g_]), np.array([z1[x] for x in g_]))
                    js.append({"alt": alt, "jaccard": j, "sig": sorted(s1), "rho": r_, "n": len(g_)})
                # D64: 방향 점수의 순위 상관 ≥ robust_rho (쟁점 점수와 같은 문턱). 자카드는 유의 쟁점이 0 ~ 2 개면 하나만 바뀌어도 0 이 되어 보고만
                ok = all((x["rho"] or 0) >= GATE["robust_rho"] for x in js)
                TT["robust"] = {"sig": sorted(s0), "n_test": n0, "alts": js, "ok": ok}
                t_tier = 3 if ok else 1
                if not ok: t_why.append("설정을 바꾸면 쟁점 방향 순위가 바뀜 (ρ " + ", ".join(f"{x['rho']:.2f}" if x['rho'] is not None else "—" for x in js) + f", 문턱 {GATE['robust_rho']})")
                if not C["content"]["ok"]: t_tier = min(t_tier, 1)
            elif m["time"]:
                p0 = AXJ[T]["time"]["m"][mid]["move_p"] if m["time"] == "art" else {"move": AXJ[T]["time"]["move_p"], "jsd": AXJ[T]["time"]["jsd_p"], "con": AXJ[T]["time"].get("con_move_p")}[m["time"]]
                pa = [{"alt": alt, "p": time_check(m["time"], T, D, alt, mid)} for alt in (m.get("time_robust") or [a for a in m["robust"] if set(a) & {"half", "mina", "nmin"}])]
                same = all((x["p"] < GATE["time_p"]) == (p0 < GATE["time_p"]) for x in pa)
                TT["time"] = {"p": p0, "alts": pa, "ok": p0 < GATE["time_p"] and same}
                if not TT["time"]["ok"]:
                    t_tier = min(t_tier, 2); t_why.append("시간 변화가 잡음과 구분 안 됨" if p0 >= GATE["time_p"] else "대안 값에서 시간 판정이 바뀜 (" + ", ".join(f"{x['alt']} p {x['p']:.3f}" for x in pa) + ")")
            if mid == "aff":
                TT["value"] = AXJ[T].get("aff")
                a_ = (TT["value"] or {}).get("side", {})
                if a_.get("D") is None: t_tier = 0; t_why.insert(0, "편 판정 답글이 모자람")
                elif a_["p"] >= GATE["time_p"]: t_why.append(f"상대 편 · 같은 편 차이가 잡음 안 (D {a_['D']:+.3f}, p {a_['p']:.3f})")
            TT["tier"] = TIERS[t_tier]; TT["why"] = t_why
            # D65 수준 주장용 등급 ('0 보다 큰가' 같은 가설): 쟁점끼리 구분 (신뢰도) · 시간 변화는 묻지 않음 - 그 주장이 쓰지 않으니까.
            # 대신 부호 강건성 = 미리 적은 대안 값에서도 주제 값 (쟁점 가운데값 · aff 는 D) 의 부호가 같은가. 내용 · 변별 · 사람 대조는 그대로
            lv, lw = 3, []
            if not C["content"]["ok"]: lv = 1; lw.append("출처를 원문으로 확인 못 함")
            if not C.get("discriminant", {"ok": True})["ok"]: lv = 1; lw.append("다른 축과 겹침")
            if m["llm"] and not TT["human"]["ok"]: lv = 1; lw.append(t_why[-1] if t_why and t_why[-1].startswith("LLM") else "사람 대조 못 넘음")
            sg = None
            if m["kind"] == "score":
                msk = np.array([k[0] == T for k in kb]); b0 = float(np.nanmedian(v[msk])) if np.isfinite(v[msk]).any() else None
                al = [{"alt": a, "v": float(np.nanmedian(va[msk])) if np.isfinite(va[msk]).any() else None} for a, va in ALTV]
                sg = {"base": b0, "alts": al, "ok": b0 is not None and all(x["v"] is not None and np.sign(x["v"]) == np.sign(b0) for x in al)}
            elif mid == "aff":
                a0 = (AXJ[T].get("aff") or {}).get("side", {}).get("D"); a1 = (AXJ[T].get("aff") or {}).get("rel", {}).get("D")
                sg = {"base": a0, "alts": [{"alt": {"편 대신": "반박 vs 지지"}, "v": a1}], "ok": a0 is not None and a1 is not None and np.sign(a0) == np.sign(a1)}
                if a0 is None: lv = 0; lw.insert(0, "편 판정 답글이 모자람")
            if sg is not None and not sg["ok"] and lv > 0:
                lv = min(lv, 1); lw.append("대안 값에서 부호가 바뀜 (" + ", ".join(f"{x['alt']} {x['v']:+.3f}" if x["v"] is not None else f"{x['alt']} —" for x in sg["alts"]) + ")")
            TT["level_use"] = {"tier": TIERS[lv], "why": lw, "sign": sg}
            R["topics"][T] = TT
            print(f"  {mid:<10} {T:<5} {TIERS[t_tier]:<4} {' · '.join(t_why)}")
        out["measures"][mid] = R
    out["frame"] = frame(out, order)
    out["theory"] = {"theories": THEORY, "loose": THEORY_LOOSE}
    json.dump(out, open(f"{SPLIT}/validity.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)
    report(out, order)


def frame(out, order):
    """틀 (D60): 칸마다 측정 · 주제별 등급 · 칸 상태. 칸 상태 (주제마다) = 측정 중 가장 좋은 등급 - 확정 · 견주기만 → 덮음, 탐색 · 숨김 → 쟀지만 미확정"""
    cells = []
    for r, rn, rq in RELS:
        for c, cn in CONTENTS:
            K = CELLS[(r, c)]; ms = [m for m in MEASURES if tuple(m["cell"]) == (r, c)]
            st = {}
            for T in order:
                if ms:
                    b = max(TIERS.index(out["measures"][m["id"]]["topics"][T]["tier"]) for m in ms)
                    st[T] = "덮음" if b >= 2 else "쟀지만 미확정"
                else: st[T] = K.get("status", "후보")
            reads = {k: [m["id"] for m in ms if k in m["reads"]] for k, _, _ in READS}
            cells.append({"rel": r, "content": c, "q": K["q"], "theory": K["theory"], "note": K.get("note"), "measures": [m["id"] for m in ms], "reads": reads, "state": st})
    return {"rels": RELS, "contents": CONTENTS, "reads": READS, "cells": cells}


def report(out, order):
    f = lambda v, k=2: "—" if v is None else f"{v:.{k}f}"
    L = ["# 측정 검증 보고 (D59)", "", "`python pipeline/validate.py` 가 만든다 - 손으로 고치지 말 것. 카드 = [measures.py](../pipeline/measures.py), 검사 = [validate.py](../pipeline/validate.py).",
         f"문턱 (D59, 결과 보기 전 고정): 신뢰도 R ≥ {GATE['rel']} · 층 ≥ {GATE['strata']:.0f} · 시간 p < {GATE['time_p']} (대안 값에서도 같은 판정) · 강건성 순위 상관 ≥ {GATE['robust_rho']} / 자카드 ≥ {GATE['robust_jac']} · 변별 |ρ| < {GATE['discr']}", "",
         "## 측정 × 검사", "", "| 측정 | 축 | 출처 (확인) | 신뢰도 R · 층 | 변별 (가장 겹치는 다른 축) | 수렴 (짝) | 강건성 | 사람 대조 |", "|---|---|---|---|---|---|---|---|"]
    for mid, R in out["measures"].items():
        C, c = R["checks"], R["card"]
        rel = C.get("reliability", {}); dis = C.get("discriminant"); cv = C.get("convergent"); rb = C.get("robust", {})
        L.append(f"| {c['name']} | {c['axis']} | {C['content']['source']} ({C['content']['level']}) | {f(rel.get('R'))} · {f(rel.get('strata'), 1)}{' ' + rel['note'] if rel.get('note') else ''} | "
                 + (f"{BY[dis['with']]['name']} {dis['rho']:+.2f}" if dis else "—") + ("".join(f"<br>구조상 같은 양: {BY[o]['name']} {r:+.2f}" for o, r in C.get("same_as", [])) ) + " | " + (f"{BY[cv['with']]['name']} {cv['rho']:+.2f} (기대 {cv['expect']})" if cv else "—") + " | "
                 + (", ".join(f"{x['alt']} ρ {f(x['rho'])}" for x in rb.get("alts", [])) or "대안 없음 (손 값 없음)" if c["kind"] != "test" else "주제마다 아래") + f" | {C['human']['state']}" + (" - " + "; ".join(f"{t}: " + ", ".join(f"{x['issue']} κ {x['kappa']:.2f}" for x in r) for t, r in C['human']['records'].items()) if C['human'].get('records') else "") + " |")
    L += ["", "## 등급 (주제마다)", "", "| 측정 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for mid, R in out["measures"].items():
        L.append(f"| {R['card']['name']} | " + " | ".join(f"**{R['topics'][T]['tier']}**" + (f"<br>{'<br>'.join(R['topics'][T]['why'])}" if R['topics'][T]['why'] else "") for T in order) + " |")
    L += ["", "## 이론 틀 - 이론 → 개념 → 기사 · 댓글로 잰 측정 (주제별 등급)", "", "근거: [framework.md](framework.md) 1 ~ 3 절. 개념과 측정 사이 거리 = '거리' 열", "",
          "| 이론 | 개념 (원어) | 기사로 | 댓글로 | 측정 (특검/부캉이/북한/지방선거) | 거리 |", "|---|---|---|---|---|---|"]
    for t in THEORY:
        for c in t["concepts"]:
            ms = "<br>".join(f"{out['measures'][m]['card']['name']} (" + "/".join(out['measures'][m]['topics'][T]['tier'] for T in order) + ")" for m in c["measures"])
            L.append(f"| {t['name']} | {c['name']} ({c['term']}) | {c['art']} | {c['cm']} | {ms} | {c['gap']} |")
    L.append("| 부록 (이론 개념 없음) | - | - | - | " + "<br>".join(f"{out['measures'][m]['card']['name']} (" + "/".join(out['measures'][m]['topics'][T]['tier'] for T in order) + ")" for m in THEORY_LOOSE) + " | - |")
    F = out["frame"]; ic = {"덮음": "✅", "쟀지만 미확정": "🔄", "어려움": "✗", "해당 없음": "·"}
    L += ["", "## 틀 (D60) - 세 관계 × 다섯 내용, 칸마다 측정 (주제별 등급)", "", "✅ 덮음 (확정 · 견주기만 측정이 있음) · 🔄 쟀지만 미확정 · ⬜ 후보 · ✗ 어려움 · 근거: [framework.md](framework.md)", "",
          "| 관계 · 내용 | " + " | ".join(n for _, n in F["contents"]) + " |", "|---|" + "---|" * len(F["contents"])]
    for r, rn, _ in F["rels"]:
        row = []
        for c, _ in F["contents"]:
            x = next(y for y in F["cells"] if y["rel"] == r and y["content"] == c); sts = set(x["state"].values())
            ico = "".join(sorted({ic.get(v, "⬜") for v in sts}))
            ms = "<br>".join(f"{out['measures'][m]['card']['name']} (" + "/".join(out['measures'][m]['topics'][T]['tier'] for T in order) + ")" for m in x["measures"])
            rd = " · ".join(n for k, n, _ in F["reads"] if x["reads"][k])
            row.append(f"{ico} {x['q']}" + (f"<br>{ms}" if ms else "") + (f"<br>시간: {rd}" if rd else "") + (f"<br><i>{x['note']}</i>" if x.get("note") and not ms else ""))
        L.append(f"| **{rn}** | " + " | ".join(row) + " |")
    L += ["", "측정 옆 괄호 = 주제 순서 (" + " / ".join(order) + ") 의 등급"]
    L += ["", "등급: 확정 = 모든 검사 통과 (시간 화면이면 시간도) · 견주기만 = 시간 변화는 잡음 안 (기간 전체로만) · 탐색 = 내용 · 변별 · 강건성 · 사람 대조 중 하나를 못 넘음 (결론으로 쓰지 않음) · 숨김 = 신뢰도를 못 넘음", ""]
    open("docs/measures_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
