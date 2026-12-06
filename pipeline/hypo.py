# -*- coding: utf-8 -*-
"""
가설 판정 (D63 첫 판, 11/19 - 개발자 '사용자가 가설적 이론을 세우면 우리가 그거에 맞게 지표를 만들고 평가할 수 있도록')
theories.py 의 이론마다 가설을 주제별로 판정 -> {SPLIT}/hypo.json · docs/hypo_report.md   (LLM 없음)
validate.py 를 먼저 돌려야 함 (측정 등급을 씀).

검정 (가설의 test 꼴, theories.py 머리글):
  assoc x y ±  주제 안 쟁점끼리 스피어만 ρ, 영분포 = 주제 안 y 섞기 NP 번, 방향을 정한 한쪽 p
  sign m ±     aff = 주제 값 D 의 95% 구간 (axes.py, 답글 다시 뽑기) 이 0 을 넘나 / 그 밖 = 쟁점 값 윌콕슨 부호 순위 한쪽 p
  lead         axes.json lead 의 쟁점마다 그레인저 q < .05 - 기사 먼저만 유의한 쟁점 수 대 댓글 먼저만 유의한 쟁점 수, 이항 한쪽 p
  need         측정 없음 → '지표 필요'
판정: 모든 검정 (가설 × 주제, need 뺌) 에 BH → q < .05 이고 예측 방향 = 지지, 반대 방향 (반대쪽 한쪽 q < .05) = 반대, 그 밖 = 판단 못 함.
결론 등급 (측정 등급, D59): 쓴 측정이 모두 확정 · 견주기만 = 결론 / 하나라도 탐색 = 탐색 (결론 아님) / 하나라도 숨김 = 판정 안 함.
  견주기만도 결론에 넣는 까닭 = 이 가설들은 쟁점끼리 견주는 물음이라 (견주기만 = 쟁점끼리 견주기는 믿을 만함).
손 값 (D63 ⏳): q .05 · BH · 섞기 2000 · 쟁점 기사 20 이상 (validate.py MIN_ART 와 같음)
python pipeline/hypo.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr, wilcoxon, binomtest
import axes as AX
import validate as VA
from theories import THEORY

SPLIT = AX.SPLIT; NP = 2000; Q = 0.05
rng = np.random.default_rng(3)
GRADE = {"확정": 3, "견주기만": 2, "탐색": 1, "숨김": 0}
# D65 (11/20 개발자 '좋아 그렇게 하자'): 측정 검사를 주장의 꼴에 맞춤 - 견주기 (assoc · lead: 쟁점 X 가 크면 Y 도 큰가) 는 쟁점 구분이 필요해 측정 등급 그대로,
# 수준 (sign: 전체가 0 보다 큰가) 은 쟁점 구분 (신뢰도) 대신 부호 강건성을 보는 '수준 주장용 등급' (validate.py level_use)
CLAIM = {"assoc": "견주기", "lead": "견주기", "sign": "수준", "need": "-"}
# D65 규칙 고정: 이 네 주제는 규칙을 다듬은 개발용 (D63 '전체' 열 · D64 · D65 모두 결과를 본 뒤 정함). 새 주제는 규칙을 바꾸지 않고 한 번 돌리는 확인용
DEV = ["특검", "부캉이", "북한", "지방선거"]


def vals(mid, T, D):
    v, _, k = VA.issue_scores(mid, {T: D}, {})
    return {kk[1]: x for kk, x in zip(k, v) if np.isfinite(x)}


def t_assoc(T, D, x, y, s):
    X, Y = vals(x, T, D), vals(y, T, D); g = sorted(set(X) & set(Y))
    if len(g) < 6: return dict(stat=None, n=len(g), p=None, p_opp=None, note="쟁점이 6 개 미만")
    a = np.array([X[q] for q in g]); b = np.array([Y[q] for q in g]); sg = 1 if s == "+" else -1
    r = spearmanr(a, b).correlation; nl = np.array([spearmanr(a, rng.permutation(b)).correlation for _ in range(NP)])
    return dict(stat=round(float(r), 3), label=f"ρ {r:+.2f}", n=len(g), p=float((1 + (sg * nl >= sg * r).sum()) / (1 + NP)), p_opp=float((1 + (-sg * nl >= -sg * r).sum()) / (1 + NP)))


def t_sign(T, D, m, s):
    sg = 1 if s == "+" else -1
    if m == "aff":
        a = (D["AXJ"].get("aff") or {}).get("side") or {}
        if a.get("D") is None: return dict(stat=None, n=0, p=None, p_opp=None, note="편 판정 답글이 모자람")
        lo, hi = a["ci"]; pp = a["p"] / 2            # 양쪽 p 를 한쪽으로 - 구간 판정과 같이 씀
        return dict(stat=round(a["D"], 3), label=f"D {a['D']:+.3f} [{lo:+.3f}, {hi:+.3f}]", n=a["n_out"] + a["n_in"],
                    p=pp if sg * a["D"] > 0 else 1 - pp, p_opp=pp if sg * a["D"] < 0 else 1 - pp)
    v = np.array(list(vals(m, T, D).values()))
    if len(v) < 6: return dict(stat=None, n=len(v), p=None, p_opp=None, note="쟁점이 6 개 미만")
    return dict(stat=round(float(np.median(v)), 4), label=f"쟁점 가운데값 {np.median(v):+.3f} (쟁점 {(sg * v > 0).sum()}/{len(v)} 이 예측 방향)", n=len(v),
                p=float(wilcoxon(v, alternative="greater" if sg > 0 else "less").pvalue), p_opp=float(wilcoxon(v, alternative="less" if sg > 0 else "greater").pvalue))


def t_lead(T, D):
    L = (D["AXJ"].get("lead") or {}).get("issues", {})
    a = sum(1 for r in L.values() if (r.get("a2c_q") or 1) < .05 and (r.get("c2a_q") or 1) >= .05)
    c = sum(1 for r in L.values() if (r.get("c2a_q") or 1) < .05 and (r.get("a2c_q") or 1) >= .05)
    if a + c == 0: return dict(stat=0, label=f"선후가 유의한 쟁점 없음 (검정 쟁점 {len(L)})", n=len(L), p=1.0, p_opp=1.0)
    return dict(stat=a - c, label=f"보도 먼저 {a} · 댓글 먼저 {c} (검정 쟁점 {len(L)})", n=a + c,
                p=float(binomtest(a, a + c, .5, alternative="greater").pvalue), p_opp=float(binomtest(c, a + c, .5, alternative="greater").pvalue))


def pooled(DS, test):
    """주제 전체 (11/19 주제별 결과를 본 뒤 더함 - 주제 하나의 쟁점 수 6 ~ 25 로 힘이 약해서): 주제 안 비교를 모음
    assoc = 주제마다 ρ 를 쟁점 수 무게로 평균, 영분포 = 주제 안 섞기 / sign = 쟁점 값 모아 윌콕슨 (aff = 주제 D 역분산 평균, 정규 근사) / lead = 쟁점 수 합"""
    k = test[0]
    if k == "assoc":
        x, y, s = test[1:]; sg = 1 if s == "+" else -1; P = []
        for T, D in DS.items():
            X, Y = vals(x, T, D), vals(y, T, D); g = sorted(set(X) & set(Y))
            if len(g) >= 6: P.append((np.array([X[q] for q in g]), np.array([Y[q] for q in g])))
        if not P: return dict(stat=None, n=0, p=None, p_opp=None)
        w = np.array([len(a) for a, _ in P], float); f = lambda Z: float(sum(wi * spearmanr(a, b).correlation for wi, (a, b) in zip(w, Z)) / w.sum())
        r = f(P); nl = np.array([f([(a, rng.permutation(b)) for a, b in P]) for _ in range(NP)])
        return dict(stat=round(r, 3), label=f"ρ {r:+.2f} (주제 {len(P)} · 쟁점 {int(w.sum())})", n=int(w.sum()), p=float((1 + (sg * nl >= sg * r).sum()) / (1 + NP)), p_opp=float((1 + (-sg * nl >= -sg * r).sum()) / (1 + NP)))
    if k == "sign" and test[1] == "aff":
        from scipy.stats import norm
        sg = 1 if test[2] == "+" else -1; Ds, Ws = [], []
        for D in DS.values():
            a = (D["AXJ"].get("aff") or {}).get("side") or {}
            if a.get("D") is not None: se = (a["ci"][1] - a["ci"][0]) / 3.92; Ds.append(a["D"]); Ws.append(1 / se ** 2)
        Ds, Ws = np.array(Ds), np.array(Ws); m = float((Ds * Ws).sum() / Ws.sum()); z = m * np.sqrt(Ws.sum())
        return dict(stat=round(m, 3), label=f"D 역분산 평균 {m:+.3f} (주제 {len(Ds)})", n=len(Ds), p=float(norm.sf(sg * z)), p_opp=float(norm.sf(-sg * z)))
    if k == "sign":
        sg = 1 if test[2] == "+" else -1; v = np.concatenate([np.array(list(vals(test[1], T, D).values())) for T, D in DS.items()])
        return dict(stat=round(float(np.median(v)), 4), label=f"쟁점 가운데값 {np.median(v):+.3f} (쟁점 {(sg * v > 0).sum()}/{len(v)} 이 예측 방향)", n=len(v),
                    p=float(wilcoxon(v, alternative="greater" if sg > 0 else "less").pvalue), p_opp=float(wilcoxon(v, alternative="less" if sg > 0 else "greater").pvalue))
    if k == "lead":
        R = [t_lead(T, D) for T, D in DS.items()]
        a = sum(int(r["label"].split("보도 먼저 ")[1].split(" ")[0]) for r in R if "보도 먼저" in r["label"]); c = sum(int(r["label"].split("댓글 먼저 ")[1].split(" ")[0]) for r in R if "댓글 먼저" in r["label"])
        if a + c == 0: return dict(stat=0, label="선후가 유의한 쟁점 없음", n=0, p=1.0, p_opp=1.0)
        return dict(stat=a - c, label=f"보도 먼저 {a} · 댓글 먼저 {c}", n=a + c, p=float(binomtest(a, a + c, .5, alternative="greater").pvalue), p_opp=float(binomtest(c, a + c, .5, alternative="greater").pvalue))


def used(test):
    k = test[0]
    return [test[1], test[2]] if k == "assoc" else [test[1]] if k == "sign" else ["lead"] if k == "lead" else []


def bh(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); q = np.empty(m); prev = 1.0
    for r in range(m, 0, -1): i = o[r - 1]; prev = min(prev, ps[i] * m / r); q[i] = prev
    return q


def tier_for(M, T, claim):
    return M["topics"][T]["level_use"]["tier"] if claim == "수준" else M["topics"][T]["tier"]


def checks(M, T, gate, claim="견주기"):
    """측정 하나 · 주제 하나의 검사 숫자 → [{k 검사, v 값, g 기준, ok}] - 보고 · 화면의 '몇이라서 어떤 등급' (D59 문턱)"""
    C, TT, out = M["checks"], M["topics"][T], []
    out.append(("내용 (출처 확인)", C["content"]["level"], "본문 · 초록", C["content"]["ok"]))
    r = C.get("reliability", {}) if claim != "수준" else {}
    if r.get("R") is not None: out.append(("신뢰도 R · 층", f"{r['R']:.2f} · {r['strata']:.1f}", f"≥ {gate['rel']} · ≥ {gate['strata']:.0f}", r["ok"]))
    elif r: out.append(("신뢰도 R", "못 잼", r.get("note", ""), False))
    d = C.get("discriminant")
    if d: out.append(("변별 (다른 축과 겹침)", f"순위 상관 크기 {abs(d['rho'] or 0):.2f}", f"< {gate['discr']}", d["ok"]))
    rb = (TT.get("robust") or C.get("robust") or {}) if claim != "수준" else {}
    sg = TT.get("level_use", {}).get("sign") if claim == "수준" else None
    if sg:
        out.append(("부호 강건성 (대안 값에서도 같은 부호)", " · ".join(f"{x:+.3f}" if x is not None else "—" for x in [sg["base"]] + [a["v"] for a in sg["alts"]]), "모두 같은 부호", sg["ok"]))
    if rb.get("alts"):
        v = [x.get("rho") for x in rb["alts"]]
        out.append(("강건성 (대안 값 순위 상관, 가장 낮은 값)", "—" if None in v else f"{min(v):.2f}", f"≥ {gate['robust_rho']}", rb["ok"]))
    if TT.get("human"):
        rec = TT["human"]["records"]
        out.append(("사람 대조 κ", ", ".join(f"{x['kappa']:.2f}" for x in rec) or "없음", f"모두 ≥ {gate['kappa']}", TT["human"]["ok"]))
    if TT.get("time") and claim != "수준":
        out.append(("시간 변화 p (대안 값도 같은 판정)", f"{TT['time']['p']:.3f}", f"< {gate['time_p']}", TT["time"]["ok"]))
    return [dict(k=a, v=b, g=c, ok=bool(d_)) for a, b, c, d_ in out]


GLOSSARY = ["", "## 용어 - 세 층", "",
    "같은 낱말이 층마다 다른 뜻으로 쓰이지 않게 셋을 나눈다: **측정 등급** (지표를 믿을 수 있나) → **결론 등급** (그 가설에 쓸 수 있나) → **판정** (가설이 맞나).", "",
    "| 층 | 말 | 뜻 |", "|---|---|---|",
    "| 사다리 | 이론 · 개념 · 지표 · 측정 | 이론 (의제 설정) → 개념 = 이론이 말하는 잴 수 있는 성질, 곧 이름 (대상 현저성의 전이) → 지표 = 무엇으로 재나, 기사 · 댓글 (쟁점 기사 수) → 측정 = 계산 식 하나와 그 점수 (미디어 현저성). Adcock & Collier 2001 |",
    "| 검사 (D59) | 신뢰도 R · 층 | 쟁점끼리 점수 차이가 다시 뽑기 잡음보다 큰가. R = 1 − 평균 SE² ÷ 쟁점 사이 분산, 층 = 잡음 위로 구분되는 수준 수 (Wright & Masters 1982). 문턱 R ≥ .70 · 층 ≥ 2 |",
    "| 검사 | 강건성 | 미리 적어 둔 대안 손 값으로 다시 쟀을 때 쟁점 순위가 유지되나. 순위 상관 ρ ≥ .80 (의제 설정 방향은 쟁점 방향 점수의 ρ, D64) |",
    "| 검사 | 변별 | 다른 축 측정과 같은 것을 재고 있지 않나. 가장 큰 순위 상관의 크기 < .70 |",
    "| 검사 | 사람 대조 κ | LLM 편 판정이 사람 판정과 맞나. 코언 κ ≥ .61 (Landis & Koch 1977 '상당한 일치') |",
    "| 검사 | 시간 변화 p | 쟁점 안 값의 시간 움직임이 섞기 영분포보다 큰가. p < .05, 대안 값에서도 같은 판정 |",
    "| 측정 등급 | 확정 | 모든 검사 통과 - 쟁점끼리 견주기와 시간 변화 둘 다 말할 수 있음 |",
    "| 측정 등급 | 견주기만 | 시간 변화만 못 넘음 - 쟁점끼리 (기간 전체) 견주기는 말할 수 있음 |",
    "| 측정 등급 | 탐색 | 내용 · 변별 · 강건성 · 사람 대조 중 하나를 못 넘음 - 방향만 참고 |",
    "| 측정 등급 | 숨김 | 신뢰도를 못 넘음 - 쟁점 값이 잡음과 구분 안 됨 |",
    "| 주장의 꼴 (D65) | 견주기 · 수준 | 견주기 = 쟁점 X 가 크면 Y 도 큰가 (A-H1 · A-H2 · A-H3 · C-H1) - 쟁점끼리 구분돼야 하므로 측정 등급 그대로. 수준 = 전체가 0 보다 큰가 (B-H1 · D-H1) - 쟁점끼리 달라야 할 필요가 없어 신뢰도 · 시간 변화 대신 '대안 값에서도 같은 부호인가' (부호 강건성) 를 봄. 내용 · 변별 · 사람 대조는 둘 다. Jacobs & Wallach 2021 (신뢰도는 쓰임에 따라) |",
    "| 주제 | 개발용 · 확인용 (D65) | 개발용 = 규칙을 다듬는 데 결과를 본 주제 (지금 넷) - 탐색적. 확인용 = 규칙 고정 뒤 처음 돌리는 주제 - 여기서 나온 판정이 확인 결과 |",
    "| 결론 등급 | 결론 · 탐색 (결론 아님) · 판정 안 함 | 가설에 쓴 측정 등급 가운데 가장 낮은 것. 견주기만 이상 = 결론 (가설이 쟁점끼리 견주는 물음이라) · 탐색 → 탐색 · 숨김 → 판정 안 함 |",
    "| 검정 | ρ · D · 가운데값 · 보도 먼저 n | 쟁점끼리 스피어만 ρ (assoc) · 정서 양극화 D = 상대 편과 같은 편 답글 적대 분위의 가운데값 차 (Falkenberg 외 2023) · 쟁점 값 가운데값 (윌콕슨) · 그레인저로 선후가 유의한 쟁점 수 (이항) |",
    "| 검정 | q (BH) | 모든 가설 × 주제 검정을 함께 보정한 p (Benjamini & Hochberg 1995) - 여러 번 검정해 우연히 맞는 것을 막음 |",
    "| 판정 | 지지 | 예측 방향으로 q < .05 |",
    "| 판정 | 반대 | 반대 방향으로 q < .05 |",
    "| 판정 | 판단 못 함 | 어느 쪽도 q < .05 아님 - '틀렸다' 가 아니라 '이 자료로는 가릴 수 없다' |",
    "| 판정 | 지표 필요 | 가설을 잴 측정 카드가 아직 없음 |", ""]


def main():
    VJ = json.load(open(f"{SPLIT}/validity.json", encoding="utf-8")); V = VJ["measures"]; GATE = VJ["gate"]
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    DS = {T: VA.load(T) for T in order}
    rows = []
    for t in THEORY:
        for h in t["hyps"]:
            cl = CLAIM[h["test"][0]]
            H = dict(theory=t["id"], tname=t["name"], by=t.get("by", "고전"), id=h["id"], says=h["says"], src=h["src"], derived=h.get("derived", False), test=list(h["test"]), claim=cl, topics={})
            for T in order:
                k = h["test"][0]
                if k == "need": H["topics"][T] = dict(verdict="지표 필요", level="-", label=h["test"][1]); continue
                r = t_assoc(T, DS[T], *h["test"][1:]) if k == "assoc" else t_sign(T, DS[T], *h["test"][1:]) if k == "sign" else t_lead(T, DS[T])
                tiers = {m: tier_for(V[m], T, cl) for m in used(h["test"])}; g = min(GRADE[x] for x in tiers.values())
                r["tiers"] = tiers; r["checks"] = {m: checks(V[m], T, GATE, cl) for m in tiers}; r["set"] = "개발" if T in DEV else "확인"; r["level"] = "결론" if g >= 2 else "탐색 (결론 아님)" if g == 1 else "판정 안 함 (측정 숨김)"
                H["topics"][T] = r
            if h["test"][0] == "need": H["topics"]["전체"] = dict(verdict="지표 필요", level="-", label=h["test"][1])
            else:
                r = pooled(DS, h["test"]); g = min(GRADE[tier_for(V[m], T, cl)] for m in used(h["test"]) for T in order)
                r["level"] = "결론" if g >= 2 else "탐색 (결론 아님)" if g == 1 else "판정 안 함 (측정 숨김)"; H["topics"]["전체"] = r
            rows.append(H)
    order = order + ["전체"]
    cells = [(i, T) for i, H in enumerate(rows) for T in order if H["topics"][T].get("p") is not None]
    qs = bh([rows[i]["topics"][T]["p"] for i, T in cells] + [rows[i]["topics"][T]["p_opp"] for i, T in cells]); n = len(cells)
    for j, (i, T) in enumerate(cells):
        r = rows[i]["topics"][T]; r["q"] = round(float(qs[j]), 4); r["q_opp"] = round(float(qs[n + j]), 4)
        r["verdict"] = "지지" if r["q"] < Q else "반대" if r["q_opp"] < Q else "판단 못 함"
    for H in rows:
        for T in order:
            r = H["topics"][T]
            if "verdict" not in r: r["verdict"] = "판단 못 함"; r.setdefault("label", r.get("note", "-"))
    out = dict(D="D63 가설 판정 (첫 판)", q=Q, np=NP, order=order, hyps=rows, gate=GATE, dev=DEV, claim_rule="D65: 견주기 = 측정 등급 · 수준 = 수준 주장용 등급 (신뢰도 · 시간 대신 부호 강건성)", names={m: V[m]["card"]["name"] for m in V}, note="'전체' = 주제 안 비교를 네 주제로 모음 - 주제별 결과를 본 뒤 더함 (주제 하나의 쟁점이 적어 힘이 약함)")
    json.dump(out, open(f"{SPLIT}/hypo.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)
    report(out); return out


def report(out):
    order = out["order"]
    L = ["# 가설 판정 (D63 첫 판)", "", "`python pipeline/hypo.py` 가 만든다 - 손으로 고치지 말 것. 이론 · 가설 = [theories.py](../pipeline/theories.py), 방법 = [hypo.py](../pipeline/hypo.py) 머리글, 근거 = [framework.md](framework.md).", "",
         "'전체' 열 = 네 주제의 주제 안 비교를 모음 (주제별 결과를 본 뒤 더함 - 주제 하나의 쟁점이 6 ~ 25 개라 힘이 약해서). ", "**개발용 주제** (D65): " + " · ".join(x for x in order if x in out["dev"]) + " - 판정 규칙 (D63 '전체' 열 · D64 · D65) 을 이 주제들의 결과를 본 뒤 다듬었으므로 탐색적 개발 결과다. 규칙은 D65 에서 고정, 새 주제는 규칙을 바꾸지 않고 한 번 돌리는 확인용.", "**주장의 꼴** (D65): 견주기 (쟁점끼리 - 신뢰도 필요) · 수준 (0 보다 큰가 - 신뢰도 대신 부호 강건성).", f"판정: 모든 검정에 BH, q < {out['q']} 이고 예측 방향 = **지지**, 반대 방향 = **반대**, 그 밖 = 판단 못 함. 결론 등급 = 쓴 측정의 등급 (D59) - 하나라도 탐색이면 '탐색 (결론 아님)', 숨김이면 '판정 안 함'.", "",
         "| 이론 | 가설 | 출처 | " + " | ".join(order) + " |", "|---|---|---|" + "---|" * len(order)]
    for H in out["hyps"]:
        cell = []
        for T in order:
            r = H["topics"][T]
            cell.append(f"**{r['verdict']}**" + (f" · {r['level']}" if r.get("level") not in (None, "-", "결론") else "") + f"<br>{r.get('label', '')}" + (f" · q {r['q']:.3f}" if r.get("q") is not None else ""))
        L.append(f"| {H['theory']} {H['tname']} | {H['id']} {H['says']}{' (우리가 끌어낸 가설)' if H['derived'] else ''} | {H['src']} | " + " | ".join(cell) + " |")
    L += ["", "## 가설마다 - 어떤 지표가 몇이라서 어떤 결론인가", "",
          "읽는 순서: ① 가설을 잴 측정 → ② 측정마다 검사 숫자가 기준을 넘나 (✔ / ✘) → 측정 등급 → ③ 측정 등급 가운데 가장 낮은 것 = 결론 등급 → ④ 검정 통계 · q → 판정. 맨 아래 '용어' 절.", ""]
    T0 = order[:-1]
    for H in out["hyps"]:
        L += [f"### {H['id']} {H['says']}", "", f"주장의 꼴 **{H['claim']}** · 이론 {H['theory']} {H['tname']} · 출처 {H['src']}" + (" · 원전이 직접 말하지 않아 우리가 끌어낸 가설" if H["derived"] else ""), ""]
        if H["test"][0] == "need":
            L += [f"**지표 필요** - {H['test'][1]}", ""]; continue
        ms = list(H["topics"][T0[0]]["tiers"])
        L += ["| 측정 · 검사 | 기준 | " + " | ".join(T0) + " |", "|---|---|" + "---|" * len(T0)]
        for m in ms:
            L.append(f"| **{out['names'][m]}** → {'수준 주장용 등급' if H['claim'] == '수준' else '측정 등급'} | | " + " | ".join(f"**{H['topics'][T]['tiers'][m]}**" for T in T0) + " |")
            for j, c in enumerate(H["topics"][T0[0]]["checks"][m]):
                L.append(f"| &nbsp;&nbsp;{c['k']} | {c['g']} | " + " | ".join((lambda x: f"{x['v']} {'✔' if x['ok'] else '✘'}")(H["topics"][T]["checks"][m][j]) for T in T0) + " |")
        L.append(("| **결론 등급** (가장 낮은 측정 등급) | 견주기만 이상 = 결론 | " if H["claim"] != "수준" else "| **결론 등급** (가장 낮은 수준 주장용 등급) | 견주기만 이상 = 결론 | ") + " | ".join(H["topics"][T]["level"] for T in T0) + " |")
        L.append(f"| **검정** | q < {out['q']} | " + " | ".join(f"{H['topics'][T].get('label', '')}" + (f" · q {H['topics'][T]['q']:.3f}" if H['topics'][T].get('q') is not None else "") for T in T0) + " |")
        L.append("| **판정** | | " + " | ".join(f"**{H['topics'][T]['verdict']}**" for T in T0) + " |")
        a = H["topics"]["전체"]
        L += ["", f"전체 (네 주제 모음): {a.get('label', '')}" + (f" · q {a['q']:.3f}" if a.get("q") is not None else "") + f" → **{a['verdict']}** · {a['level']}", ""]
    L += GLOSSARY
    open("docs/hypo_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    for H in out["hyps"]:
        print(H["id"], " | ".join(f"{T}: {H['topics'][T]['verdict']} ({H['topics'][T].get('level')}) {H['topics'][T].get('label', '')} q {H['topics'][T].get('q')}" for T in order))


if __name__ == "__main__":
    main()
