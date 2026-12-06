# -*- coding: utf-8 -*-
"""
D106 네 관점 시간 해상도 · 위아래 사례 (설계 docs/pipeline_gates.md D106, 결과 전 커밋 df472d1)
-> {SPLIT}/multiview_resolution.json · docs/multiview_resolution_report.md   (요청 없음, LLM 없음)

대표: 참여도 = 기사 log(1 + 댓글) 평균 · 갈등 = 비공감 몫 · 파급력 = R̄ × 흩어짐 · 복잡도 = 1 − 실루엣
창 W ∈ {12, 24, 48} · 간격 W/4 · 기사 5 이상 · 창마다 기사 다시 뽑기 100 → R_t · 시간 층 (D66). 해상도 = 기준을 처음 넘는 가장 작은 W.
python pipeline/multiview_resolution.py
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from measures import GATE
from ref_sections import topic_emb
from social_mbti import clean
from multiview_raw import rows, ok
from multiview_spread_tangle import disperse, silhouette

SPLIT = AX.SPLIT; WS = [12, 24, 48]; MINA = 5; NB = 100
D107 = "--d107" in sys.argv
PERS = ["갈등 (한 표)", "파급력", "복잡도 (이어짐)"] if D107 else ["참여도", "갈등", "파급력", "복잡도"]
KNN = 10


def value(P, idx, D):
    if P == "참여도": return float(np.mean(D["logc"][idx]))
    if P == "갈등":
        L, Dd = D["L"][idx].sum(), D["Dk"][idx].sum(); return float(Dd / (L + Dd)) if L + Dd > 0 else None
    if P == "파급력":
        ds = disperse(D["X"][idx], D["R"][idx]); return None if ds is None else float(D["R"][idx].mean() * ds)
    if P == "복잡도":
        if len(np.unique(D["g"][idx])) < 2: return None
        s = silhouette(D["X"][idx], D["g"][idx]); return None if s is None else 1 - s
    if P == "갈등 (한 표)":   # D107: 반응 1 이상 댓글 중 비공감 > 공감 몫
        n = D["nv"][idx].sum(); return float(D["nneg"][idx].sum() / n) if n > 0 else None
    if P == "복잡도 (이어짐)":   # D107: Σ p_i p_j d_ij x_ij ÷ Σ p_i p_j
        g = D["g"][idx]; labs, cnt = np.unique(g, return_counts=True)
        if len(labs) < 2: return None
        X = D["X"][idx]; S = X @ X.T; np.fill_diagonal(S, -np.inf); k = min(KNN, len(idx) - 1)
        nb = np.argsort(-S, axis=1)[:, :k]; li = {l: i for i, l in enumerate(labs)}; G = np.array([li[x] for x in g])
        E = np.zeros((len(labs), len(labs)))
        for a in range(len(idx)):
            for b in nb[a]: E[G[a], G[b]] += 1
        E = E + E.T; tot = E.sum(); p = cnt / cnt.sum(); num = den = 0.0
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                x = (E[i, j] / tot) / (2 * p[i] * p[j]) if tot else 0.0
                d = 1 - float(D["C"][labs[i]] @ D["C"][labs[j]]); w = p[i] * p[j]; num += w * d * x; den += w
        return float(num / den) if den else None


def complex_parts(idx, D):
    """D125 복잡도 세 성분 (고름 · 다름 · 이어짐) - D107 식을 풀어 쓴 것. 쌍 가중 w = p_i p_j.
    고름 = 1 - Σ p_i² (쟁점이 기사를 고르게 나눠 가짐, Gini-Simpson) · 다름 = Σ w d ÷ Σ w · 이어짐 = Σ w x ÷ Σ w (x = 이웃 그물 이음 ÷ 무작위 기대).
    쟁점이 하나뿐이면 쌍이 없어 셋 다 0 (D124 와 같은 까닭). 복잡도 = Σ w d x ÷ Σ w 는 다름 · 이어짐의 곱의 가중 평균이라 세 값의 곱과 정확히 같지는 않음."""
    g = D["g"][idx]; labs, cnt = np.unique(g, return_counts=True); p = cnt / cnt.sum()
    if len(labs) < 2: return (0.0, 0.0, 0.0)
    X = D["X"][idx]; S = X @ X.T; np.fill_diagonal(S, -np.inf); k = min(KNN, len(idx) - 1)
    nb = np.argsort(-S, axis=1)[:, :k]; li = {l: i for i, l in enumerate(labs)}; G = np.array([li[x] for x in g])
    E = np.zeros((len(labs), len(labs)))
    for a in range(len(idx)):
        for b in nb[a]: E[G[a], G[b]] += 1
    E = E + E.T; tot = E.sum(); sd = sx = den = 0.0
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            x = (E[i, j] / tot) / (2 * p[i] * p[j]) if tot else 0.0
            d = 1 - float(D["C"][labs[i]] @ D["C"][labs[j]]); w = p[i] * p[j]; sd += w * d; sx += w * x; den += w
    return (float(1 - (p ** 2).sum()), float(sd / den), float(sx / den)) if den else None


TREE_DEPTH = 2   # D133: 쟁점 = D19 트리를 깊이 2 에서 자른 가지 (잎은 같은 사건을 잘게 쪼갬, D132). None 이면 잎 그대로


def cut_tree(B, g, X, C):
    if TREE_DEPTH is None: return g, C
    t = B["issues"]["tree"]; N = {n["id"]: n for n in t["nodes"]}
    def anc(i):
        while N[i]["depth"] > TREE_DEPTH: i = N[i]["parent"]
        return i
    m = {k: anc(i) for k, i in enumerate(t["top"])}; ids = sorted(set(m.values())); new = {i: k for k, i in enumerate(ids)}
    g2 = np.array([new[m[int(x)]] for x in g]); C2 = np.zeros((len(ids), X.shape[1]), "float32")
    for k in range(len(ids)):
        if (g2 == k).any(): c = X[g2 == k].mean(0); C2[k] = c / np.linalg.norm(c)
    return g2, C2


def load(T):
    v = topics.load()[T]; B = AX.J(T, "base"); A = B["articles"]; E = topic_emb(T)
    A = [a for a in A if int(a.get("g", -1)) >= 0 and np.isfinite(float(a["R"])) and a["u"] in E]
    U = {a["u"]: i for i, a in enumerate(A)}; n = len(A)
    L = np.zeros(n); Dk = np.zeros(n); nc = np.zeros(n); nv = np.zeros(n); nneg = np.zeros(n); top = [[] for _ in range(n)]
    for x in rows(f"{v['d']}/full_comments.jsonl"):
        i = U.get(x.get("u"))
        if i is None: continue
        for c in x.get("comments", []):
            if (c.get("level") or 1) not in (1, "1") or not ok(c): continue
            l, d = int(c.get("likes") or 0), int(c.get("dislikes") or 0); L[i] += l; Dk[i] += d; nc[i] += 1; nv[i] += (l + d >= 1); nneg[i] += (d > l)
            if l + d >= 10: top[i].append((d / (l + d), l + d, " ".join(c["text"].split())[:90]))
    X = np.array([E[a["u"]] for a in A], "float32"); X /= np.linalg.norm(X, axis=1, keepdims=True)
    g = np.array([int(a["g"]) for a in A]); k = int(B["issues"]["k"]); C = np.zeros((k, X.shape[1]), "float32")
    for i in range(k):
        if (g == i).any(): m = X[g == i].mean(0); C[i] = m / np.linalg.norm(m)
    g, C = cut_tree(B, g, X, C)
    return dict(A=A, h=np.array([float(a["h"]) for a in A]), R=np.array([float(a["R"]) for a in A]), g=g,
                X=X, L=L, Dk=Dk, logc=np.log1p(nc), nc=nc, top=top, nv=nv, nneg=nneg, C=C)


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; DATA = {T: load(T) for T in order}
    out = dict(rule="D106", gate=dict(rel=GATE["rel"], strata=GATE["strata"]), res={}, cases={})
    for P in PERS:
        out["res"][P] = {}
        for W in WS:
            half, step = W / 2, W / 4; se2, var, per = [], [], {}
            for T in order:
                D = DATA[T]; rg = np.random.default_rng([106, W, zlib.crc32((P + T).encode())]); vals = []
                for c in np.arange(0, D["h"].max() + step, step):
                    idx = np.where(np.abs(D["h"] - c) <= half)[0]
                    if len(idx) < MINA: continue
                    v = value(P, idx, D)
                    if v is None: continue
                    bs = [value(P, rg.choice(idx, len(idx)), D) for _ in range(NB)]; bs = [b for b in bs if b is not None]
                    if len(bs) < NB // 2: continue
                    vals.append(dict(t=float(c), v=v, se=float(np.std(bs, ddof=1)), idx=idx.tolist()))
                if len(vals) >= 3:
                    se2.append(np.mean([x["se"] ** 2 for x in vals])); var.append(np.var([x["v"] for x in vals], ddof=1))
                per[T] = vals
            if W == 24: out.setdefault("win24", {})[P] = {T: [(x["t"], x["v"]) for x in vs] for T, vs in per.items()}
            Rt = float(1 - np.mean(se2) / np.mean(var)) if var else None; G = np.sqrt(max(Rt, 0) / (1 - Rt)) if Rt is not None and Rt < 1 else None
            st = None if G is None else float((4 * G + 1) / 3)
            out["res"][P][W] = dict(Rt=Rt, strata=st, n_win=int(sum(len(v) for v in per.values())), passed=bool(Rt is not None and Rt >= GATE["rel"] and st is not None and st >= GATE["strata"]))
            print(f"{P} W {W}: R_t {"-" if Rt is None else round(Rt, 2)} · 층 {st if st is None else round(st, 2)} · 창 {out['res'][P][W]['n_win']}", flush=True)
            if W == 24:   # 위아래 사례
                cs = {}
                for T, vals in per.items():
                    if not vals: continue
                    D = DATA[T]; t0 = AX.J(T, "base")["issue"]["t0"]
                    def case(x):
                        ii = sorted(x["idx"], key=lambda i: -D["nc"][i])[:3]
                        o = dict(t=x["t"], v=x["v"], se=x["se"], titles=[D["A"][i]["ti"] for i in ii])
                        if P.startswith("갈등"):
                            cm = sorted([c for i in x["idx"] for c in D["top"][i]], key=lambda c: (-c[0], -c[1]))[:2]; o["comments"] = [f"비공감 {c[0]:.0%} (반응 {c[1]}) {c[2]}" for c in cm]
                        return o
                    hi, lo = max(vals, key=lambda x: x["v"]), min(vals, key=lambda x: x["v"])
                    cs[T] = dict(t0=t0, hi=case(hi), lo=case(lo))
                out["cases"][P] = cs
        ok_w = [W for W in WS if out["res"][P][W]["passed"]]; out["res"][P]["resolution"] = ok_w[0] if ok_w else None
    if D107:   # 창 순위로 파급력 ↔ 복잡도 (이어짐)
        from scipy.stats import spearmanr
        a, b = out["win24"]["파급력"], out["win24"]["복잡도 (이어짐)"]; xs, ys = [], []
        for T in order:
            da = dict(a.get(T, [])); db = dict(b.get(T, [])); ts = [t for t in da if t in db]
            if len(ts) > 2:
                from scipy.stats import rankdata
                xs += list(rankdata([da[t] for t in ts]) / len(ts)); ys += list(rankdata([db[t] for t in ts]) / len(ts))
        out["rho_spread_complex"] = float(spearmanr(xs, ys).statistic); out["rho_n"] = len(xs); print("파급력 ↔ 복잡도 (이어짐) 창 ρ", round(out["rho_spread_complex"], 2))
    out.pop("win24", None)
    sfx = "_d107" if D107 else ""
    import text_basis                     # D149: 글 기준 (본문 / 제목 / 섞임) 과 제목 기반 표시를 결과에 싣는다
    out["text_basis"] = {T: dict(text_basis.of(T), labels=text_basis.labels(T)) for T in order}
    json.dump(clean(out), open(f"{SPLIT}/multiview_resolution{sfx}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(out, order, sfx)


def report(out, order, sfx=""):
    hd = ("# D107 갈등 (한 표) · 복잡도 (이어짐) - 시간 해상도와 위아래 사례", "`python pipeline/multiview_resolution.py --d107` 가 만든다 - 손으로 고치지 말 것. 규칙 = [pipeline_gates.md](pipeline_gates.md) D107 (결과 전 커밋 1dd8a77), 틀은 D106.") if sfx else          ("# D106 네 관점 - 시간 해상도와 위아래 사례", "`python pipeline/multiview_resolution.py` 가 만든다 - 손으로 고치지 말 것. 규칙 = [pipeline_gates.md](pipeline_gates.md) D106 (결과 전 커밋 df472d1).")
    L = [hd[0], "", hd[1], ""] + ([f"창 순위 (24 시간, 주제 안) 파급력 ↔ 복잡도 (이어짐) ρ = {out['rho_spread_complex']:+.2f} (창 {out['rho_n']}, 변별 문턱 .70)", ""] if sfx else []) + [
         f"통과 = 시간 신뢰도 R_t ≥ {out['gate']['rel']} · 시간 층 ≥ {out['gate']['strata']} (창 기사 다시 뽑기 {NB} 번). 해상도 = 통과하는 가장 작은 창.", "",
         "| 관점 | 12 시간 R_t · 층 | 24 시간 | 48 시간 | **해상도** |", "|---|---|---|---|---|"]
    f = lambda r: f"{r['Rt']:.2f} · {r['strata']:.1f}{' ✓' if r['passed'] else ''}" if r["Rt"] is not None and r["strata"] is not None else "-"
    for P, r in out["res"].items():
        L.append(f"| {P} | {f(r[12])} | {f(r[24])} | {f(r[48])} | **{str(r['resolution']) + ' 시간' if r['resolution'] else '시간 변화 못 읽음 (기간 값만)'}** |")
    L += ["", "## 위아래 사례 (24 시간 창, 주제마다 대표 값 가장 높은 창 · 낮은 창) - 이름과 맞나 읽기", ""]
    for P, cs in out["cases"].items():
        L += [f"### {P}", ""]
        for T in order:
            if T not in cs: continue
            c = cs[T]
            for k, nm in (("hi", "높음"), ("lo", "낮음")):
                x = c[k]; L.append(f"- **{T} {nm}** (시작 +{x['t'] / 24:.1f} 일, 값 {x['v']:.3f} ± {x['se']:.3f}): " + " / ".join(x["titles"]))
                for cm in x.get("comments", []): L.append(f"    - {cm}")
        L.append("")
    open(f"docs/multiview_resolution{sfx}_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
