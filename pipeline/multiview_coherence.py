# -*- coding: utf-8 -*-
"""
D102 Multi-View 관점마다 대표 줄 (설계 docs/pipeline_gates.md D102, 결과 전 커밋 dee9c9e)
-> {SPLIT}/multiview_coherence.json · docs/multiview_coherence_report.md   (요청 없음, LLM 없음)

관점 안 하위 지표를 주제 안 순위로 바꿔 모은 뒤 표준화 α. α ≥ .70 → 대표 줄 = 순위 평균, 아니면 미리 정한 대표 지표.
  참여도 · 갈등 = 기사 단위 (D70 기사, 댓글 30 이상) · 파급력 · 복잡도 = 시간 창 (6 시간마다 ±12 시간, 창 기사 5 이상)
python pipeline/multiview_coherence.py
"""
import json, os, sys, zlib
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import rankdata, spearmanr
import axes as AX
import topics
from measures import GATE
from social_mbti import clean
from multiview_raw import rows, ok, TMP

SPLIT = AX.SPLIT; MINC = 30; STEP, HALF, MINA = 6, 12, 5; NB = 200; MIXN = 5
PERS = {"참여도": dict(unit="기사", items=["log_com", "persist", "replied", "conc"], rep="log_com"),
        "갈등": dict(unit="기사", items=["dislike", "mixed"], rep="dislike"),
        "확산": dict(unit="창", items=["kw_dist", "press_simpson"], rep="kw_dist"),          # D103 - 파급력을 둘로
        "분화": dict(unit="창", items=["issue_ent", "issue_ent_com"], rep="issue_ent"),
        "복잡도": dict(unit="창", items=["eff_issues", "overlap", "rao"], rep="rao")}           # D103 - 대표 중첩 → Rao-Stirling
NAME = {"log_com": "댓글 수 (log)", "persist": "지속성", "replied": "답글 이어짐", "conc": "집중도 (위 10% 계정)", "dislike": "비공감 몫", "mixed": "반응 엇갈림",
        "issue_ent": "쟁점 몫 엔트로피 (기사)", "issue_ent_com": "쟁점 몫 엔트로피 (댓글)", "press_simpson": "언론사 다양성", "kw_dist": "키워드 거리", "eff_issues": "유효 쟁점 수", "overlap": "문제 중첩 몫", "rao": "Rao-Stirling"}


def alpha(M):
    """표준화 α - 열 = 항목, 행 = 단위 (결측 없는 행)"""
    k = M.shape[1]
    if k < 2 or len(M) < 10: return None
    R = np.corrcoef(M, rowvar=False); rbar = (R.sum() - k) / (k * (k - 1))
    return float(k * rbar / (1 + (k - 1) * rbar))


def article_rows(T):
    v = topics.load()[T]; A = AX.J(T, "base")["articles"]; U = {a["u"]: a for a in A}
    byu = {x["u"]: [c for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)] for x in rows(f"{v['d']}/full_comments.jsonl") if x.get("u") in U}
    acc_arts = defaultdict(set)
    for u, cs in byu.items():
        for c in cs:
            if c.get("author_masked_id"): acc_arts[c["author_masked_id"]].add(u)
    out = []
    for u, cs in byu.items():
        if len(cs) < MINC: continue
        ids = [c.get("author_masked_id") for c in cs if c.get("author_masked_id")]; cnt = Counter(ids); n = len(cnt)
        v_ = np.sort(np.array(list(cnt.values())))[::-1]; k = max(int(np.ceil(n * TMP["top"])), 1)
        L = np.array([int(c.get("likes") or 0) for c in cs]); D = np.array([int(c.get("dislikes") or 0) for c in cs]); S = L + D; m = S >= TMP["mix_min"]
        f = D[m] / S[m]
        out.append(dict(u=u, h=float(U[u]["h"]), log_com=float(np.log(len(cs))), persist=float(np.mean([len(acc_arts[a]) >= 2 for a in cnt])) if n else np.nan,
                        replied=float(np.mean([int(c.get("reply_count") or 0) >= 1 for c in cs])), conc=float(v_[:k].sum() / v_.sum()) if n else np.nan,
                        dislike=float(D.sum() / max(S.sum(), 1)), mixed=float(np.mean((f >= TMP["mix_lo"]) & (f <= TMP["mix_hi"]))) if m.sum() >= MIXN else np.nan))
    return out


def window_rows(T):
    B = AX.J(T, "base"); A = B["articles"]; k = int(B["issues"]["k"]); S = np.array(B["issues"]["sim"], float)
    rc = np.array([float(a.get("rc") or 0) for a in A]); h = np.array([float(a["h"]) for a in A]); g = np.array([int(a.get("g", -1)) for a in A]); R = np.array([float(a["R"]) for a in A])
    gs = [sorted(a["gs"], reverse=True) if a.get("gs") and len(a["gs"]) >= 2 else None for a in A]
    out = []
    for c in np.arange(0, h.max() + STEP, STEP):
        w = np.abs(h - c) <= HALF
        if w.sum() < MINA: continue
        p = np.bincount(g[w & (g >= 0)], minlength=k).astype(float); p = p / p.sum() if p.sum() else p; nz = p[p > 0]
        H = float(-(nz * np.log(nz)).sum()); pr = np.array(list(Counter(A[i]["s"] for i in np.where(w)[0]).values()), float); pr /= pr.sum()
        q = np.bincount(g[w & (g >= 0)], weights=rc[w & (g >= 0)], minlength=k); q = q / q.sum() if q.sum() else q; qz = q[q > 0]
        Hc = float(-(qz * np.log(qz)).sum()) / np.log(k) if k > 1 and q.sum() else np.nan
        ov = [s[0] - s[1] < TMP["overlap"] for s, ww in zip(gs, w) if ww and s]
        out.append(dict(t=float(c), day=int(c // 24), n=int(w.sum()), issue_ent=H / np.log(k) if k > 1 else 0.0, issue_ent_com=Hc, press_simpson=float(1 - (pr ** 2).sum()),
                        kw_dist=float(np.nanmean(R[w])), eff_issues=float(np.exp(H)), overlap=float(np.mean(ov)) if len(ov) >= MINA else np.nan,
                        rao=float(p @ (1 - S) @ p)))
    return out


def within_rank(rows_by_T, keys):
    """주제 안 순위 (0 ~ 1, 결측은 그대로) 로 바꿔 모음"""
    out = []
    for T, rs in rows_by_T.items():
        for key in keys:
            x = np.array([r[key] for r in rs], float); f = np.isfinite(x); rk = np.full(len(x), np.nan)
            if f.sum() > 1: rk[f] = (rankdata(x[f]) - 1) / (f.sum() - 1)
            for r, v in zip(rs, rk): r["r_" + key] = v
        out += [dict(r, T=T) for r in rs]
    return out


def boot_alpha(R, keys, grp, seed):
    M = np.array([[r["r_" + k] for k in keys] for r in R], float); f = np.isfinite(M).all(1); M = M[f]; G = np.array([grp(r) for r in R])[f]
    a = alpha(M); rg = np.random.default_rng(seed); ug = np.unique(G); idx = {u: np.where(G == u)[0] for u in ug}; B = []
    for _ in range(NB):
        pick = np.concatenate([idx[u] for u in rg.choice(ug, len(ug))]); b = alpha(M[pick])
        if b is not None: B.append(b)
    return a, ([float(np.quantile(B, .025)), float(np.quantile(B, .975))] if B else None), int(len(M)), M


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    ART = {T: article_rows(T) for T in order}; WIN = {T: window_rows(T) for T in order}
    out = dict(rule="D102", gate=GATE["rel"], pers={}, n_art={T: len(v) for T, v in ART.items()}, n_win={T: len(v) for T, v in WIN.items()})
    for P, cfg in PERS.items():
        keys = cfg["items"]
        if cfg["unit"] == "기사": R = within_rank(ART, keys); grp = lambda r: (r["T"], r["u"])
        else: R = within_rank(WIN, keys); grp = lambda r: (r["T"], r["day"])
        a, ci, n, M = boot_alpha(R, keys, grp, zlib.crc32(P.encode()))
        rho = spearmanr(M).statistic if len(keys) > 2 else np.array([[1, spearmanr(M[:, 0], M[:, 1]).statistic], [spearmanr(M[:, 0], M[:, 1]).statistic, 1]])
        rest = {k: float(np.corrcoef(M[:, i], np.delete(M, i, 1).mean(1))[0, 1]) for i, k in enumerate(keys)}
        avg = a is not None and a >= GATE["rel"]
        out["pers"][P] = dict(unit=cfg["unit"], items=keys, n=n, alpha=a, alpha_ci=ci, rho=np.asarray(rho).round(3).tolist(), item_rest=rest,
                              decision="평균" if avg else "대표 지표", rep=None if avg else cfg["rep"])
        print(f"{P} ({cfg['unit']} {n}): α {a:.2f} {ci} → {'평균' if avg else '대표 = ' + NAME[cfg['rep']]} · 항목-나머지 " + " · ".join(f"{NAME[k]} {v:.2f}" for k, v in rest.items()))
    # 변별: 관점 대표끼리 (창 단위 - 기사 대표는 창 안 기사 평균)
    reps = {}
    for T in order:
        arts = ART[T]; ah = np.array([r["h"] for r in arts])
        for w in WIN[T]:
            sel = np.abs(ah - w["t"]) <= HALF
            if sel.sum() < MINA: continue
            row = {}
            for P, cfg in PERS.items():
                key = cfg["rep"]
                row[P + "|rep"] = float(np.nanmean([r[key] for r, s in zip(arts, sel) if s])) if cfg["unit"] == "기사" else w[key]
            reps.setdefault(T, []).append(row)
    names = list(PERS); Rr = within_rank(reps, [p + "|rep" for p in names])
    Mx = np.array([[r["r_" + p + "|rep"] for p in names] for r in Rr], float); Mx = Mx[np.isfinite(Mx).all(1)]
    D = spearmanr(Mx).statistic
    out["discr"] = dict(names=names, n=int(len(Mx)), rho=np.asarray(D).round(3).tolist(), note="관점마다 미리 정한 대표 지표끼리 (창 단위, 주제 안 순위)")
    print("변별 (대표끼리, 창", len(Mx), "):\n", np.asarray(D).round(2))
    json.dump(clean(out), open(f"{SPLIT}/multiview_coherence.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(out)


def report(out):
    L = ["# D102 · D103 관점마다 대표 줄 - 하위 지표가 같이 움직이나", "", "`python pipeline/multiview_coherence.py` 가 만든다 - 손으로 고치지 말 것. 규칙 = [pipeline_gates.md](pipeline_gates.md) D102 (결과 전 커밋 dee9c9e). 하위 지표 식은 초벌 (multiview_raw).", "",
         f"판정: 주제 안 순위의 표준화 α ≥ {out['gate']} → 대표 줄 = 순위 평균, 아니면 미리 정한 대표 지표. 단위 수 - 기사 {out['n_art']} · 창 {out['n_win']}", "",
         "| 관점 | 단위 | n | α | 95% 구간 | 판정 | 대표 줄 | 항목-나머지 상관 (< .30 ⚠) |", "|---|---|---|---|---|---|---|---|"]
    for P, o in out["pers"].items():
        ci = "-" if not o["alpha_ci"] else f"[{o['alpha_ci'][0]:.2f}, {o['alpha_ci'][1]:.2f}]"
        L.append(f"| {P} | {o['unit']} | {o['n']:,} | {o['alpha']:.2f} | {ci} | {o['decision']} | {'순위 평균' if o['decision'] == '평균' else NAME[o['rep']]} | "
                 + " · ".join(f"{NAME[k]} {v:.2f}{' ⚠' if v < .30 else ''}" for k, v in o["item_rest"].items()) + " |")
    L += ["", "## 하위 지표끼리 스피어만 상관 (주제 안 순위)", ""]
    for P, o in out["pers"].items():
        ks = o["items"]; L += [f"**{P}**", "", "| | " + " | ".join(NAME[k] for k in ks) + " |", "|---|" + "---|" * len(ks)]
        for i, k in enumerate(ks): L.append(f"| {NAME[k]} | " + " | ".join(f"{o['rho'][i][j]:+.2f}" for j in range(len(ks))) + " |")
        L.append("")
    d = out["discr"]; L += ["## 변별 - 관점 대표 지표끼리 (창 단위, |ρ| > .70 이면 ⚠ 같은 것을 잴 수 있음)", "", "| | " + " | ".join(d["names"]) + " |", "|---|" + "---|" * len(d["names"])]
    for i, a in enumerate(d["names"]): L.append(f"| {a} | " + " | ".join(f"{d['rho'][i][j]:+.2f}{' ⚠' if i != j and abs(d['rho'][i][j]) > .70 else ''}" for j in range(len(d["names"]))) + " |")
    L += ["", f"창 {d['n']} 개 · 창이 겹쳐 (12 시간) 이웃 창이 닮음 - 창 상관은 위로 기울 수 있음 · 공격성은 D101 결과 뒤 갈등에 덧붙임 · 지방선거는 gs 가 없어 문제 중첩이 빠짐 (복잡도 α 는 세 주제)"]
    open("docs/multiview_coherence_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
