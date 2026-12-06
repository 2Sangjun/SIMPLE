# -*- coding: utf-8 -*-
"""
D89 논점 유지 (설계 docs/relevance.md, 결과 보기 전에 고정해 커밋 3797d83) -> {SPLIT}/relevance.json · docs/relevance_report.md   (요청 없음, LLM 없음)

댓글 관련도 = 제 기사 코사인이 기준 말뭉치 v2 기사 전부 (보통 뉴스 댓글은 제 기사 빼고) 와의 코사인보다 큰 몫 (bge).
보조 = 같은 주제 다른 D70 기사 가운데 같은 몫 (주제만). 기사 = 평균 (임베딩 댓글 10 이상) · 분포 곡선 21 점 · 순서 기울기.
판정 = 관련도 평균, 정치 섹션 뺀 기사 (D87), 같은 섹션 구성 보통 뉴스 (D82). 검사 = 10 · 20 · 40 자 미만 빼기.
python pipeline/relevance.py   (index_data.py · ref_sections.py · policy_split.py 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from contam import SUF, drop_c, drop_row   # D92 보정 검사 (CONTAM_EXCL=1)
import topics
from social_mbti import MINC, NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import tol, verdict
from interaction import is_pol, ok

SPLIT = AX.SPLIT; X21 = np.linspace(0, 1, 21); MINE = 10; SHORT = [10, 20, 40]
KEYS = ["m", "sl"] + [f"m{c}" for c in SHORT]


def art_vals(rel, L, sub=None):
    rel = np.asarray(rel, float); L = np.asarray(L); n = len(rel)
    if n < MINE: return None
    pos = (np.arange(n) + .5) / n; v = dict(m=float(rel.mean()), F=(rel[None, :] <= X21[:, None]).mean(1))
    pc = pos - pos.mean(); v["sl"] = float(pc.dot(rel - rel.mean()) / pc.dot(pc))
    v["bins"] = [float(rel[(pos >= a) & (pos < a + .1)].mean()) if ((pos >= a) & (pos < a + .1)).any() else np.nan for a in np.arange(0, 1, .1)]
    for c in SHORT: k = L >= c; v[f"m{c}"] = float(rel[k].mean()) if k.sum() >= MINE else np.nan
    if sub is not None: v["sub"] = float(np.mean(sub))
    return v


def ranks(C, own, R, drop=None):
    """C 댓글 (m×d, 단위) · own 제 기사 (d) · R 기준 기사 (K×d) → 관련도 (m)"""
    s = C @ R.T; o = C @ own
    if drop is not None: s[:, drop] = -9
    return ((s < o[:, None]).sum(1)) / (R.shape[0] - (1 if drop is not None else 0))


def ref_articles():
    za = np.load(f"{REF}/bge_article.npz", allow_pickle=True); keys = [str(k) for k in za["keys"]]; R = unit(np.asarray(za["emb"], "float32")); K = {k: j for j, k in enumerate(keys)}
    return R, K


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    CEN, sec = centroids(); R, RK = ref_articles()
    # 보통 뉴스
    body = {}
    for l in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if x.get("text"): body[x["u"]] = x["text"]
    zc = np.load(f"{REF}/bge_comment.npz", allow_pickle=True); EC = {str(k): v for k, v in zip(zc["keys"], zc["emb"])}; del zc
    RV = []; RU = []; nemb = [0, 0]
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = sorted([c for c in r.get("comments", []) if ok(c)], key=lambda c: c["date"]); j = RK.get(body.get(r["u"], ""))
        if len(cs) < MINC or j is None or not sec.get(r["u"]): continue
        ce = [c for c in cs if c["text"] in EC]; nemb[0] += len(cs); nemb[1] += len(ce)
        if len(ce) < MINE: continue
        C = unit(np.array([EC[c["text"]] for c in ce], "float32")); v = art_vals(ranks(C, R[j], R, drop=j), [len(c["text"]) for c in ce])
        if v: RV.append((sec[r["u"]], v)); RU.append(r["u"])
    print(f"기준 기사 {len(RV)} (댓글 임베딩 {nemb[1]}/{nemb[0]})")
    rg = np.random.default_rng([89, 0]); SS, SB, DL = {}, {}, {}
    for k in KEYS + ["F"]:
        SS[k], SB[k] = {}, {}
        for s in SEC:
            y = np.array([v[k] for z, v in RV if z == s]); y = y[np.isfinite(y).all(axis=-1) if y.ndim > 1 else np.isfinite(y)] if len(y) else y
            SS[k][s] = dict(n=int(len(y)), mean=y.mean(0) if len(y) else None)
            SB[k][s] = np.array([y[rg.integers(0, len(y), len(y))].mean(0) for _ in range(NB)]) if len(y) >= 3 else None
        if k != "F": DL[k] = float(np.std([SS[k][s]["mean"] for s in SEC if SS[k][s]["mean"] is not None], ddof=1))

    def against(k, Y, w, rt):
        okk = np.isfinite(Y).all(axis=-1) if Y.ndim > 1 else np.isfinite(Y); Y = Y[okk]; n = len(Y)
        TB = np.array([Y[rt.integers(0, n, n)].mean(0) for _ in range(NB)]); use = [s for s in SEC if w[s] > 0 and SB[k][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
        ref = sum(wi * SS[k][s]["mean"] for wi, s in zip(ws, use)); RB = sum(wi * SB[k][s] for wi, s in zip(ws, use)); D = TB - RB
        lo, hi = np.quantile(D, .025, axis=0), np.quantile(D, .975, axis=0)
        e = dict(n=n, topic=Y.mean(0), topic_ci=[np.quantile(TB, .025, axis=0), np.quantile(TB, .975, axis=0)], ref=ref, d=Y.mean(0) - ref, d_ci=[lo, hi])
        if k in DL: e["delta"] = DL[k]; e["verdict"] = verdict(float(lo), float(hi), DL[k])
        else: e["differ"] = [int(np.sign(a) if a * b > 0 and min(abs(a), abs(b)) > 1e-9 else 0) for a, b in zip(lo, hi)]
        return e

    def block(X, rt):
        lab = [x["sec"] for x in X if x["sec"]]; w = {s: lab.count(s) / max(len(lab), 1) for s in SEC}
        res = {k: against(k, np.array([x["v"][k] for x in X]), w, rt) for k in KEYS + ["F"]}
        sb = np.array([x["v"]["sub"] for x in X]); B = [sb[rt.integers(0, len(sb), len(sb))].mean() for _ in range(NB)]
        res["sub"] = dict(topic=float(sb.mean()), ci=[float(np.quantile(B, .025)), float(np.quantile(B, .975))])
        res["bins"] = np.nanmean([x["v"]["bins"] for x in X], 0)
        vs = [res["m"]["verdict"]] + [res[f"m{c}"]["verdict"] for c in SHORT]
        return dict(n=len(X), mix=w, res=res, tag="길이와 무관" if len(set(vs)) == 1 else "짧은 댓글에 민감")

    TOP = {}
    for T in order:
        d = topics.load()[T]["d"]; A = AX.J(T, "base")["articles"]; XI = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8"))
        want = {(x.get("u") or A[x["i"]].get("u")): x["i"] for x in XI}; E = topic_emb(T)
        z = np.load(f"{d}/bge_comment_full.npz", allow_pickle=True); EK = {str(k): v for k, v in zip(z["keys"], z["emb"])}; del z
        TU = [u for u in want if u in E]; TA = unit(np.array([E[u] for u in TU], "float32")); TJ = {u: j for j, u in enumerate(TU)}
        X = []
        for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
            x = json.loads(l); u = x.get("u")
            if u not in want or u not in TJ or "comments" not in x: continue
            cs = sorted([c for c in x["comments"] if ok(c)], key=lambda c: c["date"])
            if len(cs) < MINC: continue
            ce = [c for c in cs if c["text"] in EK]
            if len(ce) < MINE: continue
            C = unit(np.array([EK[c["text"]] for c in ce], "float32")); a = TA[TJ[u]]
            v = art_vals(ranks(C, a, R), [len(c["text"]) for c in ce], sub=ranks(C, a, TA, drop=TJ[u]))
            es = SEC[int(np.argmax(CEN @ a))]
            if v: X.append(dict(i=want[u], sec=es, pol=is_pol(u, es), v=v))
        rt = np.random.default_rng([89, zlib.crc32(T.encode())]); oth = [x for x in X if x["pol"] is False]; pol = [x for x in X if x["pol"]]
        o = dict(all=block(X, rt), oth=block(oth, rt) if len(oth) >= 5 else None, pol=block(pol, rt) if len(pol) >= 5 else None)
        o["judge"] = "oth" if o["oth"] else "all"; TOP[T] = o
        o["arts"] = [dict(i=x["i"], pol=x["pol"], m=round(x["v"]["m"], 4)) for x in X]   # 11/25 화면 '기사 하나하나' (판정에 안 씀)
        J = o[o["judge"]]; r = J["res"]
        print(f"{T}: 기사 {len(X)} (판정 {J['n']}) | 관련도 {r['m']['topic']:.3f} vs {r['m']['ref']:.3f} {r['m']['verdict']} · 기울기 {r['sl']['topic']:+.3f} vs {r['sl']['ref']:+.3f} {r['sl']['verdict']} · 주제 안 기사 관련도 {r['sub']['topic']:.3f} | 짧은 댓글 빼기 " + " · ".join(r[f"m{c}"]["verdict"] for c in SHORT) + f" → {J['tag']}")
    out = dict(ref_arts=[dict(u=u, sec=z, m=round(float(v["m"]), 4)) for u, (z, v) in zip(RU, RV)],   # 11/25 D98 (판정에 안 씀)
               D="D89", x=X21, short=SHORT, n_ref=len(RV), n_ref_art=int(R.shape[0]), ref_sec={k: {s: dict(n=SS[k][s]["n"], mean=SS[k][s]["mean"]) for s in SEC} for k in KEYS}, delta=DL, topic=TOP, order=order)
    json.dump(clean(tol(out)), open(f"{SPLIT}/relevance{SUF}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    report(out, order)


def report(o, order):
    g = lambda v: f"{v:.3f}"
    L = ["# D89 논점 유지 - 결과", "", f"`python pipeline/relevance.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [relevance.md](relevance.md) (결과 보기 전에 고정, 커밋 3797d83). 기준 기사 묶음 {o['n_ref_art']} · 보통 뉴스 기사 {o['n_ref']}. 네 주제 = 개발용 (D65).", "",
         "관련도 = 제 기사가 기준 기사들보다 가까운 몫 (1 = 제 기사가 가장 가까움, .5 = 아무 기사와 같음).", "",
         "## 판정 - 정치 섹션 뺀 기사 (D87), 같은 섹션 구성 보통 뉴스 (D82)", "",
         "| 주제 | 판정 기사 | 관련도 주제 · 보통 뉴스 | 차이 [95%] | 판정 | 처음 → 끝 기울기 주제 · 보통 뉴스 | 판정 | 짧은 댓글 빼기 (10 · 20 · 40 자) | 주제 안 기사 관련도 [95%] |", "|---|---|---|---|---|---|---|---|---|"]
    for T in order:
        J = o["topic"][T][o["topic"][T]["judge"]]; r = J["res"]; m = r["m"]; s = r["sl"]
        L.append(f"| {T} | {J['n']} ({'그 밖' if o['topic'][T]['judge'] == 'oth' else '모두'}) | {g(m['topic'])} · {g(m['ref'])} | {m['d']:+.3f} [{m['d_ci'][0]:+.3f}, {m['d_ci'][1]:+.3f}] | **{m['verdict']}** | {s['topic']:+.3f} · {s['ref']:+.3f} | **{s['verdict']}** | {' · '.join(r[f'm{c}']['verdict'] for c in o['short'])} → {J['tag']} | {g(r['sub']['topic'])} [{g(r['sub']['ci'][0])}, {g(r['sub']['ci'][1])}] |")
    L += ["", "## 분포 - 관련도 ≤ x 인 댓글 몫 (판정 기사, 주제 · 보통 뉴스)", "", "| 주제 | x = .5 | x = .8 | x = .9 | x = .95 |", "|---|---|---|---|---|"]
    for T in order:
        F = o["topic"][T][o["topic"][T]["judge"]]["res"]["F"]; ix = {".5": 10, ".8": 16, ".9": 18, ".95": 19}
        L.append(f"| {T} | " + " | ".join(f"{g(F['topic'][j])} · {g(F['ref'][j])}" for j in ix.values()) + " |")
    L += ["", "## 순서 곡선 - 달린 순서 10 칸 관련도 평균 (판정 기사)", ""]
    for T in order:
        b = o["topic"][T][o["topic"][T]["judge"]]["res"]["bins"]; L.append(f"- {T}: " + " ".join(g(v) for v in b))
    L += ["", "## 모든 기사 · 정치 기사만 (보고만)", "", "| 주제 | 무리 | 기사 | 관련도 · 보통 뉴스 | 판정 | 기울기 |", "|---|---|---|---|---|---|"]
    for T in order:
        for nm in ("all", "pol"):
            J = o["topic"][T].get(nm)
            if J: r = J["res"]; L.append(f"| {T} | {'모두' if nm == 'all' else '정치'} | {J['n']} | {g(r['m']['topic'])} · {g(r['m']['ref'])} | {r['m']['verdict']} | {r['sl']['topic']:+.3f} |")
    open(f"docs/relevance_report{SUF}.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
