# -*- coding: utf-8 -*-
"""
D86 보이는 여론의 두 측면 - 결집 · 누적 이익 (설계 docs/voices.md, 결과 보기 전에 고정해 커밋 b86b7be) -> {SPLIT}/voices.json · docs/voices_report.md   (요청 없음, LLM 없음)

기사 = D70 기사 (댓글 30 이상, 공감 합 > 0). 공감 = 수집 때 공감 수.
  결집: 로렌츠 곡선 L(x) (공감 많은 순, 21 점) · 지니 (판정) · 상위 10 % 몫
  누적 이익: 순서 곡선 S(x) (달린 순서, 21 점) · 공감 평균 위치 (판정) · S(.1) · S(.5) · 노출 기준 (기대 공감 ∝ n − 1 − j)
  주제 = 기사 같은 무게 평균 · 다시 뽑기 200. 보통 뉴스 = 같은 섹션 구성 (D82 함수 그대로).
python pipeline/voices.py   (index_data.py · ref_sections.py 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from contam import SUF, drop_c, drop_row   # D92 보정 검사 (CONTAM_EXCL=1)
from social_mbti import MINC, NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import tol, verdict

SPLIT = AX.SPLIT
X21 = np.linspace(0, 1, 21)
PTS = ["gini", "top10", "wp", "s10", "s50"]          # 판정 값 = gini (결집) · wp (누적 이익)
NAME = {"gini": "지니", "top10": "상위 10 % 몫", "wp": "공감 평균 위치", "s10": "먼저 단 10 % 몫", "s50": "먼저 단 절반 몫 (옛 M2 + .5)"}


def cum_at(w):
    """w 를 그 순서대로 쌓은 몫을 X21 에서 (댓글 경계 사이 선형)"""
    n = len(w); xs = np.arange(n + 1) / n; cs = np.concatenate([[0], np.cumsum(w)]) / w.sum()
    return np.interp(X21, xs, cs)


def art_vals(L):
    L = np.asarray(L, float); n = len(L); pos = (np.arange(n) + .5) / n
    srt = np.sort(L)[::-1]; Lc = cum_at(srt)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(np.sort(L)) / (n * L.sum()))
    e = (n - 1 - np.arange(n)).astype(float)
    return dict(gini=gini, top10=float(np.interp(.1, np.arange(n + 1) / n, np.concatenate([[0], np.cumsum(srt)]) / L.sum())),
                wp=float(L.dot(pos) / L.sum()), s10=float(np.interp(.1, np.arange(n + 1) / n, np.concatenate([[0], np.cumsum(L)]) / L.sum())),
                s50=float(np.interp(.5, np.arange(n + 1) / n, np.concatenate([[0], np.cumsum(L)]) / L.sum())),
                L=Lc, S=cum_at(L), wp0=float(e.dot(pos) / e.sum()), S0=cum_at(e))


def ref_load():
    out = []
    for line in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(line)
        cs = sorted([c for c in r.get("comments", []) if c.get("text") and str(c.get("deleted")) != "True" and c.get("date") and not drop_c(c)], key=lambda c: c["date"])
        if len(cs) < MINC: continue
        L = np.array([c.get("likes") or 0 for c in cs], float)
        if L.sum() > 0: out.append((r["u"], L))
    return out


def topic_load(T):
    IC = json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8")); X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); out = []
    A = AX.J(T, "base")["articles"]
    for x in X:
        rows = sorted([r for r in IC["a"].get(str(x["i"])) or [] if not drop_row(x.get("u") or A[x["i"]].get("u"), r[7])], key=lambda r: r[0])
        if len(rows) < MINC: continue
        L = np.array([r[3] or 0 for r in rows], float)
        if L.sum() > 0: out.append(dict(i=x["i"], u=x.get("u") or A[x["i"]].get("u"), L=L))
    return out


def drop_top(L):
    L = L.copy(); L[int(np.argmax(L))] = 0; return L


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    CEN, sec = centroids(); RA = ref_load()
    RV = [(sec.get(u), art_vals(L), art_vals(drop_top(L))["wp"] if drop_top(L).sum() > 0 else np.nan) for u, L in RA]
    print(f"기준 기사 (댓글 {MINC} 이상, 공감 > 0) {len(RV)}")
    KEYS = PTS + ["L", "S"]
    rg = np.random.default_rng([86, 0]); SS, SB, DELTA = {}, {}, {}
    for k in KEYS + ["wp_x"]:
        SS[k], SB[k] = {}, {}
        for s in SEC:
            y = np.array([(v[k] if k != "wp_x" else wx) for z, v, wx in RV if z == s]); y = y[np.isfinite(y)] if y.ndim == 1 else y
            if not len(y): SS[k][s] = dict(n=0, mean=None); SB[k][s] = None; continue
            SB[k][s] = np.array([y[rg.integers(0, len(y), len(y))].mean(0) for _ in range(NB)]) if len(y) >= 3 else None
            SS[k][s] = dict(n=int(len(y)), mean=y.mean(0))
        if k not in ("L", "S"):
            ms = [SS[k][s]["mean"] for s in SEC if SS[k][s]["mean"] is not None]; DELTA[k] = float(np.std(ms, ddof=1))

    def against(k, Y, IX, w, rt=None):
        TB = np.array([Y[j].mean(0) for j in IX]); use = [s for s in SEC if w[s] > 0 and SB[k][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
        ref = sum(wi * SS[k][s]["mean"] for wi, s in zip(ws, use)); RB = sum(wi * SB[k][s] for wi, s in zip(ws, use))
        D = TB - RB; lo, hi = np.quantile(D, .025, axis=0), np.quantile(D, .975, axis=0)
        e = dict(topic=Y.mean(0), topic_ci=[np.quantile(TB, .025, axis=0), np.quantile(TB, .975, axis=0)], ref=ref, ref_ci=[np.quantile(RB, .025, axis=0), np.quantile(RB, .975, axis=0)], d=Y.mean(0) - ref, d_ci=[lo, hi])
        if k in DELTA: e["delta"] = DELTA[k]; e["verdict"] = verdict(float(lo), float(hi), DELTA[k])
        else: e["differ"] = [int(np.sign(a) if a * b > 0 and min(abs(a), abs(b)) > 1e-9 else 0) for a, b in zip(lo, hi)]
        return e

    PS = json.load(open(f"{SPLIT}/policy_split.json", encoding="utf-8")) if os.path.exists(f"{SPLIT}/policy_split.json") else None   # D87
    TOP = {}
    for T0 in order + ([f"{T}|그 밖" for T in order] if PS and PS["decision"] == "정책 몫 있음" else []):
        T = T0.split("|")[0]; X = topic_load(T)
        if "|" in T0: keep = set(PS["topic"][T]["oth_i"]); X = [x for x in X if x["i"] in keep]   # D87: 정치 섹션 기사 (최신순만 정책) 빼고
        E = topic_emb(T); rt = np.random.default_rng([86, zlib.crc32(T.encode())]); lab = {}
        for x in X:
            e = E.get(x["u"])
            if e is not None: lab[x["i"]] = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))]
        w = {s: sum(1 for v in lab.values() if v == s) / max(len(lab), 1) for s in SEC}
        V = [art_vals(x["L"]) for x in X]; n = len(X); IX = [rt.integers(0, n, n) for _ in range(NB)]
        res = {k: against(k, np.array([v[k] for v in V]), IX, w) for k in KEYS}
        # 노출 기준과: 평균 위치 − 노출 기준 평균 위치
        dx = np.array([v["wp"] - v["wp0"] for v in V]); DB = np.array([dx[j].mean() for j in IX])
        res["exposure"] = dict(wp0=float(np.mean([v["wp0"] for v in V])), S0=np.mean([v["S0"] for v in V], 0), d=float(dx.mean()), d_ci=[float(np.quantile(DB, .025)), float(np.quantile(DB, .975))])
        res["exposure"]["read"] = "노출 이상의 누적 이익" if res["exposure"]["d_ci"][1] < 0 else "노출보다 뒤로" if res["exposure"]["d_ci"][0] > 0 else "노출로 설명됨"
        # 검사: 1 위 댓글 빼고 평균 위치
        wx = np.array([art_vals(drop_top(x["L"]))["wp"] if drop_top(x["L"]).sum() > 0 else np.nan for x in X]); ok = np.isfinite(wx); m = int(ok.sum())
        IX2 = [rt.integers(0, m, m) for _ in range(NB)]; ex = against("wp_x", wx[ok], IX2, w)
        res["wp"]["excl_top"] = dict(n=m, topic=float(wx[ok].mean()), ref=float(ex["ref"]), d_ci=[float(ex["d_ci"][0]), float(ex["d_ci"][1])], verdict=ex["verdict"])
        tags = ["1 위 댓글과 무관" if ex["verdict"] == res["wp"]["verdict"] else "1 위 댓글에 민감"]
        if "|" in T0:
            TOP[T]["oth"] = dict(n=n, mix=w, res={k: res[k] for k in ("gini", "wp", "exposure")}, tags=tags)
            print(f"{T} 그 밖 기사만 (D87): 기사 {n} | 결집 {res['gini']['topic']:.3f} vs {res['gini']['ref']:.3f} {res['gini']['verdict']} | 누적 이익 {res['wp']['topic']:.3f} vs {res['wp']['ref']:.3f} {res['wp']['verdict']} → {res['exposure']['read']} | " + " · ".join(tags)); continue
        TOP[T] = dict(n=n, mix=w, res=res, tags=tags, arts=[dict(i=x["i"], gini=round(v["gini"], 4), wp=round(v["wp"], 4), wp0=round(v["wp0"], 4), top10=round(v["top10"], 4)) for x, v in zip(X, V)])
        print(f"{T}: 기사 {n} | 결집 지니 {res['gini']['topic']:.3f} vs {res['gini']['ref']:.3f} {res['gini']['verdict']} | 누적 이익 평균 위치 {res['wp']['topic']:.3f} vs {res['wp']['ref']:.3f} {res['wp']['verdict']} · 노출 기준 {res['exposure']['wp0']:.3f} → {res['exposure']['read']} | " + " · ".join(tags))
    out = dict(ref_arts=[dict(u=u, sec=z, gini=round(float(v["gini"]), 4), wp=round(float(v["wp"]), 4)) for (u, _), (z, v, _) in zip(RA, RV)],   # 11/25 D98 (판정에 안 씀)
               D="D86", x=X21, pts=PTS, n_ref=len(RV), topic=TOP, order=order, delta=DELTA,
               ref_sec={k: {s: dict(n=SS[k][s]["n"], mean=SS[k][s]["mean"]) for s in SEC} for k in PTS})
    json.dump(clean(tol(out)), open(f"{SPLIT}/voices{SUF}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    report(out, order)


def report(o, order):
    f = lambda v: f"{v:.3f}"
    L = ["# D86 보이는 여론의 두 측면 - 결집 · 누적 이익 결과", "", f"`python pipeline/voices.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [voices.md](voices.md) (결과 보기 전에 고정, 커밋 b86b7be). 보통 뉴스 = 기준 말뭉치 v2 댓글 30 이상 · 공감 > 0 기사 {o['n_ref']}. 네 주제 = 개발용 (D65).", "",
         "## 판정 - 같은 섹션 구성의 보통 뉴스와 (D82)", "",
         "| 주제 | 기사 | 결집: 지니 주제 · 보통 뉴스 | 차이 [95%] | 판정 | 누적 이익: 평균 위치 주제 · 보통 뉴스 | 차이 [95%] | 판정 | 노출 기준 (평균 위치) | 노출과 견줌 | 1 위 빼고 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for T in order:
        r = o["topic"][T]["res"]; g, w, x = r["gini"], r["wp"], r["exposure"]
        L.append(f"| {T} | {o['topic'][T]['n']} | {f(g['topic'])} · {f(g['ref'])} | {g['d']:+.3f} [{g['d_ci'][0]:+.3f}, {g['d_ci'][1]:+.3f}] | **{g['verdict']}** | {f(w['topic'])} · {f(w['ref'])} | {w['d']:+.3f} [{w['d_ci'][0]:+.3f}, {w['d_ci'][1]:+.3f}] | **{w['verdict']}** | {f(x['wp0'])} | {x['read']} ({x['d']:+.3f} [{x['d_ci'][0]:+.3f}, {x['d_ci'][1]:+.3f}]) | {w['excl_top']['verdict']} |")
    if any("oth" in o["topic"][T] for T in order):
        L += ["", "## D87 - 정치 섹션 기사 (2026-03-19 ~ 최신순만 정책) 를 뺀 판정 (측면 판정은 이것으로)", "", "| 주제 | 그 밖 기사 | 결집: 지니 주제 · 보통 뉴스 | 판정 | 누적 이익: 평균 위치 주제 · 보통 뉴스 | 판정 | 노출과 견줌 | 1 위 빼고 |", "|---|---|---|---|---|---|---|---|"]
        for T in order:
            z = o["topic"][T].get("oth")
            if z: r = z["res"]; L.append(f"| {T} | {z['n']} | {f(r['gini']['topic'])} · {f(r['gini']['ref'])} | **{r['gini']['verdict']}** | {f(r['wp']['topic'])} · {f(r['wp']['ref'])} | **{r['wp']['verdict']}** | {r['exposure']['read']} | {' · '.join(z['tags'])} |")
        L += ["", "위 첫 표 (모든 기사) 의 정치 주제 값에는 정책이 섞임 - [policy_split_report.md](policy_split_report.md)"]
    L += ["", "읽기: 결집 높음 = 공감이 소수 목소리 아래로 모임 (낮음 = 분산, 여러 목소리가 함께 - 합의 여부와 무관) · 누적 이익: 평균 위치 낮음 = 먼저 단 댓글이 더 가져감 (높음 = 늦게 온 의견도 자리를 얻음). 노출 기준 = 일찍 단 댓글이 오래 보여 생기는 만큼.", "",
          "## 지점 - 같은 규칙", "", "| 주제 | " + " | ".join(NAME[k] for k in o["pts"]) + " |", "|---|" + "---|" * len(o["pts"])]
    for T in order:
        r = o["topic"][T]["res"]; L.append(f"| {T} | " + " | ".join(f"{f(r[k]['topic'])} · {f(r[k]['ref'])} {r[k]['verdict']}" for k in o["pts"]) + " |")
    L += ["", "## 곡선 - x 마다 차이 구간이 0 을 안 걸치는 곳", ""]
    for T in order:
        for k, nm in (("L", "로렌츠 (상위 x 몫 댓글의 공감 몫)"), ("S", "순서 (먼저 단 x 몫 댓글의 공감 몫)")):
            d = o["topic"][T]["res"][k]["differ"]; xs = [f"{x:.2f}{'+' if s > 0 else '−'}" for x, s in zip(o["x"], d) if s]
            L.append(f"- {T} {nm}: " + (" ".join(xs) if xs else "없음") + "  (+ = 주제가 큼, − = 작음)")
    open(f"docs/voices_report{SUF}.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
