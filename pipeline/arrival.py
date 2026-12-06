# -*- coding: utf-8 -*-
"""
D85 댓글 도착 곡선 (설계 docs/arrival.md, 결과 보기 전에 고정해 커밋 bdf2517) -> {SPLIT}/arrival.json · docs/arrival_report.md   (요청 없음, LLM 없음)

기사 = D70 기사 (댓글 30 이상). 댓글 지연 = 댓글 − 게시 (음수 0), 시간 창 없음.
  곡선 F_i(t) = 지연 ≤ t 몫 (t = 1 분 ~ 168 시간 log 40 점) · 지점 q25 · q50 · q75 · q90 (log 시간, 바닥 1 분)
  주제 = 기사 같은 무게 평균 · 다시 뽑기 200. 보통 뉴스 = 같은 섹션 구성 (D82 함수 그대로), 판정 = q50.
  관찰 시간 = Tc − 게시 (Tc = index_comments.json, 주제 전체 하한) - 48 시간 미만 표시 · 빼고 다시 판정.
  시간대: 시계 시간 · 활동 시간 (기준 말뭉치 댓글 시각 24 칸 무게, 하루 = 24) 나란히.
python pipeline/arrival.py   (index_data.py · ref_sections.py 다음)
"""
import json, os, sys, zlib
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from contam import SUF, drop_c, drop_row   # D92 보정 검사 (CONTAM_EXCL=1)
from social_mbti import MINC, NB, clean
from curves import FLOOR
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit

SPLIT = AX.SPLIT
GRID = np.exp(np.linspace(np.log(1 / 60), np.log(168), 40))
QS = [("q25", .25), ("q50", .50), ("q75", .75), ("q90", .90)]
OBS_MIN = 48
CLOCKS = ("clock", "act")


def art_vals(dl):
    """지연 배열 → 지점 (log 시간) · 곡선"""
    dl = np.maximum(np.asarray(dl, float), 0.0)
    v = {k: float(np.log(max(np.quantile(dl, p), FLOOR))) for k, p in QS}
    v["F"] = (dl[None, :] <= GRID[:, None]).mean(1)
    return v


def hours_of_day(dt): return dt.hour + dt.minute / 60 + dt.second / 3600


def act_cum(W):
    """활동 무게 24 칸 → 하루 안 누적 C(x), x ∈ [0, 24]"""
    edges = np.concatenate([[0], np.cumsum(W)])
    def A(T):   # T = 자정 기준 시간 (여러 날 가능)
        T = np.asarray(T, float); d, x = np.floor(T / 24), np.mod(T, 24); h = np.minimum(np.floor(x).astype(int), 23)
        return 24 * d + edges[h] + W[h] * (x - h)
    return A


def ref_load():
    """기준 말뭉치 댓글 30 이상 기사 (ref_levels.ref_articles 와 같은 거르기): u · 게시 시각 · 댓글 시각들"""
    pub = {}
    for line in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(line)
        if x.get("published"): pub[x["u"]] = datetime.fromisoformat(str(x["published"])[:19])
    out = []
    for line in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(line); p = pub.get(r["u"])
        cs = [c for c in r.get("comments", []) if c.get("text") and str(c.get("deleted")) != "True" and c.get("date") and not drop_c(c)]
        if p is None or len(cs) < MINC: continue
        out.append(dict(u=r["u"], p=p, c=[datetime.fromisoformat(c["date"][:19]) for c in cs]))
    return out


def topic_load(T):
    """주제 D70 기사: i · u · 게시 (자정 기준 시간) · 댓글 (자정 기준 시간) · 관찰 시간"""
    b = AX.J(T, "base"); A = b["articles"]; t0 = datetime.fromisoformat(b["issue"]["t0"]); off = hours_of_day(t0)
    IC = json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8")); Tc = IC["Tc"]
    X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); out = []
    for x in X:
        a = A[x["i"]]; rows = [r for r in IC["a"].get(str(x["i"])) or [] if not drop_row(x.get("u") or a.get("u"), r[7])]
        if a.get("h") is None or len(rows) < MINC: continue
        out.append(dict(i=x["i"], u=x.get("u") or a.get("u"), p=off + a["h"], c=np.array([off + r[0] for r in rows], float), obs=Tc - a["h"]))
    return out, dict(Tc=Tc, Tc_src=IC.get("Tc_src"), t0=b["issue"]["t0"])


def tol(o):
    if isinstance(o, dict): return {k: tol(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tol(v) for v in o]
    if isinstance(o, np.ndarray): return [tol(v) for v in o.tolist()]
    return o


def verdict(lo, hi, dl): return "높음" if lo > 0 else "낮음" if hi < 0 else "같은 자리" if max(abs(lo), abs(hi)) < dl else "아직 모름"


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    CEN, sec = centroids(); RA = ref_load()
    hh = np.concatenate([[hours_of_day(t) for t in a["c"]] for a in RA]); W = np.bincount(np.floor(hh).astype(int) % 24, minlength=24).astype(float); W = W / W.sum() * 24; ACT = act_cum(W)
    print(f"기준 기사 {len(RA)} · 댓글 {len(hh)} · 활동 무게 (시) " + " ".join(f"{h}:{W[h]:.2f}" for h in range(24)))
    # 보통 뉴스: 기사 값 (시계 · 활동) + 섹션
    RV = []
    for a in RA:
        P = hours_of_day(a["p"]); C = np.array([(t - a["p"]).total_seconds() / 3600 for t in a["c"]]) + P
        RV.append((sec.get(a["u"]), {"clock": art_vals(C - P), "act": art_vals(ACT(np.maximum(C, P)) - ACT(P))}))
    rg = np.random.default_rng([85, 0]); SS, SB, DELTA = {}, {}, {}
    for ck in CLOCKS:
        SS[ck], SB[ck], DELTA[ck] = {}, {}, {}
        for k in [q for q, _ in QS] + ["F"]:
            SS[ck][k], SB[ck][k] = {}, {}
            for s in SEC:
                y = np.array([v[ck][k] for z, v in RV if z == s])
                if not len(y): SS[ck][k][s] = dict(n=0, mean=None); SB[ck][k][s] = None; continue
                B = np.array([y[rg.integers(0, len(y), len(y))].mean(0) for _ in range(NB)]) if len(y) >= 3 else None
                SS[ck][k][s] = dict(n=int(len(y)), mean=y.mean(0)); SB[ck][k][s] = B
            if k != "F":
                ms = [SS[ck][k][s]["mean"] for s in SEC if SS[ck][k][s]["mean"] is not None]; DELTA[ck][k] = float(np.std(ms, ddof=1))
    TOP = {}
    for T in order:
        X, meta = topic_load(T); E = topic_emb(T); rt = np.random.default_rng([85, zlib.crc32(T.encode())])
        lab = {}
        for x in X:
            e = E.get(x["u"])
            if e is not None: lab[x["i"]] = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))]
        w = {s: sum(1 for v in lab.values() if v == s) / max(len(lab), 1) for s in SEC}
        V = [{"clock": art_vals(x["c"] - x["p"]), "act": art_vals(ACT(np.maximum(x["c"], x["p"])) - ACT(x["p"]))} for x in X]
        short = np.array([x["obs"] < OBS_MIN for x in X]); n = len(X)
        IX = [rt.integers(0, n, n) for _ in range(NB)]
        res = {}
        for ck in CLOCKS:
            o = {}
            for k in [q for q, _ in QS] + ["F"]:
                Y = np.array([v[ck][k] for v in V]); TB = np.array([Y[j].mean(0) for j in IX])
                use = [s for s in SEC if w[s] > 0 and SB[ck][k][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
                ref = sum(wi * SS[ck][k][s]["mean"] for wi, s in zip(ws, use)); RB = sum(wi * SB[ck][k][s] for wi, s in zip(ws, use))
                D = TB - RB; lo, hi = np.quantile(D, .025, axis=0), np.quantile(D, .975, axis=0)
                e = dict(topic=Y.mean(0), topic_ci=[np.quantile(TB, .025, axis=0), np.quantile(TB, .975, axis=0)], ref=ref, ref_ci=[np.quantile(RB, .025, axis=0), np.quantile(RB, .975, axis=0)],
                         d=Y.mean(0) - ref, d_ci=[lo, hi])
                if k != "F":
                    e["delta"] = DELTA[ck][k]; e["verdict"] = verdict(float(lo), float(hi), DELTA[ck][k])
                    if k == "q50" and short.any():   # 관찰 48 시간 미만 기사를 빼고 다시
                        Yk = Y[~short]; m = len(Yk); TB2 = np.array([Yk[rt.integers(0, m, m)].mean() for _ in range(NB)]); D2 = TB2 - RB
                        e["excl_short"] = dict(n=int(m), topic=float(Yk.mean()), d_ci=[float(np.quantile(D2, .025)), float(np.quantile(D2, .975))]); e["excl_short"]["verdict"] = verdict(*e["excl_short"]["d_ci"], DELTA[ck][k])
                else:
                    e["differ"] = [int(np.sign(a) if a * b > 0 and min(abs(a), abs(b)) > 1e-9 else 0) for a, b in zip(lo, hi)]   # t 마다 +1 = 주제가 더 많이 참 (빨리), −1 = 덜 참, 0 = 걸침
                o[k] = e
            res[ck] = o
        tags = []
        v_c, v_a = res["clock"]["q50"]["verdict"], res["act"]["q50"]["verdict"]
        tags.append("시간대와 무관" if v_c == v_a else "시간대 구성에 민감")
        if short.any():
            ex = res["clock"]["q50"].get("excl_short", {}).get("verdict"); tags.append("관찰 짧은 기사와 무관" if ex == v_c else "관찰 짧은 기사에 민감")
        TOP[T] = dict(meta=meta, n=n, n_short=int(short.sum()), mix=w, res=res, tags=tags,
                      arts=[dict(i=x["i"], q50=round(v["clock"]["q50"], 4), q50a=round(v["act"]["q50"], 4), q25=round(v["clock"]["q25"], 4), q90=round(v["clock"]["q90"], 4), short=bool(s)) for x, v, s in zip(X, V, short)])
        print(f"{T}: 기사 {n} (관찰 {OBS_MIN} 시간 미만 {int(short.sum())}) | 시계 q50 {np.exp(res['clock']['q50']['topic']):.2f}h vs {np.exp(res['clock']['q50']['ref']):.2f}h {v_c} | 활동 {v_a} | "
              + " · ".join(f"{k} {res['clock'][k]['verdict']}" for k, _ in QS) + " | " + " · ".join(tags))
    out = dict(ref_arts=[dict(u=a["u"], sec=z, q50=round(float(v["clock"]["q50"]), 4)) for a, (z, v) in zip(RA, RV)],   # 11/25 D98 갈래 견주기 (판정에 안 씀)
               D="D85", grid=GRID, qs=[k for k, _ in QS], obs_min=OBS_MIN, act_w=W, n_ref=len(RV), topic=TOP, order=order,
               ref_sec={ck: {k: {s: dict(n=SS[ck][k][s]["n"], mean=SS[ck][k][s]["mean"]) for s in SEC} for k in [q for q, _ in QS]} for ck in CLOCKS}, delta=DELTA)
    json.dump(clean(tol(out)), open(f"{SPLIT}/arrival{SUF}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    report(out, order)


def report(o, order):
    h = lambda x: f"{np.exp(x):.2f}"
    L = ["# D85 댓글 도착 곡선 - 결과", "", f"`python pipeline/arrival.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [arrival.md](arrival.md) (결과 보기 전에 고정, 커밋 bdf2517). 보통 뉴스 = 기준 말뭉치 v2 댓글 30 이상 기사 {o['n_ref']}. 네 주제 = 개발용 (D65).", "",
         "## 판정 (q50 = 댓글 절반이 차는 시각) - 같은 섹션 구성의 보통 뉴스와 (D82)", "",
         "| 주제 | 기사 (관찰 48 시간 미만) | 시계: 주제 · 보통 뉴스 (시간) | 차이 log [95%] | 판정 | 활동 시간 판정 | 짧은 기사 빼고 | 표시 |", "|---|---|---|---|---|---|---|---|"]
    for T in order:
        t = o["topic"][T]; c = t["res"]["clock"]["q50"]; a = t["res"]["act"]["q50"]; ex = c.get("excl_short")
        L.append(f"| {T} | {t['n']} ({t['n_short']}) | {h(c['topic'])} · {h(c['ref'])} | {c['d']:+.3f} [{c['d_ci'][0]:+.3f}, {c['d_ci'][1]:+.3f}] | **{c['verdict']}** | {a['verdict']} | {ex['verdict'] if ex else '—'} | {' · '.join(t['tags'])} |")
    L += ["", "판정: 높음 = 더 늦게 참 (천천히 식음) · 낮음 = 빨리 참 (빨리 식음) · 같은 자리 = 차이 구간이 ±δ 안 · 아직 모름 = 구간이 ±δ 를 넘음. 차이는 log 시간 (0.1 ≈ 10 % 느림).", "",
          "## 곡선의 어디서 다른가 - 지점마다 (시계 시간)", "", "| 주제 | " + " | ".join(f"{k} 주제 · 보통 뉴스 (시간) 판정" for k in o["qs"]) + " |", "|---|" + "---|" * len(o["qs"])]
    for T in order:
        r = o["topic"][T]["res"]["clock"]; L.append(f"| {T} | " + " | ".join(f"{h(r[k]['topic'])} · {h(r[k]['ref'])} {r[k]['verdict']}" for k in o["qs"]) + " |")
    L += ["", "## 곡선 - t 마다 차이 구간이 0 을 안 걸치는 곳 (시계 시간)", ""]
    for T in order:
        F = o["topic"][T]["res"]["clock"]["F"]; seg = []; cur = None
        for t, s in zip(o["grid"], F["differ"]):
            if s and (cur is None or cur[0] != s): cur = [s, t, t]; seg.append(cur)
            elif s: cur[2] = t
            else: cur = None
        L.append(f"- {T}: " + (" · ".join(f"{'더 빨리 참' if s > 0 else '덜 참'} {a:.2g} ~ {b:.2g} 시간" for s, a, b in seg) if seg else "없음 (모든 t 에서 걸침)"))
    L += ["", "## 활동 무게 (기준 말뭉치 댓글 시각, 하루 = 24)", "", " · ".join(f"{i} 시 {w:.2f}" for i, w in enumerate(o["act_w"])), ""]
    open(f"docs/arrival_report{SUF}.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
