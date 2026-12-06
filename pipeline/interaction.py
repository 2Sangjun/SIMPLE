# -*- coding: utf-8 -*-
"""
D88 상호작용 (설계 docs/interaction.md, 결과 보기 전에 고정해 커밋 3573e7b) -> {SPLIT}/interaction.json · docs/interaction_report.md   (요청 없음, LLM 없음)

기사 = D70 기사 (댓글 30 이상). 세기 = 양쪽 네이버 reply_count.
  답글 수 곡선: 답글 k 개 이상 받은 댓글 몫 (k = 1 · 2 · 4 · 8 · 16), 판정 k = 1
  답글 순서 곡선 S(x) 21 점 · 답글 평균 위치 vs 노출 기준 (∝ n − 1 − i)
  주고받음 (보조): 다른 사람 답글 뒤 원 작성자 (가림 ID) 가 다시 답한 스레드 몫
  판정 = 정치 섹션 뺀 기사 (D87), 기준 = 같은 섹션 구성 보통 뉴스 (D82), 검사 = 보통 뉴스 다 모은 기사만
python pipeline/interaction.py   (index_data.py · ref_sections.py · policy_split.py 다음)
"""
import json, os, re, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from contam import SUF, drop_c, drop_row   # D92 보정 검사 (CONTAM_EXCL=1)
import topics
from social_mbti import MINC, NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import tol, verdict

SPLIT = AX.SPLIT; KS = [1, 2, 4, 8, 16]; X21 = np.linspace(0, 1, 21)
PTS = [f"k{k}" for k in KS] + ["rw"]
ok = lambda c: str(c.get("deleted")) != "True" and c.get("text") and c.get("date") and not drop_c(c)


def twoway(m, R):
    """원 작성자 가림 ID m · 답글들 → 다른 사람 답글 뒤 m 이 다시 답했나"""
    seq = [z.get("author_masked_id") == m for z in sorted([z for z in R if z.get("author_masked_id")], key=lambda z: z["date"])]
    return any(seq[j] and not all(seq[:j]) for j in range(len(seq)))


def art_vals(rc):
    rc = np.asarray(rc, float); n = len(rc); pos = (np.arange(n) + .5) / n; e = (n - 1 - np.arange(n)).astype(float)
    v = {f"k{k}": float((rc >= k).mean()) for k in KS}
    if rc.sum() > 0:
        v["rw"] = float(rc.dot(pos) / rc.sum()); v["S"] = np.interp(X21, np.arange(n + 1) / n, np.concatenate([[0], np.cumsum(rc)]) / rc.sum())
    else: v["rw"] = np.nan; v["S"] = np.full(21, np.nan)
    v["rw0"] = float(e.dot(pos) / e.sum()); return v


def is_pol(u, emb_sec):
    m = re.search(r"sid=(\d+)", u or "")
    if m and m.group(1) in ("100", "101", "102", "103", "104", "105"): return m.group(1) == "100"
    return emb_sec == "정치" if emb_sec else None


def topic_load(T, CEN):
    d = topics.load()[T]["d"]; X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); A = AX.J(T, "base")["articles"]
    want = {(x.get("u") or A[x["i"]].get("u")): x["i"] for x in X}; E = topic_emb(T); out = {}
    IC = json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8"))
    for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
        x = json.loads(l); i = want.get(x.get("u"))
        if i is None or "comments" not in x: continue
        cs = sorted([c for c in x["comments"] if ok(c)], key=lambda c: c["date"])
        if len(cs) < MINC: continue
        e = E.get(x["u"]); es = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))] if e is not None else None
        old = [r[4] or 0 for r in sorted(IC["a"].get(str(i)) or [], key=lambda r: r[0])]
        out[x["u"]] = dict(i=i, u=x["u"], sec=es, pol=is_pol(x["u"], es), rc=np.array([c.get("reply_count") or 0 for c in cs], float),
                           auth={str(c["comment_no"]): c.get("author_masked_id") for c in cs}, old=float(np.mean(np.array(old) > 0)) if old else np.nan, thr=0, two=0)
    for l in open(f"{d}/full_replies.jsonl", encoding="utf-8"):
        r = json.loads(l); a = out.get(r.get("u"))
        if "error" in r or a is None: continue
        m = a["auth"].get(str(r["parent"])); R = r.get("replies") or []
        if m and R: a["thr"] += 1; a["two"] += twoway(m, R)
    return list(out.values())


def ref_load(sec):
    out = {}
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = sorted([c for c in r.get("comments", []) if ok(c)], key=lambda c: c["date"])
        if len(cs) < MINC or not sec.get(r["u"]): continue
        cnt = (r.get("count") or {}).get("comment") or 0
        out[r["u"]] = dict(u=r["u"], sec=sec[r["u"]], rc=np.array([c.get("reply_count") or 0 for c in cs], float), full=len(r.get("comments", [])) >= cnt,
                           auth={str(c["comment_no"]): c.get("author_masked_id") for c in cs}, thr=0, two=0)
    for l in open(f"{REF}/replies.jsonl", encoding="utf-8"):
        r = json.loads(l); a = out.get(r.get("u"))
        if a is None: continue
        m = a["auth"].get(str(r.get("parent"))); R = r.get("replies") or []
        if m and R: a["thr"] += 1; a["two"] += twoway(m, R)
    return list(out.values())


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    CEN, sec = centroids(); RA = ref_load(sec)
    for a in RA: a["v"] = art_vals(a["rc"])
    print(f"기준 기사 {len(RA)} (다 모은 기사 {sum(a['full'] for a in RA)})")

    def ref_stats(RS, seed):
        rg = np.random.default_rng(seed); SS, SB, DL = {}, {}, {}
        for k in PTS + ["S"]:
            SS[k], SB[k] = {}, {}
            for s in SEC:
                y = np.array([a["v"][k] for a in RS if a["sec"] == s]); y = y[np.isfinite(y).all(axis=-1) if y.ndim > 1 else np.isfinite(y)] if len(y) else y
                SS[k][s] = dict(n=int(len(y)), mean=y.mean(0) if len(y) else None)
                SB[k][s] = np.array([y[rg.integers(0, len(y), len(y))].mean(0) for _ in range(NB)]) if len(y) >= 3 else None
            if k != "S": DL[k] = float(np.std([SS[k][s]["mean"] for s in SEC if SS[k][s]["mean"] is not None], ddof=1))
        return SS, SB, DL
    REFS = {"all": ref_stats(RA, [88, 0]), "full": ref_stats([a for a in RA if a["full"]], [88, 1])}

    def against(k, Y, w, rt, which="all"):
        SS, SB, DL = REFS[which]; ok_ = np.isfinite(Y).all(axis=-1) if Y.ndim > 1 else np.isfinite(Y); Y = Y[ok_]; n = len(Y)
        TB = np.array([Y[rt.integers(0, n, n)].mean(0) for _ in range(NB)]); use = [s for s in SEC if w[s] > 0 and SB[k][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
        ref = sum(wi * SS[k][s]["mean"] for wi, s in zip(ws, use)); RB = sum(wi * SB[k][s] for wi, s in zip(ws, use)); D = TB - RB
        lo, hi = np.quantile(D, .025, axis=0), np.quantile(D, .975, axis=0)
        e = dict(n=n, topic=Y.mean(0), topic_ci=[np.quantile(TB, .025, axis=0), np.quantile(TB, .975, axis=0)], ref=ref, d=Y.mean(0) - ref, d_ci=[lo, hi])
        if k in DL: e["delta"] = DL[k]; e["verdict"] = verdict(float(lo), float(hi), DL[k])
        else: e["differ"] = [int(np.sign(a) if a * b > 0 and min(abs(a), abs(b)) > 1e-9 else 0) for a, b in zip(lo, hi)]
        return e

    def block(X, rt):
        lab = [x["sec"] for x in X if x["sec"]]; w = {s: lab.count(s) / max(len(lab), 1) for s in SEC}
        V = [art_vals(x["rc"]) for x in X]; res = {k: against(k, np.array([v[k] for v in V]), w, rt) for k in PTS + ["S"]}
        dx = np.array([v["rw"] - v["rw0"] for v in V]); dx = dx[np.isfinite(dx)]; DB = [dx[rt.integers(0, len(dx), len(dx))].mean() for _ in range(NB)]
        res["exposure"] = dict(rw0=float(np.mean([v["rw0"] for v in V])), d=float(dx.mean()), d_ci=[float(np.quantile(DB, .025)), float(np.quantile(DB, .975))])
        res["exposure"]["read"] = "노출보다 앞에 몰림" if res["exposure"]["d_ci"][1] < 0 else "노출보다 뒤로" if res["exposure"]["d_ci"][0] > 0 else "노출로 설명됨"
        th = np.array([x["thr"] for x in X], float); tw = np.array([x["two"] for x in X], float); B = []
        for _ in range(NB):
            j = rt.integers(0, len(X), len(X)); B.append(tw[j].sum() / max(th[j].sum(), 1))
        res["two"] = dict(threads=int(th.sum()), share=float(tw.sum() / max(th.sum(), 1)), ci=[float(np.quantile(B, .025)), float(np.quantile(B, .975))])
        res["k1_full"] = against("k1", np.array([v["k1"] for v in V]), w, rt, "full")
        res["old_k1"] = float(np.nanmean([x["old"] for x in X]))
        return dict(n=len(X), mix=w, res=res)

    TOP = {}
    for T in order:
        X = topic_load(T, CEN); rt = np.random.default_rng([88, zlib.crc32(T.encode())])
        o = dict(all=block(X, rt)); oth = [x for x in X if x["pol"] is False]; pol = [x for x in X if x["pol"]]
        o["oth"] = block(oth, rt) if len(oth) >= 5 else None; o["pol"] = block(pol, rt) if len(pol) >= 5 else None
        J = o["oth"] or o["all"]; r = J["res"]; tags = []
        if r["k1_full"]["verdict"] != r["k1"]["verdict"]: tags.append("보통 뉴스 일부 수집에 민감")
        o["judge"] = "oth" if o["oth"] else "all"; o["tags"] = tags; TOP[T] = o
        o["arts"] = [dict(i=x["i"], pol=x["pol"], k1=round(float(art_vals(x["rc"])["k1"]), 4)) for x in X]   # 11/25 화면 '기사 하나하나' (판정에 안 씀)
        f = lambda b: f"k1 {b['res']['k1']['topic']:.3f} vs {b['res']['k1']['ref']:.3f} {b['res']['k1']['verdict']} · 답글 평균 위치 {b['res']['rw']['topic']:.3f} ({b['res']['exposure']['read']}) · 주고받음 {b['res']['two']['share']:.3f}"
        print(f"{T}: 모든 기사 {o['all']['n']} | {f(o['all'])}")
        if o["oth"]: print(f"   그 밖 기사 {o['oth']['n']} (판정) | {f(o['oth'])} | 다 모은 보통 뉴스로 k1 {o['oth']['res']['k1_full']['verdict']} " + " · ".join(tags))
    rtw = sum(a["two"] for a in RA) / max(sum(a["thr"] for a in RA), 1)
    print(f"보통 뉴스 주고받음 (답글 글 있는 스레드 {sum(a['thr'] for a in RA)}, 일부) {rtw:.3f}")
    out = dict(ref_arts=[dict(u=a["u"], sec=a["sec"], k1=round(float(a["v"]["k1"]), 4)) for a in RA],   # 11/25 D98 (판정에 안 씀)
               D="D88", ks=KS, x=X21, n_ref=len(RA), n_ref_full=sum(a["full"] for a in RA), ref_two=dict(share=rtw, threads=sum(a["thr"] for a in RA)), topic=TOP, order=order)
    json.dump(clean(tol(out)), open(f"{SPLIT}/interaction{SUF}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    report(out, order)


def report(o, order):
    g = lambda v: f"{v:.3f}"
    L = ["# D88 상호작용 - 결과", "", f"`python pipeline/interaction.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [interaction.md](interaction.md) (결과 보기 전에 고정, 커밋 3573e7b). 보통 뉴스 = 기준 말뭉치 v2 댓글 30 이상 기사 {o['n_ref']} (다 모은 기사 {o['n_ref_full']}). 네 주제 = 개발용 (D65).", "",
         "## 판정 - 정치 섹션 기사를 뺀 기사 (D87), 같은 섹션 구성 보통 뉴스 (D82)", "",
         "| 주제 | 판정 기사 | 답글 받은 몫 (k = 1) 주제 · 보통 뉴스 | 차이 [95%] | 판정 | 다 모은 보통 뉴스로 | 답글 평균 위치 · 보통 뉴스 | 판정 | 노출과 견줌 | 주고받음 [95%] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for T in order:
        J = o["topic"][T][o["topic"][T]["judge"]]; r = J["res"]; k = r["k1"]; w = r["rw"]
        L.append(f"| {T} | {J['n']} ({'그 밖' if o['topic'][T]['judge'] == 'oth' else '모두'}) | {g(k['topic'])} · {g(k['ref'])} | {k['d']:+.3f} [{k['d_ci'][0]:+.3f}, {k['d_ci'][1]:+.3f}] | **{k['verdict']}** | {r['k1_full']['verdict']} | {g(w['topic'])} · {g(w['ref'])} | **{w['verdict']}** | {r['exposure']['read']} | {g(r['two']['share'])} [{g(r['two']['ci'][0])}, {g(r['two']['ci'][1])}] |")
    L += ["", f"보통 뉴스 주고받음 = {o['ref_two']['share']:.3f} (답글 글이 있는 스레드 {o['ref_two']['threads']} - 답글순 1 쪽에서 모은 일부라 판정 안 함)", "",
          "## 답글 수 곡선 (k 개 이상 받은 댓글 몫, 판정 기사)", "", "| 주제 | " + " | ".join(f"k = {k}" for k in o["ks"]) + " |", "|---|" + "---|" * len(o["ks"])]
    for T in order:
        r = o["topic"][T][o["topic"][T]["judge"]]["res"]; L.append(f"| {T} | " + " | ".join(f"{g(r[f'k{k}']['topic'])} · {g(r[f'k{k}']['ref'])} {r[f'k{k}']['verdict']}" for k in o["ks"]) + " |")
    L += ["", "## 모든 기사 · 정치 기사만 (보고만)", "", "| 주제 | 무리 | 기사 | k = 1 | 판정 | 답글 평균 위치 | 노출과 견줌 | 주고받음 | 옛 세기 k = 1 (남은 답글) |", "|---|---|---|---|---|---|---|---|---|"]
    for T in order:
        for nm in ("all", "pol"):
            J = o["topic"][T].get(nm)
            if J: r = J["res"]; L.append(f"| {T} | {'모두' if nm == 'all' else '정치'} | {J['n']} | {g(r['k1']['topic'])} · {g(r['k1']['ref'])} | {r['k1']['verdict']} | {g(r['rw']['topic'])} | {r['exposure']['read']} | {g(r['two']['share'])} | {g(r['old_k1'])} |")
    open(f"docs/interaction_report{SUF}.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
