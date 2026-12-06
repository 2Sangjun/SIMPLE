# -*- coding: utf-8 -*-
"""
D98 갈래별 모습 (설계 docs/branch_profile.md, 결과 보기 전에 고정해 커밋 0fcc613 · 고침 fe558ea)
-> {SPLIT}/branch_profile.json · docs/branch_profile_report.md   (요청 없음, 비용 0)
python pipeline/branch_profile.py   (branches.py · press · arrival · voices · interaction · relevance · incivility 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import NB, clean
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import verdict
from interaction import is_pol
from press import NOZERO

SPLIT = AX.SPLIT; MINA = 10
NAME = dict(attn="관심 쏠림", scale="관심 규모", speed="관심 속도", rel="논점 유지", gini="결집", wp="누적 이익", k1="상호작용", inc="무례 (탐색)", intol="불관용 (탐색)")


def J(f): return json.load(open(f"{SPLIT}/{f}.json", encoding="utf-8"))["topic"]


def boot_diff(a, b, stat, rt):
    a, b = np.asarray(a, float), np.asarray(b, float)
    D = [stat(a[rt.integers(0, len(a), len(a))]) - stat(b[rt.integers(0, len(b), len(b))]) for _ in range(NB)]
    return float(stat(a) - stat(b)), [float(np.quantile(D, .025)), float(np.quantile(D, .975))]


def vs_ref(a, REF_, w, stat, rt):
    """D98 고침 2: 갈래 값 − 섹션 무게로 섞은 보통 뉴스 (평균 = 섹션 평균의 무게 합, 중앙값 = 섹션 무게로 섞은 표본의 중앙값 - press.py 처럼)"""
    by = {z: np.array([v for s_, v in REF_ if s_ == z], float) for z in w}; use = [z for z in w if len(by[z])]; ws = np.array([w[z] for z in use]); ws = ws / ws.sum()
    def refv(get):
        if stat is np.median: return float(np.median(np.concatenate([get(z)[rt.integers(0, len(by[z]), max(int(round(wi * 2000)), 1))] for wi, z in zip(ws, use)])))
        return float(sum(wi * get(z).mean() for wi, z in zip(ws, use)))
    ref = refv(lambda z: by[z]); D = [stat(a[rt.integers(0, len(a), len(a))]) - refv(lambda z: by[z][rt.integers(0, len(by[z]), len(by[z]))]) for _ in range(NB)]
    return float(stat(a) - ref), [float(np.quantile(D, .025)), float(np.quantile(D, .975))], ref


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; CEN, _ = centroids()
    PR, AR, VO, IN, RE, IC = J("press"), J("arrival"), J("voices"), J("interaction"), J("relevance"), J("incivility")
    RA_ = {f: json.load(open(f"{SPLIT}/{f}.json", encoding="utf-8"))["ref_arts"] for f in ("arrival", "voices", "interaction", "relevance")}
    from ref_levels import REF
    cnt = {}
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cnt[r["u"]] = ((r.get("count") or {}).get("comment")) or 0
    REFC = [(a["sec"], float(np.log(cnt[a["u"]] + 1))) for a in map(json.loads, open(f"{REF}/articles.jsonl", encoding="utf-8")) if a["u"] in cnt]   # press.py 와 같은 기준 기사 · 댓글 수
    out = dict(D="D98", minA=MINA, topic={}); L = ["# D98 갈래별 모습 - 결과", "", "`python pipeline/branch_profile.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [branch_profile.md](branch_profile.md) (커밋 0fcc613 · fe558ea). 네 주제 = 개발용 (D65).", ""]
    for T in order:
        Z = json.load(open(f"{SPLIT}/{T}/branches.json", encoding="utf-8")); A = AX.J(T, "base")["articles"]; E = topic_emb(T)
        br_of = {z["i"]: z["branch"] for z in Z["leaves"]}; brs = list(dict.fromkeys(z["branch"] for z in Z["leaves"]))
        CC = {}
        for l in open(f"{topics.load()[T]['d']}/full_comments.jsonl", encoding="utf-8-sig"):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("count"): CC[r["u"]] = r["count"].get("comment") or 0
        rows = []
        for i, a in enumerate(A):
            if a.get("g") is None: continue
            e = E.get(a.get("u")); es = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))] if e is not None else None
            rows.append(dict(i=i, b=br_of[a["g"]], c=float(CC.get(a.get("u"), a.get("rc") or 0)), pol=is_pol(a.get("u"), es), sec=es))
        bi = {r["i"]: r for r in rows}; rt = np.random.default_rng([98, zlib.crc32(T.encode())])
        # 1. 관심 쏠림 - 모든 기사
        bv = np.array([brs.index(r["b"]) for r in rows]); cv = np.array([r["c"] for r in rows])
        def ratios(ix):
            n = np.bincount(bv[ix], minlength=len(brs)); c = np.bincount(bv[ix], weights=cv[ix], minlength=len(brs))
            return (c / max(c.sum(), 1e-9)) / np.maximum(n / max(n.sum(), 1e-9), 1e-9)
        R0 = ratios(np.arange(len(rows))); RB = np.array([ratios(rt.integers(0, len(rows), len(rows))) for _ in range(NB)])
        # 2. 지수 - 기사 값 (주제 판정과 같은 통계 · 무리)
        judge_oth = lambda o: (o.get("judge") == "oth") if "judge" in o else bool(o.get("oth"))
        polmap = {z["i"]: z["pol"] for z in IN[T].get("arts", [])}
        def vals(k):
            if k == "scale":
                X = [(r["b"], np.log(r["c"] + 1), r["sec"]) for r in rows if r["pol"] is False and (T not in NOZERO or r["c"] >= 1)]
                return X, np.median, PR[T]["scale"]["delta"], [(z, v) for z, v in REFC if T not in NOZERO or v > 0]
            if k == "speed": return [(bi[z["i"]]["b"], z["q50"], bi[z["i"]]["sec"]) for z in AR[T]["arts"] if z["i"] in bi], np.mean, AR[T]["res"]["clock"]["q50"]["delta"], [(z["sec"], z["q50"]) for z in RA_["arrival"]]
            src, key, o, dl = {"rel": (RE, "m", RE[T], None), "gini": (VO, "gini", VO[T], None), "wp": (VO, "wp", VO[T], None), "k1": (IN, "k1", IN[T], None), "inc": (IC, "inc", IC[T], None), "intol": (IC, "intol", IC[T], None)}[k]
            oth = judge_oth(o); res = (o[o["judge"]] if "judge" in o else (o.get("oth") or o))["res"]
            X = [(bi[z["i"]]["b"], z[key], bi[z["i"]]["sec"]) for z in o.get("arts", []) if z["i"] in bi and z.get(key) is not None and np.isfinite(z[key]) and (not oth or polmap.get(z["i"], z.get("pol")) is False)]
            rf = {"rel": "relevance", "gini": "voices", "wp": "voices", "k1": "interaction"}.get(k)
            return X, np.mean, res.get(key, {}).get("delta"), ([(z["sec"], z[key]) for z in RA_[rf] if z.get(key) is not None and np.isfinite(z[key])] if rf else None)
        B = []
        for k_b, b in enumerate(brs):
            na = int((bv == k_b).sum()); nc = float(cv[bv == k_b].sum()); lo, hi = np.quantile(RB[:, k_b], [.025, .975])
            e = dict(id=b, name=Z["nodes"][str(b)]["name"], n_art=na, n_com=nc, art_share=na / len(rows), com_share=nc / max(cv.sum(), 1e-9), ratio=float(R0[k_b]), ratio_ci=[float(lo), float(hi)],
                     attn="댓글 쏠림" if lo > 1 else "댓글 적음" if hi < 1 else "비례", leaves=[z["i"] for z in Z["leaves"] if z["branch"] == b], idx={})
            for k in ["scale", "speed", "rel", "gini", "wp", "k1", "inc", "intol"]:
                X, stat, dl, REF_ = vals(k); a_ = [v for bb, v, _ in X if bb == b]; secs = [z for bb, _, z in X if bb == b and z]
                if len(a_) < MINA: e["idx"][k] = dict(n=len(a_), verdict="기사 모자람"); continue
                if REF_ is None: e["idx"][k] = dict(n=len(a_), v=float(stat(np.asarray(a_))), verdict="탐색"); continue
                w = {z: secs.count(z) / len(secs) for z in SEC if secs.count(z)}; d, ci, ref = vs_ref(np.asarray(a_), REF_, w, stat, rt)
                e["idx"][k] = dict(n=len(a_), v=float(stat(np.asarray(a_))), ref=ref, d=d, d_ci=ci, delta=dl, verdict=verdict(ci[0], ci[1], dl))
            B.append(e)
        out["topic"][T] = dict(branches=B, n_art=len(rows), n_com=float(cv.sum()))
        L += [f"## {T} (기사 {len(rows)} · 원댓글 {int(cv.sum()):,})", "", "| 큰 갈래 | 기사 몫 · 댓글 몫 | 쏠림 비 [95%] | " + " | ".join(NAME[k] for k in ["scale", "speed", "rel", "gini", "wp", "k1", "inc", "intol"]) + " |", "|---" * 11 + "|"]
        for e in B:
            c = lambda k: (lambda x: f"{x['verdict']} ({x['n']})" if "ref" not in x else f"{x['v']:.3f} vs {x['ref']:.3f} **{x['verdict']}** ({x['n']})")(e["idx"][k])
            L.append(f"| {e['name']} | {e['art_share']:.0%} · {e['com_share']:.0%} | {e['ratio']:.2f} [{e['ratio_ci'][0]:.2f}, {e['ratio_ci'][1]:.2f}] **{e['attn']}** | " + " | ".join(c(k) for k in ["scale", "speed", "rel", "gini", "wp", "k1", "inc", "intol"]) + " |")
        L.append("")
        print(T, " | ".join(f"{e['name']}: {e['attn']} " + " ".join(f"{NAME[k]} {e['idx'][k]['verdict']}" for k in e["idx"] if e["idx"][k]["verdict"] in ("높음", "낮음")) for e in B), flush=True)
    L += ["값 = 갈래 vs 섹션 구성을 맞춘 보통 뉴스 (D98 고침 2, 괄호 = 갈래 기사 수). 관심 규모 = log(댓글+1) 중앙값, 관심 속도 = 반감 log 평균 (작을수록 빨리 식음). 판정 = 주제 판정과 같은 함수 · δ. 무례 · 불관용은 탐색 - 값만."]
    json.dump(clean(out), open(f"{SPLIT}/branch_profile.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    open("docs/branch_profile_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
