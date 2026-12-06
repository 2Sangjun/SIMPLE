# -*- coding: utf-8 -*-
"""
D90 무례 · 불관용 (설계 docs/incivility.md, 결과 보기 전에 고정해 커밋 10fe486) -> {SPLIT}/incivility.json · docs/incivility_report.md   (요청 없음, LLM 없음)

댓글마다 축 따로: 무례 = 악플/욕설 ≥ .5, 불관용 = 혐오 라벨 여덟 중 하나 ≥ .5 (검사 .3 · .7 · 점수 평균).
기사 = 댓글 몫 · 순서 10 칸 · 처음 → 끝 기울기. 길이 맞춘 값 = 보통 뉴스 글자 수 10 분위 구성으로 다시 무게.
주제 = 기사 같은 무게, 판정 = 정치 섹션 뺀 기사 (D87) · 같은 섹션 구성 보통 뉴스 (D82). 답글 = 주제끼리만.
사람 대조 결과 (incivility_human.py) 가 있으면 축마다 통과 여부를 붙임 - 없으면 '사람 대조 전'.
python pipeline/incivility.py   (hostile_labels.py · policy_split.py 다음)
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

SPLIT = AX.SPLIT; AXN = {"inc": "무례", "intol": "불관용"}; THR = [.3, .5, .7]
KEYS = [f"{a}{t}" for a in AXN for t in ("", "_len", "_p", "_t3", "_t7", "_sl")]


KM = os.getenv("INC_MODEL") == "kmhas"   # D97: K-MHaS 로 학습한 모델 (INC_MODEL=kmhas) - 결과 파일 이름 끝에 _kmhas
MSUF = "_kmhas" if KM else ""
KGROUP = ["origin", "physical", "politics", "age", "gender", "race", "religion"]


def comment_flags(P, LAB):
    if "politics" in LAB:   # D97 옮기기: 무례 = 욕설 또는 집단 라벨 일곱, 불관용 = 집단 라벨 일곱
        g = [LAB.index(l) for l in KGROUP]; pr = LAB.index("profanity")
        return lambda t: (max(P[t][pr], max(P[t][i] for i in g)), max(P[t][i] for i in g)) if t in P else None
    inc = LAB.index("악플/욕설"); hate = [i for i, l in enumerate(LAB) if l not in ("clean", "악플/욕설")]
    return lambda t: (P[t][inc], max(P[t][i] for i in hate)) if t in P else None


def art_vals(S, L, edges, wbin):
    """S = (m×2) 점수 [무례, 불관용] · L 글자 수 → 기사 값"""
    S = np.asarray(S, float); n = len(S); pos = (np.arange(n) + .5) / n; pc = pos - pos.mean()
    b = np.clip(np.searchsorted(edges, L, side="right") - 1, 0, len(edges) - 2); w = wbin[b] if wbin is not None else np.ones(n)
    v = {}
    for j, a in enumerate(AXN):
        f = (S[:, j] >= .5).astype(float); v[a] = f.mean(); v[f"{a}_len"] = float((w * f).sum() / w.sum()); v[f"{a}_p"] = float(S[:, j].mean())
        v[f"{a}_t3"] = float((S[:, j] >= .3).mean()); v[f"{a}_t7"] = float((S[:, j] >= .7).mean()); v[f"{a}_sl"] = float(pc.dot(f - f.mean()) / pc.dot(pc))
        v[f"{a}_bins"] = [float(f[(pos >= q) & (pos < q + .1)].mean()) for q in np.arange(0, 1, .1)]
    return v


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    H = json.load(open(f"cache/hostile/labels{MSUF}.json", encoding="utf-8")); fl = comment_flags(H["p"], H["labels"]); CEN, sec = centroids()
    RA = []
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = sorted([c for c in r.get("comments", []) if ok(c)], key=lambda c: c["date"])
        if len(cs) < MINC or not sec.get(r["u"]): continue
        sc = [(fl(c["text"]), len(c["text"])) for c in cs]; sc = [z for z in sc if z[0]]
        if len(sc) >= MINC: RA.append((sec[r["u"]], np.array([z[0] for z in sc]), np.array([z[1] for z in sc])))
    LR = np.concatenate([z[2] for z in RA]); edges = np.unique(np.quantile(LR, np.linspace(0, 1, 11))); edges[-1] = np.inf
    ref_bin = np.histogram(np.clip(LR, 0, 1e9), bins=np.r_[edges[:-1], 1e12])[0] / len(LR)
    RV = [(s, art_vals(S, L, edges, None)) for s, S, L in RA]
    for (_, v), (_, S, L) in zip(RV, RA):
        for a in AXN: v[f"{a}_len"] = v[a]          # 보통 뉴스 = 기준 구성 그대로
    print(f"기준 기사 {len(RV)} · 글자 수 10 분위 경계 {edges[:-1].tolist()}")
    rg = np.random.default_rng([90, 0]); SS, SB, DL = {}, {}, {}
    for k in [a for a in AXN] + KEYS:
        SS[k], SB[k] = {}, {}
        for s in SEC:
            y = np.array([v[k] for z, v in RV if z == s]); y = y[np.isfinite(y)] if len(y) else y
            SS[k][s] = dict(n=int(len(y)), mean=float(y.mean()) if len(y) else None)
            SB[k][s] = np.array([y[rg.integers(0, len(y), len(y))].mean() for _ in range(NB)]) if len(y) >= 3 else None
        DL[k] = float(np.std([SS[k][s]["mean"] for s in SEC if SS[k][s]["mean"] is not None], ddof=1))

    def against(k, Y, w, rt):
        Y = Y[np.isfinite(Y)]; n = len(Y); TB = np.array([Y[rt.integers(0, n, n)].mean() for _ in range(NB)])
        use = [s for s in SEC if w[s] > 0 and SB[k][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
        ref = float(sum(wi * SS[k][s]["mean"] for wi, s in zip(ws, use))); RB = sum(wi * SB[k][s] for wi, s in zip(ws, use)); D = TB - RB
        lo, hi = float(np.quantile(D, .025)), float(np.quantile(D, .975))
        return dict(n=n, topic=float(Y.mean()), ref=ref, d=float(Y.mean() - ref), d_ci=[lo, hi], delta=DL[k], verdict=verdict(lo, hi, DL[k]))

    def block(X, rt):
        lab = [x["sec"] for x in X if x["sec"]]; w = {s: lab.count(s) / max(len(lab), 1) for s in SEC}
        res = {k: against(k, np.array([x["v"][k] for x in X]), w, rt) for k in list(AXN) + KEYS}
        for a in AXN:
            res[f"{a}_bins"] = np.nanmean([x["v"][f"{a}_bins"] for x in X], 0)
            vs = {res[a]["verdict"], res[f"{a}_len"]["verdict"]}; res[f"{a}_tag"] = "길이와 무관" if len(vs) == 1 else "길이 구성에 민감"
            vt = {res[a]["verdict"], res[f"{a}_t3"]["verdict"], res[f"{a}_t7"]["verdict"]}; res[f"{a}_thr"] = "문턱과 무관" if len(vt) == 1 else "문턱에 민감"
        return dict(n=len(X), mix=w, res=res)

    TOP = {}
    for T in order:
        d = topics.load()[T]["d"]; A = AX.J(T, "base")["articles"]; XI = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8"))
        want = {(x.get("u") or A[x["i"]].get("u")): x["i"] for x in XI}; E = topic_emb(T); raw = []
        for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
            x = json.loads(l); u = x.get("u")
            if u not in want or "comments" not in x: continue
            cs = sorted([c for c in x["comments"] if ok(c)], key=lambda c: c["date"])
            if len(cs) < MINC: continue
            sc = [(fl(c["text"]), len(c["text"])) for c in cs]; sc = [z for z in sc if z[0]]
            if len(sc) < MINC: continue
            e = E.get(u); es = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))] if e is not None else None
            raw.append(dict(i=want[u], u=u, sec=es, pol=is_pol(u, es), S=np.array([z[0] for z in sc]), L=np.array([z[1] for z in sc])))
        LT = np.concatenate([x["L"] for x in raw]); tb = np.histogram(np.clip(LT, 0, 1e9), bins=np.r_[edges[:-1], 1e12])[0] / len(LT); wbin = np.where(tb > 0, ref_bin / np.maximum(tb, 1e-12), 0)
        X = [dict(x, v=art_vals(x["S"], x["L"], edges, wbin)) for x in raw]
        rep = {"n": 0, "inc": 0, "intol": 0}; U = {x["u"] for x in raw}
        if os.path.exists(f"{d}/full_replies.jsonl"):
            for l in open(f"{d}/full_replies.jsonl", encoding="utf-8"):
                r = json.loads(l)
                if "error" in r or r.get("u") not in U: continue
                for z in r.get("replies") or []:
                    s = fl(z.get("text") or "") if ok(z) else None
                    if s: rep["n"] += 1; rep["inc"] += s[0] >= .5; rep["intol"] += s[1] >= .5
        rt = np.random.default_rng([90, zlib.crc32(T.encode())]); oth = [x for x in X if x["pol"] is False]; pol = [x for x in X if x["pol"]]
        o = dict(all=block(X, rt), oth=block(oth, rt) if len(oth) >= 5 else None, pol=block(pol, rt) if len(pol) >= 5 else None, len_mix=tb, replies=rep)
        o["judge"] = "oth" if o["oth"] else "all"; TOP[T] = o; r = o[o["judge"]]["res"]
        o["arts"] = [dict(i=x["i"], pol=x["pol"], inc=round(float(x["v"]["inc"]), 4), intol=round(float(x["v"]["intol"]), 4)) for x in X]   # 11/25 화면 '기사 하나하나' (판정에 안 씀)
        print(f"{T}: 판정 기사 {o[o['judge']]['n']} | " + " | ".join(f"{AXN[a]} {r[a]['topic']:.3f} vs {r[a]['ref']:.3f} {r[a]['verdict']} (길이 맞춤 {r[a+'_len']['verdict']}, {r[a+'_thr']}) 기울기 {r[a+'_sl']['topic']:+.3f} {r[a+'_sl']['verdict']}" for a in AXN)
              + f" | 답글 무례 {rep['inc'] / max(rep['n'], 1):.3f} 불관용 {rep['intol'] / max(rep['n'], 1):.3f}")
    HU = json.load(open(f"{SPLIT}/incivility_human{MSUF}.json", encoding="utf-8")) if os.path.exists(f"{SPLIT}/incivility_human{MSUF}.json") else None
    out = dict(D="D90", edges=edges[:-1], ref_len=ref_bin, n_ref=len(RV), topic=TOP, order=order, human=HU, delta=DL)
    json.dump(clean(tol(out)), open(f"{SPLIT}/incivility{MSUF}{SUF}.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    report(out, order)


def report(o, order):
    g = lambda v: f"{v:.3f}"; HU = o.get("human")
    st = {a: ("사람 대조 전" if not HU else ("통과" if HU["axes"][a]["pass"] else "탐색 (사람 대조 못 넘음)")) for a in AXN}
    L = ["# D90 무례 · 불관용 - 결과", "", f"`python pipeline/incivility.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [incivility.md](incivility.md) (결과 보기 전에 고정, 커밋 10fe486). 보통 뉴스 기사 {o['n_ref']}. 네 주제 = 개발용 (D65).", "",
         "**사람 대조: " + " · ".join(f"{AXN[a]} {st[a]}" for a in AXN) + "** - 통과 전에는 결론 문장에 쓰지 않음", "",
         "## 판정 - 정치 섹션 뺀 기사 (D87), 같은 섹션 구성 보통 뉴스 (D82)", "",
         "| 주제 | 판정 기사 | 무례 몫 주제 · 보통 뉴스 | 차이 [95%] | 판정 | 길이 맞춤 | 문턱 .3 · .7 | 불관용 몫 주제 · 보통 뉴스 | 차이 [95%] | 판정 | 길이 맞춤 | 문턱 .3 · .7 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for T in order:
        J = o["topic"][T][o["topic"][T]["judge"]]; r = J["res"]
        L.append(f"| {T} | {J['n']} ({'그 밖' if o['topic'][T]['judge'] == 'oth' else '모두'}) | " + " | ".join(
            f"{g(r[a]['topic'])} · {g(r[a]['ref'])} | {r[a]['d']:+.3f} [{r[a]['d_ci'][0]:+.3f}, {r[a]['d_ci'][1]:+.3f}] | **{r[a]['verdict']}** | {r[a+'_len']['verdict']} ({g(r[a+'_len']['topic'])}) | {r[a+'_t3']['verdict']} · {r[a+'_t7']['verdict']}" for a in AXN) + " |")
    L += ["", "## 시간 - 처음 → 끝 기울기 · 순서 10 칸 (판정 기사)", ""]
    for T in order:
        r = o["topic"][T][o["topic"][T]["judge"]]["res"]
        for a in AXN: L.append(f"- {T} {AXN[a]}: 기울기 {r[a+'_sl']['topic']:+.3f} (보통 뉴스 {r[a+'_sl']['ref']:+.3f}, {r[a+'_sl']['verdict']}) · 칸 " + " ".join(g(v) for v in r[a + "_bins"]))
    L += ["", "## 모든 기사 · 정치 기사만 · 답글 (보고만)", "", "| 주제 | 무리 | 기사 | 무례 · 판정 | 불관용 · 판정 |", "|---|---|---|---|---|"]
    for T in order:
        for nm in ("all", "pol"):
            J = o["topic"][T].get(nm)
            if J: r = J["res"]; L.append(f"| {T} | {'모두' if nm == 'all' else '정치'} | {J['n']} | {g(r['inc']['topic'])} {r['inc']['verdict']} | {g(r['intol']['topic'])} {r['intol']['verdict']} |")
        rp = o["topic"][T]["replies"]; L.append(f"| {T} | 답글 | 답글 {rp['n']} | {rp['inc'] / max(rp['n'], 1):.3f} | {rp['intol'] / max(rp['n'], 1):.3f} |")
    open(f"docs/incivility_report{MSUF}{SUF}.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
