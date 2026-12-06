# -*- coding: utf-8 -*-
"""
D87 정치 섹션 댓글 정책 (2026-03-19 ~, 최신순만) 의 몫 가르기 (설계 docs/policy_split.md, 결과 보기 전에 고정해 커밋 86c4b7f)
-> {SPLIT}/policy_split.json · docs/policy_split_report.md   (요청 없음, LLM 없음)

같은 주제 안 정치 vs 그 밖 (두 무리 기사 30 이상): 지니 · 공감 평균 위치 (voices.json) · 도착 q50 (arrival.json), 차이 = 다시 뽑기 200 의 95 %.
보통 뉴스 정책 전 · 후 차이의 차이 (보고만).
python pipeline/policy_split.py   (voices.py · arrival.py 다음)
"""
import json, os, re, sys, zlib
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
import voices as VO

SPLIT = AX.SPLIT; MIN_G = 30; CUT = datetime(2026, 3, 19)
VALS = [("gini", "결집 지니", -1), ("wp", "누적 이익 공감 평균 위치", +1), ("q50", "도착 q50 (log 시간)", 0)]   # 예측 방향 (정치 − 그 밖), 0 = 보고만


def boot_diff(a, b, rg):
    B = [a[rg.integers(0, len(a), len(a))].mean() - b[rg.integers(0, len(b), len(b))].mean() for _ in range(NB)]
    return float(a.mean() - b.mean()), [float(np.quantile(B, .025)), float(np.quantile(B, .975))]


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    VJ = json.load(open(f"{SPLIT}/voices.json", encoding="utf-8")); AJ = json.load(open(f"{SPLIT}/arrival.json", encoding="utf-8"))
    CEN, sec = centroids(); TOP = {}
    for T in order:
        A = AX.J(T, "base")["articles"]; E = topic_emb(T); rg = np.random.default_rng([87, zlib.crc32(T.encode())])
        q50 = {a["i"]: a["q50"] for a in AJ["topic"][T]["arts"]}; rows = []; agree = [0, 0]
        for a in VJ["topic"][T]["arts"]:
            u = A[a["i"]].get("u") or ""; m = re.search(r"sid=(\d+)", u); e = E.get(u)
            emb = None if e is None else SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))] == "정치"
            if m and m.group(1) in ("100", "101", "102", "103", "104", "105"):
                pol, src = m.group(1) == "100", "sid"
                if emb is not None: agree[0] += 1; agree[1] += emb == pol
            elif emb is not None: pol, src = emb, "emb"
            else: continue
            rows.append(dict(i=a["i"], pol=pol, src=src, gini=a["gini"], wp=a["wp"], q50=q50.get(a["i"])))
        npol = sum(r["pol"] for r in rows); noth = len(rows) - npol
        o = dict(n_pol=npol, n_oth=noth, n_sid=sum(r["src"] == "sid" for r in rows), sid_emb_agree=agree, used=npol >= MIN_G and noth >= MIN_G, vals={}, oth_i=[r["i"] for r in rows if not r["pol"]])
        if o["used"]:
            for k, nm, pr in VALS:
                p = np.array([r[k] for r in rows if r["pol"] and r[k] is not None]); q = np.array([r[k] for r in rows if not r["pol"] and r[k] is not None])
                d, ci = boot_diff(p, q, rg)
                o["vals"][k] = dict(pol=float(p.mean()), oth=float(q.mean()), d=d, d_ci=ci, pred=pr, hit=(ci[1] < 0) if pr < 0 else (ci[0] > 0) if pr > 0 else None)
        TOP[T] = o
        print(f"{T}: 정치 {npol} · 그 밖 {noth} (sid {o['n_sid']}, sid-임베딩 일치 {agree[1]}/{agree[0]})" + (" | " + " · ".join(f"{nm} {v['pol']:.3f} vs {v['oth']:.3f} 차이 {v['d']:+.3f} [{v['d_ci'][0]:+.3f}, {v['d_ci'][1]:+.3f}]{'' if v['hit'] is None else ' 예측 맞음' if v['hit'] else ' 예측 아님'}" for (k, nm, _), v in zip(VALS, o["vals"].values())) if o["used"] else " | 대상 아님"))
    used = [T for T in order if TOP[T]["used"]]
    hit = all(TOP[T]["vals"]["gini"]["hit"] and TOP[T]["vals"]["wp"]["hit"] for T in used) and len(used) >= 2
    part = any(TOP[T]["vals"][k]["hit"] for T in used for k in ("gini", "wp"))
    decision = "정책 몫 있음" if hit else "가르지 못함" if part else "정책 몫 안 보임"
    # 보통 뉴스 차이의 차이 (보고만)
    pub = {}
    for l in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if x.get("published"): pub[x["u"]] = datetime.fromisoformat(str(x["published"])[:19])
    R = [(sec.get(u) == "정치", pub[u] >= CUT, VO.art_vals(L)) for u, L in VO.ref_load() if u in pub and sec.get(u)]
    rg = np.random.default_rng([87, 0]); did = {}
    for k in ("gini", "wp"):
        G = {(p, a): np.array([v[k] for pp, aa, v in R if pp == p and aa == a]) for p in (True, False) for a in (True, False)}
        bm = lambda y: y[rg.integers(0, len(y), len(y))].mean()
        B = [(bm(G[True, True]) - bm(G[True, False])) - (bm(G[False, True]) - bm(G[False, False])) for _ in range(NB)]
        did[k] = dict(n={f"{'정치' if p else '그 밖'} {'후' if a else '전'}": int(len(G[p, a])) for p in (True, False) for a in (True, False)},
                      mean={f"{'정치' if p else '그 밖'} {'후' if a else '전'}": float(G[p, a].mean()) for p in (True, False) for a in (True, False)},
                      did=float((G[True, True].mean() - G[True, False].mean()) - (G[False, True].mean() - G[False, False].mean())), ci=[float(np.quantile(B, .025)), float(np.quantile(B, .975))])
        print(f"보통 뉴스 {k}: " + " · ".join(f"{a} {did[k]['mean'][a]:.3f} (n {did[k]['n'][a]})" for a in did[k]["n"]) + f" | 차이의 차이 {did[k]['did']:+.3f} [{did[k]['ci'][0]:+.3f}, {did[k]['ci'][1]:+.3f}]")
    print("판단:", decision)
    out = dict(D="D87", topic=TOP, used=used, decision=decision, ref_did=did, order=order)
    json.dump(clean(out), open(f"{SPLIT}/policy_split.json", "w", encoding="utf-8"), ensure_ascii=False)
    L = ["# D87 정치 섹션 댓글 정책의 몫 - 결과", "", "`python pipeline/policy_split.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [policy_split.md](policy_split.md) (결과 보기 전에 고정, 커밋 86c4b7f).", "",
         f"**판단: {decision}** (규칙: 두 주제 모두 지니 차이 < 0 그리고 평균 위치 차이 > 0)", "", "## 같은 주제 안 정치 vs 그 밖 (차이 = 정치 − 그 밖, 95 %)", "",
         "| 주제 | 정치 · 그 밖 (sid) | " + " | ".join(nm for _, nm, _ in VALS) + " |", "|---|---|" + "---|" * len(VALS)]
    for T in order:
        o = TOP[T]
        if not o["used"]: L.append(f"| {T} | {o['n_pol']} · {o['n_oth']} | 대상 아님 (기사 {MIN_G} 미만) |" + " |" * (len(VALS) - 1)); continue
        L.append(f"| {T} | {o['n_pol']} · {o['n_oth']} ({o['n_sid']}, 임베딩 일치 {o['sid_emb_agree'][1]}/{o['sid_emb_agree'][0]}) | " + " | ".join(
            f"{v['pol']:.3f} · {v['oth']:.3f} → {v['d']:+.3f} [{v['d_ci'][0]:+.3f}, {v['d_ci'][1]:+.3f}]{'' if v['hit'] is None else ' ✓' if v['hit'] else ' ✗'}" for v in o["vals"].values()) + " |")
    L += ["", "✓ = 예측 (정치가 지니 낮음 · 평균 위치 뒤) 대로 구간이 0 을 안 걸침 · 도착은 보고만", "", "## 보통 뉴스 정책 전 · 후 차이의 차이 (보고만 - 정치 후 기사 적음)", ""]
    for k, v in did.items(): L.append(f"- {k}: " + " · ".join(f"{a} {v['mean'][a]:.3f} (n {v['n'][a]})" for a in v["n"]) + f" → 차이의 차이 {v['did']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    open("docs/policy_split_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
