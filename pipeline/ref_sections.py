# -*- coding: utf-8 -*-
"""
D82 같은 섹션 구성의 보통 뉴스와 견주기 (설계 docs/ref_sections.md, 결과 보기 전에 고정해 커밋 6adb4b6) -> {SPLIT}/ref_sections.json · docs/ref_sections_report.md   (요청 없음, LLM 없음)

1. 주제 기사 섹션 = 기준 말뭉치 섹션 중심 (bge 본문, 단위 벡터 평균) 에 코사인 최근접. 지방선거 sid 100 ~ 105 로 정확도
2. 같은 구성 기준 = Σ w_s · (섹션 s 기준 기사 평균), 주제 = 기사 평균, 차이 = 짝지은 다시 뽑기 200 의 95%
3. 판단: 0 을 안 걸침 → 높음 / 낮음 · 걸치고 구간이 ±δ 안 → 같은 자리 · 그 밖 → 아직 모름 (δ = 섹션 여섯 평균의 표준편차)
python pipeline/ref_sections.py   (curves.py · ref_levels.py 다음)
"""
import json, os, re, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import MINC, NB, clean
from curves import level, slope
from ref_levels import ref_articles, REF

SPLIT = AX.SPLIT
SEC = ["정치", "경제", "사회", "생활/문화", "세계", "IT/과학"]; SID = {"100": "정치", "101": "경제", "102": "사회", "103": "생활/문화", "104": "세계", "105": "IT/과학"}
MET = ["M1", "M2", "lv.rep", "lv.draw", "lv.host", "sl.time.rep", "sl.time.host", "sl.rank.rep", "sl.rank.host"]


def unit(X): return X / np.linalg.norm(X, axis=-1, keepdims=True)


def centroids():
    sec = {json.loads(l)["u"]: json.loads(l)["sec"] for l in open(f"{REF}/articles.jsonl", encoding="utf-8")}
    body = {}
    for l in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if x.get("text"): body[x["text"]] = x["u"]
    za = np.load(f"{REF}/bge_article.npz", allow_pickle=True); C = {s: [] for s in SEC}
    for k, v in zip(za["keys"], za["emb"]):
        s = sec.get(body.get(str(k)))
        if s in C: C[s].append(v)
    return np.stack([unit(unit(np.asarray(C[s], "float32")).mean(0)) for s in SEC]), sec


def topic_emb(T):
    import topics
    d = topics.load()[T]["d"]; za = np.load(f"{d}/bge_article.npz", allow_pickle=True); ak = za["urls"] if "urls" in za.files else za["keys"]
    return {str(u): v for u, v in zip(ak, za["emb"])}


def ref_values(sec):
    """기준 말뭉치 기사마다 비교 값 (D80 과 같은 계산) + 섹션"""
    out = []
    for A in ref_articles():
        v = {"M1": A["M1"], "M2": A["M2"]}
        for f in ("rep", "draw", "host"):
            y = A[f][np.isfinite(A[f])]; v["lv." + f] = level(f, y)[0] if len(y) >= (10 if f == "draw" else MINC) else np.nan
        for ax in ("time", "rank"):
            for f in ("rep", "host"):
                m = np.isfinite(A[f]); r = slope(A["ax"][ax][m], A[f][m], f == "rep") if m.sum() >= MINC else None; v[f"sl.{ax}.{f}"] = r[0] if r else np.nan
        out.append((sec.get(A["u"]), v))
    return out


def tval(x, k):
    if k in ("M1", "M2"): return x["v"].get(k)
    cv = x.get("cv") or {}
    if k.startswith("lv."): return (cv.get("lv", {}).get(k[3:]) or {}).get("v")
    _, ax, f = k.split("."); return ((cv.get("sl", {}).get(ax) or {}).get(f) or {}).get("v")


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    CEN, sec = centroids(); RV = ref_values(sec); print(f"기준 기사 (댓글 {MINC} 이상) {len(RV)} · 섹션별 " + " · ".join(f"{s} {sum(1 for z in RV if z[0] == s)}" for s in SEC))
    rg = np.random.default_rng([82, 0]); SS, SB, DELTA = {}, {}, {}
    for k in MET:
        SS[k], SB[k] = {}, {}
        for s in SEC:
            y = np.array([v[k] for z, v in RV if z == s and v[k] is not None and np.isfinite(v[k])])
            B = np.array([y[rg.integers(0, len(y), len(y))].mean() for _ in range(NB)]) if len(y) >= 3 else None
            SS[k][s] = dict(n=int(len(y)), mean=float(y.mean()) if len(y) else None, ci=[float(np.quantile(B, .025)), float(np.quantile(B, .975))] if B is not None else None); SB[k][s] = B
        ms = [SS[k][s]["mean"] for s in SEC if SS[k][s]["mean"] is not None]; DELTA[k] = float(np.std(ms, ddof=1))
    # 1. 분류 검사 (지방선거 sid)
    valid = {}
    for T in order:
        E = topic_emb(T); base = AX.J(T, "base")["articles"]; ok = 0; n = 0; conf = {}
        for a in base:
            m = re.search(r"sid=(\d+)", a.get("u") or ""); e = E.get(a.get("u"))
            if not m or m.group(1) not in SID or e is None: continue
            p = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))]; t = SID[m.group(1)]; n += 1; ok += p == t; conf.setdefault(t, {}).setdefault(p, 0); conf[t][p] += 1
        if n: valid[T] = dict(n=n, acc=ok / n, confusion=conf); print(f"분류 검사 {T}: sid 있는 기사 {n} · 정확도 {ok / n:.2f} · {conf}")
    # 2 · 3. 주제마다
    TOP = {}
    for T in order:
        E = topic_emb(T); X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); rt = np.random.default_rng([82, zlib.crc32(T.encode())])
        lab = {}
        for x in X:
            e = E.get(x.get("u"))
            if e is not None: lab[x["i"]] = SEC[int(np.argmax(CEN @ unit(np.asarray(e, "float32"))))]
        w = {s: sum(1 for v in lab.values() if v == s) / max(len(lab), 1) for s in SEC}
        cmp = {}
        for k in MET:
            y = np.array([tval(x, k) for x in X if tval(x, k) is not None], float); y = y[np.isfinite(y)]
            if len(y) < 5: continue
            TB = np.array([y[rt.integers(0, len(y), len(y))].mean() for _ in range(NB)])
            use = [s for s in SEC if w[s] > 0 and SB[k][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
            ref = float(sum(wi * SS[k][s]["mean"] for wi, s in zip(ws, use))); RB = sum(wi * SB[k][s] for wi, s in zip(ws, use))
            D = TB - RB; lo, hi = float(np.quantile(D, .025)), float(np.quantile(D, .975)); dl = DELTA[k]
            verdict = "높음" if lo > 0 else "낮음" if hi < 0 else "같은 자리" if max(abs(lo), abs(hi)) < dl else "아직 모름"
            cmp[k] = dict(topic=float(y.mean()), topic_ci=[float(np.quantile(TB, .025)), float(np.quantile(TB, .975))], ref=ref, ref_ci=[float(np.quantile(RB, .025)), float(np.quantile(RB, .975))],
                          d=float(y.mean() - ref), d_ci=[lo, hi], delta=dl, verdict=verdict, n=int(len(y)))
        TOP[T] = dict(mix=w, n_cls=len(lab), compare=cmp)
        print(f"{T}: 섹션 구성 " + " · ".join(f"{s} {100 * w[s]:.0f}%" for s in SEC if w[s] >= .03) + " | " + " · ".join(f"{k} {cmp[k]['verdict']}" for k in cmp))
    json.dump(clean(dict(D="D82", sections=SEC, sec_stats=SS, delta=DELTA, topic=TOP, valid=valid, n_ref=len(RV), order=order)), open(f"{SPLIT}/ref_sections.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(SS, DELTA, TOP, valid, order, len(RV))


def report(SS, DELTA, TOP, valid, order, n):
    f = lambda v: "—" if v is None else f"{v:+.4f}"
    L = ["# D82 같은 섹션 구성의 보통 뉴스와 견주기 결과", "", f"`python pipeline/ref_sections.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [ref_sections.md](ref_sections.md) (결과 보기 전에 고정, 커밋 6adb4b6). 기준 = 기준 말뭉치 v2 댓글 30 이상 기사 {n}.", "",
         "## 분류 검사 (네이버 섹션 번호가 있는 기사)", ""]
    for T, v in valid.items(): L.append(f"- {T}: 기사 {v['n']} · 정확도 {v['acc']:.2f} · 혼동 (참 → 붙인 섹션) {json.dumps(v['confusion'], ensure_ascii=False)}")
    L += ["", "## 주제의 섹션 구성 (D70 기사, 임베딩 최근접 중심)", "", "| 주제 | " + " | ".join(SEC) + " |", "|---|" + "---|" * len(SEC)]
    for T in order: L.append(f"| {T} | " + " | ".join(f"{100 * TOP[T]['mix'][s]:.0f}%" for s in SEC) + " |")
    L += ["", "## 섹션 자 (기사 평균 [95%] · 기사 수) 와 δ (섹션 평균의 표준편차)", "", "| 값 | " + " | ".join(SEC) + " | δ |", "|---|" + "---|" * (len(SEC) + 1)]
    for k in MET: L.append(f"| {k} | " + " | ".join(f"{f(SS[k][s]['mean'])} (n {SS[k][s]['n']})" for s in SEC) + f" | {DELTA[k]:.4f} |")
    L += ["", "## 주제 − 같은 구성 기준 → 판단", "", "| 값 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for k in MET: L.append(f"| {k} | " + " | ".join((lambda c: f"{f(c['d'])} [{f(c['d_ci'][0])}, {f(c['d_ci'][1])}] **{c['verdict']}**" if c else "—")(TOP[T]['compare'].get(k)) for T in order) + " |")
    L += ["", "판단: 높음 / 낮음 = 차이 구간이 0 을 안 걸침 · 같은 자리 = 걸치지만 구간 전체가 ±δ 안 (차이가 있어도 보통 뉴스 섹션끼리 차이보다 작음) · 아직 모름 = 구간이 ±δ 를 넘음. M1 은 log 시간.", ""]
    open("docs/ref_sections_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
