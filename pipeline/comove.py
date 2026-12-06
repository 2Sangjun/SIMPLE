# -*- coding: utf-8 -*-
"""
칸 사이 물음 (11/19, D60 - 개발자 '좋아 그렇게 해보자'): 틀의 칸들이 시간에 따라 같이 움직이나 -> {SPLIT}/{주제}/comove.json · docs/comove_report.md

같은 시간창 값 (axes.art_time 과 같은 창 - 6 시간마다 그 시각 ±12 시간에 쓴 기사) 을 측정 둘씩 짝지어
  r = 쟁점 안 평균을 뺀 두 시간값의 상관 (쟁점 × 창 칸을 모음, 창 기사 수 무게, 두 값이 다 있는 칸만)
영분포 = 쟁점 안에서 기사 시각만 기사끼리 섞음 (한 번 섞은 시각을 모든 측정에 같이 씀) 200 번.
  기사 하나의 값들 (대화 · 엇갈림 …) 은 그대로 묶여 옮겨짐 → '같은 기사가 둘 다 높다' 는 연관은 영분포에도 남음.
  그래서 유의 = 기사 단위 연관으로 설명되는 것보다 시간상 더 같이 (반대로) 움직임. r0 = 영분포 평균 (기사 단위 연관만으로 기대되는 r).
p = 양쪽 (|r − r0| ≥ |r_null − r0|), 주제 안 모든 짝 BH 보정 q.
측정 = 기사마다 더할 수 있는 값이 있는 것: 관심 (기사당 댓글, log) · 대립 (기사 무게 편 판정) · 대화 · 엇갈림 · 이야기 다양성 · 공감 독점 · 공감 집중 · 보이는 댓글의 적대
손 값: 창 ±12 시간 · 6 시간 간격 · 창 기사 3 이상 (D57 · D58 과 같음) · 섞기 200 · q < .05. 선행 식 없음 (우리 설계) → 결과는 탐색
python pipeline/comove.py [주제 ...]
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX

SPLIT = AX.SPLIT; NR = 200; MINA = 3
NAMES = {"att": "댓글 관심 (기사당 댓글)", "con": "논쟁성", **AX.ART_T}
rng = np.random.default_rng(1)


def extra_stats(T, A, G):
    """관심 · 대립을 기사 합으로 (art_stats 와 같은 꼴): 관심 = (실제 댓글 수, 1) → log1p(평균), 대립 = 기사 무게 (가, 판정) → 4p(1−p)"""
    CMS = AX.cm_sample(T, A, G); out = {"att": {}, "con": {}}
    for q in G:
        I = [i for i, a in enumerate(A) if a.get("g") == q and a.get("h") is not None]
        if I: out["att"][q] = (np.array([A[i]["h"] for i in I], float), np.array([[A[i].get("rc") or 0, 1.0] for i in I]))
        by = {}
        for t_, w_, s_, i_, h_ in CMS[q]:
            if s_ in ("가", "나"): r = by.setdefault(i_, [h_, 0.0, 0.0]); r[1] += w_ * (s_ == "가"); r[2] += w_
        if by: out["con"][q] = (np.array([v[0] for v in by.values()], float), np.array([[v[1], v[2]] for v in by.values()]))
    return out


def fval(mid, S):
    with np.errstate(all="ignore"):
        if mid == "att": return np.log1p(S[..., 0] / S[..., 1])
        if mid == "con": p = S[..., 0] / S[..., 1]; return np.where(S[..., 1] >= 10, 4 * p * (1 - p), np.nan)
        return AX._fval(mid, S)


def series(ST, ts, perm=None):
    """측정마다 {쟁점: (값 [창], 기사 수 [창])}. perm = {쟁점: 기사 시각 섞기 함수}"""
    out = {}
    for mid, D in ST.items():
        out[mid] = {}
        for q, (H, S) in D.items():
            if perm is not None: H = perm[q](H)
            W = (np.abs(H[None, :] - ts[:, None]) <= AX.HALF).astype(np.float64); n = W.sum(1)
            v = fval(mid, W @ S); v[n < MINA] = np.nan; out[mid][q] = (v, n)
    return out


def corr(X, Y):
    """쟁점 안 평균을 뺀 무게 상관 (쟁점 × 창 칸 모음)"""
    xs, ys, ws = [], [], []
    for q in X:
        if q not in Y: continue
        (x, n1), (y, n2) = X[q], Y[q]; m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 4: continue
        w = np.minimum(n1, n2)[m]; x_, y_ = x[m], y[m]
        xs.append(x_ - np.average(x_, weights=w)); ys.append(y_ - np.average(y_, weights=w)); ws.append(w)
    if not xs: return np.nan, 0
    x, y, w = map(np.concatenate, (xs, ys, ws))
    d = np.sqrt((w * x * x).sum() * (w * y * y).sum())
    return (float((w * x * y).sum() / d) if d > 0 else np.nan), len(x)


def run(T):
    b = AX.J(T, "base"); A = b["articles"]; G = sorted({a["g"] for a in A if a.get("g") is not None})
    ts = np.asarray(AX.J(T, "axes")["time"]["t"], float)
    ST = {**extra_stats(T, A, G), **AX.art_stats(T, A, G)}
    ids = list(ST); pairs = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))]
    S0 = series(ST, ts); obs = {p: corr(S0[p[0]], S0[p[1]]) for p in pairs}
    # 기사 시각 섞기: 쟁점마다 기사 시각 목록 하나를 섞어 모든 측정에 같이 씀 (측정마다 기사 묶음이 조금 달라 시각 → 섞은 시각 사전으로)
    hs = {q: np.unique(np.concatenate([ST[m][q][0] for m in ids if q in ST[m]])) for q in G if any(q in ST[m] for m in ids)}
    null = {p: [] for p in pairs}
    for k in range(NR):
        mp = {q: dict(zip(h.tolist(), rng.permutation(h).tolist())) for q, h in hs.items()}
        perm = {q: (lambda H, M=mp[q]: np.array([M[x] for x in H.tolist()])) for q in hs}
        Sk = series(ST, ts, perm)
        for p in pairs: null[p].append(corr(Sk[p[0]], Sk[p[1]])[0])
    res = []
    for p in pairs:
        r, n = obs[p]; nl = np.array([x for x in null[p] if np.isfinite(x)])
        if not np.isfinite(r) or len(nl) < 50: continue
        r0 = float(nl.mean()); pv = float((1 + (np.abs(nl - r0) >= abs(r - r0)).sum()) / (1 + len(nl)))
        res.append({"a": p[0], "b": p[1], "r": round(r, 3), "r0": round(r0, 3), "lo0": round(float(np.quantile(nl, .025)), 3), "hi0": round(float(np.quantile(nl, .975)), 3), "n": n, "p": pv})
    o = sorted(range(len(res)), key=lambda i: res[i]["p"]); m = len(res); prev = 1
    for rank in range(m, 0, -1): i = o[rank - 1]; prev = min(prev, res[i]["p"] * m / rank); res[i]["q"] = round(prev, 4)
    out = {"D": "D60 칸 사이 (탐색)", "nr": NR, "names": NAMES, "pairs": res}
    json.dump(out, open(f"{SPLIT}/{T}/comove.json", "w", encoding="utf-8"), ensure_ascii=False)
    sig = [x for x in res if x["q"] < .05]
    print(f"{T}: 짝 {len(res)} · q<.05 {len(sig)}")
    for x in sorted(sig, key=lambda x: x["q"]): print(f"   {NAMES[x['a']]} ~ {NAMES[x['b']]}: r {x['r']:+.2f} (기사 연관만 {x['r0']:+.2f}) q {x['q']:.3f} 칸 {x['n']}")
    return out


def report(R):
    L = ["# 칸 사이 물음 - 틀의 칸들이 시간에 따라 같이 움직이나 (D60, 탐색)", "", "`python pipeline/comove.py` 가 만든다. 방법 = [comove.py](../pipeline/comove.py) 머리글. 결과는 탐색 - 선행 식 없는 우리 설계 · 측정 일부가 탐색 등급.", "",
         "r = 쟁점 안 시간 상관 · r0 = 기사 시각을 섞어도 남는 상관 (같은 기사가 둘 다 높아서 생기는 몫) · q = BH (주제 안 짝 전부). **r 과 r0 의 차이가 시간상 동행**", ""]
    for T, o in R.items():
        sig = sorted([x for x in o["pairs"] if x["q"] < .05], key=lambda x: x["q"])
        L += [f"## {T} - 짝 {len(o['pairs'])} 중 q < .05 {len(sig)}", ""]
        if sig:
            L += ["| 짝 | r | r0 (섞어도 남는 몫) | q | 칸 |", "|---|---|---|---|---|"]
            L += [f"| {NAMES[x['a']]} ~ {NAMES[x['b']]} | {x['r']:+.2f} | {x['r0']:+.2f} [{x['lo0']:+.2f}, {x['hi0']:+.2f}] | {x['q']:.3f} | {x['n']} |" for x in sig]
        L.append("")
    open("docs/comove_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    order = sys.argv[1:] or json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    R = {T: run(T) for T in order}
    if not sys.argv[1:]: report(R)
