# -*- coding: utf-8 -*-
"""
D84 다섯 갈래의 정체 - 요인 적재 (설계 docs/factor_structure.md, 결과 보기 전에 고정해 커밋 1f17e78) -> {SPLIT}/factor_structure.json · docs/factor_structure_report.md   (요청 없음, LLM 없음)

D83 평행 분석과 같은 자료 (주제 평균 뺀 기사 값 14 변수, 빈 칸 없는 기사) · k = D83 의 갈래 수 · 주축 요인 분해 + promax (κ 4)
실림 |적재| ≥ .32 · 안정성 = 기사 다시 뽑기 500 · 터커 일치 가운데값 ≥ .85
python pipeline/factor_structure.py   (indicator_audit.py 다음)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import linear_sum_assignment
import axes as AX
import indicator_audit as IA

SPLIT = AX.SPLIT; SAL = .32; STAB = .85; NB = 500; KAPPA = 4
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 변수 → (화면 지표 id, 측면, 이름)
def vinfo(v):
    if v.startswith("sl."):
        _, ax, f = v.split("."); sid = "sl." + f
        return sid, IA.IND[sid][0], IA.IND[sid][1] + (" (경과 시간)" if ax == "time" else " (도착 분위)")
    sid = {"A2": "A2.lv", "A3": "A3.lv", "A4": "A4.lv"}.get(v, v)
    return sid, IA.IND[sid][0], IA.IND[sid][1]


def data():
    J = IA.J; order = J("meta.json")["order"]; AI = J("article_index.json")
    VARS = ["M1", "M2", "lv.rep", "lv.draw", "lv.host", "lv.side"] + [f"sl.{ax}.{f}" for ax in IA.AXS for f in ("rep", "draw", "host")] + ["A2", "A3", "A4"]
    D = []
    for T in order:
        R = IA.art_values(T, AI); X = np.array([[r[k] for k in VARS] for r in R], float)
        D.append(X - np.nanmean(X, axis=0, keepdims=True))
    X = np.vstack(D)
    keep = [k for i, k in enumerate(VARS) if np.isfinite(X[:, i]).mean() >= .5]
    Xc = X[:, [VARS.index(k) for k in keep]]; return keep, Xc[np.isfinite(Xc).all(1)]


def paf(R, k, it=500, tol=1e-6):
    h2 = np.clip(1 - 1 / np.diag(np.linalg.inv(R)), .005, .995)
    for _ in range(it):
        Rr = R.copy(); np.fill_diagonal(Rr, h2)
        e, V = np.linalg.eigh(Rr); o = np.argsort(e)[::-1][:k]
        L = V[:, o] * np.sqrt(np.maximum(e[o], 0)); nh = np.clip((L ** 2).sum(1), .005, .995)
        if np.abs(nh - h2).max() < tol: h2 = nh; break
        h2 = nh
    return L


def varimax(L, it=1000, tol=1e-8):
    h = np.sqrt((L ** 2).sum(1, keepdims=True)); A = L / h; p, k = A.shape; Tm = np.eye(k); d = 0
    for _ in range(it):
        B = A @ Tm; u, s, vt = np.linalg.svd(A.T @ (B ** 3 - B @ np.diag((B ** 2).sum(0)) / p))
        Tm = u @ vt; dn = s.sum()
        if dn < d * (1 + tol): break
        d = dn
    return Tm


def promax(L, kappa=KAPPA):
    Tv = varimax(L); Lv = L @ Tv
    h = np.sqrt((Lv ** 2).sum(1, keepdims=True)); P = (Lv / h); Q = P * np.abs(P) ** (kappa - 1)
    U = np.linalg.lstsq(Lv, Q * h, rcond=None)[0]
    U = U @ np.diag(np.sqrt(np.diag(np.linalg.inv(U.T @ U))))
    Tt = Tv @ U; Pat = L @ Tt; Ti = np.linalg.inv(Tt); Phi = Ti @ Ti.T
    s = np.sign(Pat.sum(0)); s[s == 0] = 1; Pat = Pat * s; Phi = Phi * np.outer(s, s)
    o = np.argsort(-(Pat ** 2).sum(0)); return Pat[:, o], Phi[np.ix_(o, o)]


def efa(X, k):
    return promax(paf(np.corrcoef(X, rowvar=False), k))


def assign(P):
    out = []
    for row in P:
        a = np.abs(row); s = [int(j) for j in np.where(a >= SAL)[0]]
        out.append(dict(f=int(np.argmax(a)) if s else None, sal=s))
    return out


def tucker(A, B):
    return (A.T @ B) / np.sqrt(np.outer((A ** 2).sum(0), (B ** 2).sum(0)))


def main():
    V, X = data(); n = len(X); k = json.load(open(f"{SPLIT}/indicator_audit.json", encoding="utf-8"))["pa"]["k"]
    P, Phi = efa(X, k); h2 = (paf(np.corrcoef(X, rowvar=False), k) ** 2).sum(1); A0 = assign(P)
    rg = np.random.default_rng(84); cong = [[] for _ in range(k)]; same = np.zeros(len(V))
    for _ in range(NB):
        Pb, _ = efa(X[rg.integers(0, n, n)], k); C = tucker(P, Pb)
        r, c = linear_sum_assignment(-np.abs(C)); Pb = Pb[:, c] * np.sign(C[r, c])
        for j in range(k): cong[j].append(abs(C[r[j], c[j]]))
        Ab = assign(Pb); same += [a["f"] == b["f"] for a, b in zip(A0, Ab)]
    cm = [float(np.median(z)) for z in cong]
    F = []
    for j in range(k):
        mem = [V[i] for i in range(len(V)) if j in A0[i]["sal"]]
        asp = sorted({vinfo(v)[1] for v in mem}); art = [v in ("A2", "A3", "A4") for v in mem]
        lab = ("측면 " + asp[0] + " 의 갈래" if len(asp) == 1 else "측면 겹침: " + " · ".join(asp)) if mem else "실린 지표 없음"
        side = "보도 쪽" if mem and all(art) else "반응 쪽" if mem and not any(art) else "섞임"
        F.append(dict(i=j + 1, members=mem, aspects=asp, label=lab, side=side, cong=cm[j], stable=cm[j] >= STAB, ss=float((P[:, j] ** 2).sum())))
    IND = {}
    for i, v in enumerate(V):
        sid, asp, nm = vinfo(v); a = A0[i]
        IND[v] = dict(sid=sid, aspect=asp, name=nm, load=P[i].tolist(), h2=float(h2[i]), f=None if a["f"] is None else a["f"] + 1,
                      cross=len(a["sal"]) > 1, alone=a["f"] is None, same=float(same[i] / NB))
    SENS = {}
    for kk in (k - 1, k + 1):
        Pk, _ = efa(X, kk); SENS[kk] = {v: (None if a["f"] is None else a["f"] + 1) for v, a in zip(V, assign(Pk))}
    # 화면 지표 id → 안정한 갈래 번호 (기울기는 축 둘을 모음)
    tag = {}
    for v, o in IND.items():
        if o["f"] and F[o["f"] - 1]["stable"]: tag.setdefault(o["sid"], set()).add(o["f"])
        else: tag.setdefault(o["sid"], set())
    res = dict(D="D84", n=n, k=k, vars=V, phi=Phi.tolist(), factors=F, indicators=IND, sens={str(a): b for a, b in SENS.items()},
               tag={s: sorted(t) for s, t in tag.items()}, thresholds=dict(salient=SAL, stable=STAB, boot=NB, kappa=KAPPA))
    json.dump(res, open(f"{SPLIT}/factor_structure.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    report(res); print(f"기사 {n} · k {k}")
    for f in F: print(f["i"], f["label"], f["side"], round(f["cong"], 2), f["members"])


def report(res):
    F, I, k = res["factors"], res["indicators"], res["k"]
    L = ["# D84 결과 - 다섯 갈래의 정체", "", f"설계 = [factor_structure.md](factor_structure.md) (결과 보기 전 고정). 자료 = D83 과 같은 기사 {res['n']:,} · 변수 {len(res['vars'])} · k = {k}. 네 주제 = 개발용 (D65).", "",
         "## 갈래", "", "| 갈래 | 실린 지표 (|적재| ≥ .32) | 읽기 | 쪽 | 안정성 (터커 가운데값) |", "|---|---|---|---|---|"]
    for f in F:
        mem = ", ".join(f"{I[v]['name']} ({I[v]['load'][f['i'] - 1]:+.2f})" for v in f["members"]) or "-"
        L.append(f"| {f['i']} | {mem} | {f['label']} | {f['side']} | {f['cong']:.2f} {'안정' if f['stable'] else '**불안정**'} |")
    L += ["", "## 지표마다", "", "| 지표 | 측면 | 주 갈래 | 걸침 | 공통성 h² | 다시 뽑기에서 같은 갈래 | " + " | ".join(f"갈래 {j + 1}" for j in range(k)) + " |", "|---|---|---|---|---|---|" + "---|" * k]
    for v, o in I.items():
        L.append(f"| {o['name']} | {o['aspect']} | {o['f'] or '홀로'} | {'걸침' if o['cross'] else ''} | {o['h2']:.2f} | {o['same']:.0%} | " + " | ".join((f"**{x:+.2f}**" if abs(x) >= SAL else f"{x:+.2f}") for x in o["load"]) + " |")
    L += ["", "## 갈래 사이 상관 (promax)", "", "| | " + " | ".join(str(j + 1) for j in range(k)) + " |", "|---|" + "---|" * k]
    L += [f"| {i + 1} | " + " | ".join(f"{x:+.2f}" for x in row) + " |" for i, row in enumerate(res["phi"])]
    L += ["", "## 민감도 (k ± 1, 보고만)", "", "| 지표 | k = " + " | k = ".join([str(k - 1), str(k), str(k + 1)]) + " |", "|---|---|---|---|"]
    for v, o in I.items(): L.append(f"| {o['name']} | {res['sens'][str(k - 1)][v] or '홀로'} | {o['f'] or '홀로'} | {res['sens'][str(k + 1)][v] or '홀로'} |")
    L += ["", "갈래 번호는 k 마다 따로 매김 (적재 제곱합 순) - 같은 번호가 같은 갈래라는 뜻 아님, 함께 묶이는 지표가 같은지를 봄.", ""]
    open(os.path.join(ROOT, "docs", "factor_structure_report.md"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
