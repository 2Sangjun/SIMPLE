# -*- coding: utf-8 -*-
"""
파급력 · 복잡도 정의 점검 (12/03, 개발용 - 규칙 안 바꿈, 후보 비교만). 이슈 16개.
새 정의: 파급력 = 이슈가 얼마나 다양한 주제로 번졌나 (기사, 밖으로) · 복잡도 = 이슈를 구성하는 데 얼마나 다양한 관점이 있나 (댓글, 안에서).
후보
 파급력: cur = R̄ × 흩어짐 (D102, 현재) · Rbar = R 평균 · far = 사건에서 먼 기사 몫 (R > 모든 이슈 기사 R 중앙값) · sec = 섹션 실효 개수 (exp 엔트로피, URL sid · 없으면 섹션 중심 가장 가까운 것)
 복잡도: cur = 이어짐 (D107, 현재) · raw = 댓글끼리 평균 1−cos · res = 자기 기사 방향을 뺀 댓글끼리 평균 1−cos · within = 같은 기사 아래 댓글끼리 평균 1−cos (기사 주제 통제, 기사 10 댓글 이상)
 댓글 = 1 단 · 20 자 이상 · bge-m3 (D121 과 같은 거르기). 댓글 후보는 이슈마다 N 개 뽑아 (복원 없음) 재서 크기를 같게.
점검: 크기 의존 (기사 · 댓글 수와 순위상관) · 반분 신뢰도 (기사 반으로 가른 두 값의 이슈 간 Spearman → Spearman-Brown) · 후보끼리 · 참여도 · 갈등과의 상관 · 주제별 평균
python pipeline/multiview_spread_cx_check.py -> docs/spread_complexity_check_report.md
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import topics
import multiview_issue as MI
import multiview_resolution as MR
from multiview_raw import rows, ok
from ref_sections import SEC, centroids

N = 150; NSPLIT = 30; DRAWS = 10; WMIN = 10; WCAP = 30; NA = 24; NL = 100; LB = (40, 150)   # NA = 기사 쌍거리용 기사 수 (반분 기사 수 최소 24) · NL / LB = 길이 띠 (40 ~ 150 자) 안 댓글 수
rg = np.random.default_rng(1203); RA = np.random.default_rng(12031)


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); m = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0]) if m.sum() >= 5 else float("nan")


def load_comments(ts, rowmap, X):
    """row -> (임베딩 (n,d) 정규화, 글자 수)"""
    CE = {}
    for T in ts:
        d = topics.load()[T]["d"]; p = f"{d}/bge_comment_full.npz"
        if not os.path.exists(p): continue
        z = np.load(p, allow_pickle=True); E = {str(k): j for j, k in enumerate(z["keys"])}; Z = z["emb"]
        for x in rows(f"{d}/full_comments.jsonl"):
            i = rowmap.get(x.get("u", "").split("?")[0])
            if i is None or i in CE: continue
            V = []; Ls = []
            for c in x.get("comments", []):
                if (c.get("level") or 1) not in (1, "1") or not ok(c) or len(c["text"]) < 20: continue
                j = E.get(c["text"])
                if j is None: continue
                v = Z[j].astype("float32"); V.append(v / np.linalg.norm(v)); Ls.append(len(c["text"]))
            if V: CE[i] = (np.array(V), np.array(Ls))
    return CE


def pdist_mean(V):
    n = len(V); s = V.sum(0); return 1 - (float(s @ s) - n) / (n * (n - 1))


def cm_metrics(rws, CE, X, r):
    """댓글 후보 세 값. 댓글이 N 개 미만이면 None"""
    have = [i for i in rws if i in CE]; tot = sum(len(CE[i][0]) for i in have)
    if tot < N: return None
    out = {"raw": [], "res": [], "len": []}
    A = np.concatenate([CE[i][0] for i in have]); Ar = np.concatenate([np.repeat(X[i][None], len(CE[i][0]), 0) for i in have]); Ln = np.concatenate([CE[i][1] for i in have])
    for _ in range(DRAWS):
        s = r.choice(len(A), N, replace=False); V = A[s]
        out["raw"].append(pdist_mean(V)); out["len"].append(float(Ln[s].mean()))
        R = V - (V * Ar[s]).sum(1, keepdims=True) * Ar[s]; R /= np.linalg.norm(R, axis=1, keepdims=True); out["res"].append(pdist_mean(R))
    bd = (Ln >= LB[0]) & (Ln <= LB[1]); rl = None
    if bd.sum() >= NL:
        a2, r2 = A[bd], Ar[bd]; z = []
        for _ in range(DRAWS):
            s = r.choice(len(a2), NL, replace=False); V = a2[s]; R = V - (V * r2[s]).sum(1, keepdims=True) * r2[s]; R /= np.linalg.norm(R, axis=1, keepdims=True); z.append(pdist_mean(R))
        rl = float(np.mean(z))
    w = []
    for i in have:
        n = len(CE[i][0])
        if n < WMIN: continue
        V = CE[i][0][r.choice(n, min(n, WCAP), replace=False)]; w.append(pdist_mean(V))
    return {"raw": float(np.mean(out["raw"])), "res": float(np.mean(out["res"])), "len": float(np.mean(out["len"])), "within": float(np.mean(w)) if len(w) >= 3 else None, "resL": rl}


def sp_metrics(pos, idx, D, sec, rmed):
    """기사 후보 네 값. pos = idx 안 위치"""
    ii = idx[pos]; r = D["R"][ii]; s = [sec[p] for p in pos]; c = np.array([s.count(k) for k in SEC], float); c = c[c > 0]; q = c / c.sum()
    X = D["X"][ii]; k = min(NA, len(ii)); pr = float(np.mean([pdist_mean(X[RA.choice(len(ii), k, replace=False)]) for _ in range(DRAWS)])) if len(ii) >= NA else None
    return {"cur": MR.value("파급력", ii, D), "Rbar": float(r.mean()), "far": float((r > rmed).mean()), "sec": float(np.exp(-(q * np.log(q)).sum())), "pair": pr}


def cx_cur(ii, D): return MR.value("복잡도 (이어짐)", ii, D)


def main():
    F = MI.members("main"); CEN, _ = centroids(); cur = json.load(open("cache/landscape/multiview_issue.json", encoding="utf-8"))
    SPK = ["cur", "Rbar", "far", "sec", "pair"]; CXK = ["cur", "raw", "res", "within", "resL"]; RES = {}; PART = {}
    allR = []
    data = []
    for name, ts, EV, d0, d1 in MI.SRC_ALL:
        D, row, day = MI.combine(ts); allR.append(D["R"]); data.append((name, ts, D, row))
    rmed = float(np.median(np.concatenate(allR)))
    for name, ts, D, row in data:
        CE = load_comments(ts, row, D["X"])
        for i, v in F[name].items():
            key = f"{name[:2]} · {i}"; us = [u for u in v if u in row]; idx = np.array([row[u] for u in us]); n = len(idx)
            sec = []; nsid = 0
            for u in us:
                m = re.search(r"sid=(\d+)", u); sid = {"100": "정치", "101": "경제", "102": "사회", "103": "생활/문화", "104": "세계", "105": "IT/과학"}.get(m.group(1)) if m else None
                nsid += bool(sid); sec.append(sid or SEC[int(np.argmax(CEN @ D["X"][row[u]]))])
            full = {("sp", k): x for k, x in sp_metrics(np.arange(n), idx, D, sec, rmed).items()}
            cm = cm_metrics(list(idx), CE, D["X"], rg) or {}
            full.update({("cx", k): cm.get(k) for k in ("raw", "res", "within", "resL")}); full[("cx", "cur")] = cx_cur(idx, D)
            full["sid"] = nsid / max(n, 1); full["n"] = n; full["nc"] = sum(len(CE[i][0]) for i in idx if i in CE); full["len"] = cm.get("len")
            full["ent"] = cur[key]["vals"]["참여도"]; full["conf"] = cur[key]["vals"]["갈등 한 표"]; full["top"] = name[:2]
            # 반분
            halves = []
            for _ in range(NSPLIT):
                p = rg.permutation(n); h = []
                for q in (p[: n // 2], p[n // 2:]):
                    o = {("sp", k): x for k, x in sp_metrics(q, idx, D, sec, rmed).items()}
                    c2 = cm_metrics(list(idx[q]), CE, D["X"], rg) or {}
                    o.update({("cx", k): c2.get(k) for k in ("raw", "res", "within", "resL")}); o[("cx", "cur")] = cx_cur(idx[q], D); h.append(o)
                halves.append(h)
            RES[key] = full; PART[key] = halves; print(key, n, full["nc"], {f"{a}.{b}": (round(x, 3) if isinstance(x, float) else x) for (a, b), x in full.items() if isinstance(a, str) and a in ("sp", "cx")} if False else "", flush=True)
    ks = list(RES); M = [("sp", k) for k in SPK] + [("cx", k) for k in CXK]; nm = {("sp", "cur"): "파급력 현재 (R̄×흩어짐)", ("sp", "Rbar"): "파급력 R̄", ("sp", "far"): "파급력 먼 기사 몫", ("sp", "sec"): "파급력 섹션 실효 수", ("sp", "pair"): "파급력 기사 쌍거리 (기사 24 개)", ("cx", "resL"): "복잡도 쌍거리 (기사 방향 뺌, 40~150자)",
                                                                          ("cx", "cur"): "복잡도 현재 (이어짐)", ("cx", "raw"): "복잡도 댓글 쌍거리", ("cx", "res"): "복잡도 댓글 쌍거리 (기사 방향 뺌)", ("cx", "within"): "복잡도 같은 기사 안 댓글 쌍거리"}
    col = lambda m: np.array([np.nan if RES[k][m] is None else RES[k][m] for k in ks], float)
    L = ["# 파급력 · 복잡도 정의 점검 (12/03, 개발용)", "", "`python pipeline/multiview_spread_cx_check.py`. 이슈 16개 · 규칙 안 바꿈. 댓글 후보는 이슈마다 댓글 %d 개 (20 자 이상) 뽑아 %d 번 평균. 반분 = 기사를 반으로 가른 %d 번." % (N, DRAWS, NSPLIT), "",
         "## 이슈별 값", "", "| 이슈 | 기사 | 섹션 URL 몫 | 댓글 (20자+) | " + " | ".join(nm[m] for m in M) + " | 댓글 길이 |", "|---|---|---|---|" + "---|" * (len(M) + 1)]
    for k in ks:
        r = RES[k]; L.append(f"| {k} | {r['n']} | {r['sid']:.0%} | {r['nc']} | " + " | ".join("-" if r[m] is None else f"{r[m]:.3f}" for m in M) + f" | {'-' if r['len'] is None else round(r['len'])} |")
    L += ["", "## 크기 · 길이 의존 (Spearman, 이슈 16개 - 절댓값 큰 것이 문제)", "", "| 후보 | 기사 수 | 댓글 수 | 댓글 길이 | 참여도 | 갈등 한 표 |", "|---|---|---|---|---|---|"]
    for m in M: L.append(f"| {nm[m]} | {sp(col(m), col('n')):+.2f} | {sp(col(m), col('nc')):+.2f} | {sp(col(m), col('len')):+.2f} | {sp(col(m), col('ent')):+.2f} | {sp(col(m), col('conf')):+.2f} |")
    L += ["", "## 반분 신뢰도 (기사 반 · 반 값의 이슈 간 Spearman → Spearman-Brown, 30 번 중앙값. 0.7 이상이 쓸 만한 선)", "", "| 후보 | 반분 r | 신뢰도 |", "|---|---|---|"]
    for m in M:
        rr = []
        for s in range(NSPLIT):
            a = np.array([np.nan if PART[k][s][0][m] is None else PART[k][s][0][m] for k in ks], float); b = np.array([np.nan if PART[k][s][1][m] is None else PART[k][s][1][m] for k in ks], float); rr.append(sp(a, b))
        r = float(np.nanmedian(rr)); L.append(f"| {nm[m]} | {r:+.2f} | {2 * r / (1 + r) if r > -1 else float('nan'):+.2f} |")
    L += ["", "## 후보끼리 (Spearman)", "", "| | " + " | ".join(nm[m] for m in M) + " |", "|---|" + "---|" * len(M)]
    for a in M: L.append(f"| {nm[a]} | " + " | ".join(f"{sp(col(a), col(b)):+.2f}" for b in M) + " |")
    L += ["", "## 주제별 평균", "", "| 주제 | " + " | ".join(nm[m] for m in M) + " |", "|---|" + "---|" * len(M)]
    for t in sorted({RES[k]["top"] for k in ks}):
        sel = [k for k in ks if RES[k]["top"] == t]; L.append(f"| {t} ({len(sel)}) | " + " | ".join(f"{np.nanmean([np.nan if RES[k][m] is None else RES[k][m] for k in sel]):.3f}" for m in M) + " |")
    open("docs/spread_complexity_check_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
