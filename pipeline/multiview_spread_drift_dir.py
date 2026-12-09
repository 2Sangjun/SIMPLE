# -*- coding: utf-8 -*-
"""화제 이동 방향 (D157 보강, 12/08): 이동이 '어느 쪽으로' 갔는지 낱말로 읽게 한다. 탐색 등급.
python pipeline/multiview_spread_drift_dir.py -> docs/spread_drift_dir_report.md · cache/landscape/multiview_issue_drift_dir.json
방향 d = (이동이 가장 큰 토막 중심) - (첫 토막 중심) (multiview_spread_drift 와 같은 6 토막). 모든 댓글을 d 에 투영해
위 20% = 도착 쪽, 아래 20% = 출발 쪽. 두 쪽 낱말 문서빈도의 로그 승산비 (가산 .5, 합쳐 5 개 미만 낱말 제외) 로 늘어난 낱말을 뽑는다.
낱말 = demand_topic.toks (명사 · 어근 · 용언 원형). 이동 p<.05 가 아닌 이슈는 '이동 없음' 이라 방향을 안 냄 (spread_drift_report.md 표를 읽음).
"""
import os, sys, json, re
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
from datetime import datetime, timedelta
import numpy as np
import multiview_conflict_field as CF
import demand_topic as DT
from issue_keywords import SRC_ALL, members

NB = 6; Q = .2; K = 8; MINC = 5; REP = "docs/spread_drift_dir_report.md"; OUT = "cache/landscape/multiview_issue_drift_dir.json"


def pvals():
    """spread_drift_report.md 표에서 이슈별 이동 p"""
    P = {}
    for ln in open("docs/spread_drift_report.md", encoding="utf-8"):
        c = [x.strip() for x in ln.split("|")]
        if len(c) > 9 and c[1] and "·" in c[1]:
            try: P[c[1]] = float(c[8])
            except ValueError: pass
    return P


def one(name, rng):
    n, TX, ART, X, LK, DL, DT_ = CF.load(name, rng, set())
    ok = np.array([bool(str(d)[:10].strip()) for d in DT_]); X = X[ok]; TX = [t for t, k in zip(TX, ok) if k]
    d0 = datetime(2026, 1, 1)
    t = np.array([(datetime.fromisoformat(str(d)[:19].replace(" ", "T")) - d0).total_seconds() / 60 for d in np.asarray(DT_)[ok]])
    o = np.argsort(t, kind="stable"); b = np.empty(len(t), int); b[o] = np.minimum(NB - 1, np.arange(len(t)) * NB // len(t))
    C = np.array([X[b == i].mean(0) for i in range(NB)]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    mv = 1 - C[1:] @ C[0]; bs = int(mv.argmax()) + 1
    d = C[bs] - C[0]; d /= np.linalg.norm(d)
    s = X @ d; lo, hi = np.quantile(s, [Q, 1 - Q])
    A = np.flatnonzero(s >= hi); B = np.flatnonzero(s <= lo)
    def df(ix):
        c = {}
        for i in ix:
            for w in set(DT.toks(TX[i])): c[w] = c.get(w, 0) + 1
        return c
    ca, cb = df(A), df(B); na, nb = len(A), len(B); R = []
    for w in set(ca) | set(cb):
        a, bb = ca.get(w, 0), cb.get(w, 0)
        if a + bb < MINC: continue
        R.append((w, float(np.log((a + .5) / (na - a + .5)) - np.log((bb + .5) / (nb - bb + .5))), a, bb))
    R.sort(key=lambda z: -z[1])
    mid = lambda i: (d0 + timedelta(minutes=float(np.median(t[b == i])))).strftime("%m-%d")
    ex = lambda ix: [TX[i][:60] for i in ix[np.argsort(-np.abs(s[ix] - np.median(s)))[:3]]]
    return dict(to=[[w, round(v, 2), a, c] for w, v, a, c in R[:K]], fr=[[w, round(-v, 2), c, a] for w, v, a, c in R[::-1][:K]],
                start=mid(0), end=mid(bs), blk=bs + 1, mv=float(mv[bs - 1]), n=len(t), ex_to=ex(A), ex_fr=ex(B))


def main():
    P = pvals(); F = members("main"); rng = np.random.default_rng(7); R = {}
    for nm, *_ in SRC_ALL:
        for i in F[nm]:
            name = f"{nm[:2]} · {i}"
            if P.get(name, 1) >= .05: continue
            try: R[name] = one(name, rng)
            except SystemExit: continue
            except Exception as e: print("건너뜀", name, repr(e)[:80]); continue
            r = R[name]; print(name, r["start"], "->", r["end"], "도착:", " ".join(w for w, *_ in r["to"][:5]), "| 출발:", " ".join(w for w, *_ in r["fr"][:5]), flush=True)
    json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    L = ["# 화제 이동 방향 (D157 보강, 12/08, 탐색)", "",
         "`python pipeline/multiview_spread_drift_dir.py`. 방향 = (이동 최대 토막 중심) − (첫 토막 중심), 댓글을 방향에 투영해 위 20% = 도착 쪽 · 아래 20% = 출발 쪽, 두 쪽 낱말 문서빈도의 로그 승산비. 이동 p<.05 인 이슈만. 값 = 로그 승산비 (클수록 그 쪽에 치우침), 괄호 = 도착 쪽 · 출발 쪽 댓글 수.", "",
         "**읽는 법**: '도착 쪽' 낱말 = 이야기가 가는 방향에 많은 말, '출발 쪽' = 떠나는 방향에 많은 말. 기사 시각 = 사건 시기라, 이동은 '이야기 내용이 시간 따라 바뀜' 까지만 말한다. 방향 낱말은 서술이고 검정이 아니다 (낱말 하나하나에 순열 검정 안 함).", ""]
    for k, r in R.items():
        L += [f"## {k} ({r['start']} → {r['end']}, 토막 {r['blk']}, 이동 {r['mv']:.4f}, 댓글 {r['n']})",
              "- 도착 쪽: " + " · ".join(f"{w} ({a}/{c})" for w, v, a, c in r["to"]),
              "- 출발 쪽: " + " · ".join(f"{w} ({a}/{c})" for w, v, a, c in r["fr"]), ""]
    open(REP, "w", encoding="utf-8").write("\n".join(L)); print("저장", REP, OUT)


if __name__ == "__main__":
    main()
