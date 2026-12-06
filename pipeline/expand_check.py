# -*- coding: utf-8 -*-
"""
D96 이슈 확장 - 중심 정의 민감도 (설계 docs/press.md 'D96', 결과 보기 전에 고정해 커밋 48b061f)
-> {SPLIT}/expand_check.json · docs/expand_check_report.md   (요청 없음, 비용 0)
python pipeline/expand_check.py   (press.py 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import NB, clean
from ref_sections import topic_emb, unit

SPLIT = AX.SPLIT


def slope(t, v, rt):
    tc = t - t.mean(); sl = float(tc.dot(v - v.mean()) / tc.dot(tc)); B = []
    for _ in range(NB):
        j = rt.integers(0, len(v), len(v)); tt = t[j] - t[j].mean(); B.append(tt.dot(v[j] - v[j].mean()) / tt.dot(tt))
    lo, hi = np.quantile(B, [.025, .975]); return sl, [float(lo), float(hi)], "넓어짐" if lo > 0 else "좁아짐" if hi < 0 else "0 을 걸침"


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; P = json.load(open(f"{SPLIT}/press.json", encoding="utf-8"))["topic"]; out = dict(D="D96", topic={})
    L = ["# D96 이슈 확장 - 중심 정의 민감도 - 결과", "", "`python pipeline/expand_check.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [press.md](press.md) 'D96' (커밋 48b061f).", "",
         "| 주제 | 원래 | C0 재현 (제목 기사) | C1 모든 기사 | C2 첫날 제목 기사 | 결론 |", "|---|---|---|---|---|---|"]
    for T in order:
        v = topics.load()[T]; kws = v.get("kws") or [v.get("query")]; E = topic_emb(T)
        A = [a for a in AX.J(T, "base")["articles"] if a.get("u") in E and a.get("R") is not None and a.get("h") is not None]
        X = np.stack([unit(np.asarray(E[a["u"]], "float32")) for a in A]); t = np.array([a["h"] / 24 for a in A]); ts = np.array([any(k in (a.get("ti") or "") for k in kws) for a in A])
        core = ts & (t < 1)
        if core.sum() < 10: tt = np.where(ts)[0]; core = np.zeros(len(A), bool); core[tt[np.argsort(t[tt])][:max(10, len(tt) // 10)]] = True
        C = {"C0": X[ts].mean(0), "C1": X.mean(0), "C2": X[core].mean(0)}; o0 = P[T]["expand"]; res = {}
        for k, c in C.items():
            c = c / np.linalg.norm(c); rt = np.random.default_rng([96, zlib.crc32((T + k).encode())]); sl, ci, rd = slope(t, 1 - X @ c, rt); res[k] = dict(slope=sl, ci=ci, read=rd)
        held = all(r["read"] == o0["slope_read"] for r in res.values())
        out["topic"][T] = dict(orig=dict(slope=o0["slope"], ci=o0["slope_ci"], read=o0["slope_read"]), alt=res, n_core=int(core.sum()), held=held)
        f = lambda r: f"{r['slope']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] {r['read']}"
        L.append(f"| {T} | {f(dict(slope=o0['slope'], ci=o0['slope_ci'], read=o0['slope_read']))} | {f(res['C0'])} | {f(res['C1'])} | {f(res['C2'])} (기사 {int(core.sum())}) | **{'강건' if held else '중심 정의에 민감'}** |")
    L += ["", "기울기 단위 = 하루에 거리 (1 − cos) 가 바뀐 양. 원래 R 은 기준 기사 거리 중앙값으로 나눈 값이라 크기는 견주지 말고 방향 · 구간만 볼 것."]
    json.dump(clean(out), open(f"{SPLIT}/expand_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open("docs/expand_check_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[4:]))


if __name__ == "__main__":
    main()
