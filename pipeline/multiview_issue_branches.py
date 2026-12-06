# -*- coding: utf-8 -*-
"""파급력 갈래 수 = 이슈 안 기사가 나뉜 쟁점 가지의 유효 개수 exp(엔트로피) (이슈별 값, 비용 없음)
-> cache/landscape/multiview_issue_branches.json  python pipeline/multiview_issue_branches.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import multiview_resolution as MR
import multiview_issue_time as MT


def main():
    F = MT.members("main"); out = {}
    for name, ts, EV, d0, d1 in MT.SRC_ALL:
        D, row, ref = MT.combine_h(ts)
        # 갈래 이름 · 갈래 간 거리 (1 - 쟁점 sim, 같은 주제 안 쌍만; 주제가 다르면 1). combine 과 같은 순서로 g 오프셋 맞춤
        gname = {}; gsim = {}; off = 0
        for T in ts:
            try: MR.load(T)
            except Exception: continue
            Bi = AX.J(T, "base")["issues"]; S = np.array(Bi["sim"], float)
            for a in range(int(Bi["k"])): gname[off + a] = (T, Bi["names"][a], a)
            gsim[T] = (off, S); off += int(Bi["k"])
        CT = MT.comment_times(ts, row, ref, D["X"])
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row]); g = D["g"][idx]
            _, cnt = np.unique(g, return_counts=True); p = cnt / cnt.sum()
            # 반응 속도 = 기사별 댓글 지연 중앙값 (시간, 댓글 30 이상 기사) 의 log 평균 → 작을수록 빠름
            q = [np.log(max(float(np.median(np.maximum(CT[j][:, 0] - D["h"][j], 0))), 1 / 60)) for j in idx if j in CT and len(CT[j]) >= 30]
            br = []
            for gg, c in zip(_, cnt):
                T, nm, a = gname.get(int(gg), (None, f"갈래 {gg}", None)); br.append(dict(g=int(gg), 이름=nm, n=int(c), T=T, a=a))
            br.sort(key=lambda b: -b["n"])
            t0 = br[0]
            for b in br:   # 거리 = 가장 큰 갈래 (본류) 와의 의미 거리
                b["거리"] = 0.0 if b is t0 else (float(max(0.0, 1 - gsim[b["T"]][1][b["a"], t0["a"]])) if b["T"] is not None and b["T"] == t0["T"] else None)
            for b in br: b.pop("T"); b.pop("a")
            out[f"{name[:2]} · {i}"] = dict(갈래=br, n=int(len(idx)), 가지=int(len(cnt)), 갈래수=float(np.exp(-(p * np.log(p)).sum())), 고름=float(1 - (p ** 2).sum()),
                                                  지연중앙_h=float(np.exp(np.mean(q))) if q else None, n_지연=len(q))
    json.dump(out, open("cache/landscape/multiview_issue_branches.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k, x in out.items(): print(k, x["n"], x["가지"], round(x["갈래수"], 2), round(x["고름"], 2), x["지연중앙_h"] and round(x["지연중앙_h"], 2), x["n_지연"])


if __name__ == "__main__":
    main()
