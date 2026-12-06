# -*- coding: utf-8 -*-
"""
복잡도에서 이름 · 욕설 댓글을 빼면 어떻게 달라지나 (12/03, 개발용 - 규칙 안 바꿈). multiview_topic_count_check.py 의 복잡도 (관점 덩어리 수 · 댓글 쌍거리, 기사 방향 뺌) 를 댓글 풀만 바꿔 다시 잼.
 풀 4 종: 전체 · 욕설 뺌 (hostile 판정이 무례 · 혐오인 댓글 뺌, cache/hostile/scores.json) · 이름 뺌 (kiwi 고유명사 NNP 가 든 댓글 뺌) · 둘 다 뺌.
 이슈 순위가 전체와 얼마나 같은지 (Spearman) · 값 하락 · 뺀 비율. python pipeline/multiview_cx_filter_check.py -> docs/cx_filter_check_report.md
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import multiview_issue as MI
from multiview_spread_cx_check import sp
from multiview_topic_count_check import load_comments, com_metrics, kiwi_nouns, labels, N, TC
from kiwipiepy import Kiwi

rg = np.random.default_rng(12034); MID = TC[1]


def main():
    F = MI.members("main"); H = json.load(open("cache/hostile/scores.json", encoding="utf-8")); k = Kiwi()
    has_name = lambda t: any(x.tag == "NNP" for x in k.tokenize(t)); nn = kiwi_nouns(); NC = {}
    data = [(name, ts, *MI.combine(ts)[:2]) for name, ts, EV, d0, d1 in MI.SRC_ALL]
    RES = {}; DROP = {}; LAB = {}
    for name, ts, D, row in data:
        CE = load_comments(ts, row)
        for i, v in F[name].items():
            key = f"{name[:2]} · {i}"; idx = [row[u] for u in v if u in row]; pools = {m: {} for m in ("전체", "욕설 뺌", "이름 뺌", "둘 다 뺌")}; tot = 0; dh = dn = 0
            for r in idx:
                if r not in CE: continue
                V, Tx = CE[r]; hs = np.array([H.get(t, [0])[0] in (1, 2) for t in Tx])
                for t in Tx:
                    if t not in NC: NC[t] = has_name(t)
                ns = np.array([NC[t] for t in Tx]); tot += len(Tx); dh += hs.sum(); dn += ns.sum()
                for m, keep in (("전체", np.ones(len(Tx), bool)), ("욕설 뺌", ~hs), ("이름 뺌", ~ns), ("둘 다 뺌", ~hs & ~ns)):
                    if keep.any(): pools[m][r] = (V[keep], [t for t, q in zip(Tx, keep) if q])
            DROP[key] = (dh / max(tot, 1), dn / max(tot, 1), tot); RES[key] = {}
            for m, CEm in pools.items():
                o = com_metrics(idx, CEm, D["X"], rg, keep=True)
                RES[key][m] = None if o is None else o
                if o and m in ("전체", "둘 다 뺌"): LAB[(key, m)] = o.pop("_last")
            print(key, tot, flush=True)
    ks = [k_ for k_ in RES if all(RES[k_][m] for m in RES[k_])]; M4 = list(next(iter(RES.values())))
    cv = lambda m, f: np.array([RES[x][m][f] for x in ks], float); c = f"c{MID}"
    L = ["# 복잡도에서 이름 · 욕설 댓글 빼기 점검 (12/03, 개발용)", "", f"`python pipeline/multiview_cx_filter_check.py`. 이슈 {len(ks)}개 · 규칙 안 바꿈. 댓글 {N} 개 (20자+) 뽑아 10 번 평균 · 덩어리 수 = 실효 수 (거리 {MID}). 욕설 = hostile 판정 무례·혐오, 이름 = kiwi 고유명사가 든 댓글.", "",
         "## 풀별 · 전체와 순위상관 (이슈 간 Spearman) · 평균 값", "", "| 풀 | 덩어리 수 순위상관 | 쌍거리 순위상관 | 덩어리 수 평균 | 쌍거리 평균 |", "|---|---|---|---|---|"]
    for m in M4: L.append(f"| {m} | {sp(cv(m, c), cv('전체', c)):+.2f} | {sp(cv(m, 'pair'), cv('전체', 'pair')):+.2f} | {cv(m, c).mean():.1f} | {cv(m, 'pair').mean():.3f} |")
    L += ["", "## 이슈별 (덩어리 수, 거리 %s) · 뺀 비율" % MID, "", "| 이슈 | 댓글 | 욕설 비율 | 이름 든 비율 | " + " | ".join(M4) + " |", "|---|---|---|---|" + "---|" * len(M4)]
    for x in ks: L.append(f"| {x} | {DROP[x][2]} | {DROP[x][0]:.2f} | {DROP[x][1]:.2f} | " + " | ".join(f"{RES[x][m][c]:.1f}" for m in M4) + " |")
    L += ["", "## 뺀 비율과 하락 (이슈 간 Spearman)", "", f"- 욕설 비율 ↔ (전체 − 욕설 뺌) 덩어리 수 차: {sp(np.array([DROP[x][0] for x in ks]), cv('전체', c) - cv('욕설 뺌', c)):+.2f}", f"- 이름 비율 ↔ (전체 − 이름 뺌) 덩어리 수 차: {sp(np.array([DROP[x][1] for x in ks]), cv('전체', c) - cv('이름 뺌', c)):+.2f}", "", "## 이름표 (둘 다 뺀 풀 vs 전체, 전체에서 덩어리 수 큰 이슈 둘 · 작은 이슈 둘, 큰 덩어리 5 개)", ""]
    o = sorted(ks, key=lambda x: -cv("전체", c)[ks.index(x)]); 
    for x in o[:2] + o[-2:]:
        for m in ("전체", "둘 다 뺌"):
            if (x, m) in LAB:
                lb, nc = labels(LAB[(x, m)][0], LAB[(x, m)][1], MID, nn); L.append(f"**{x} · {m}** (덩어리 {nc} 개)"); L += [f"- {n} 개: {w}" for n, w in lb]; L.append("")
    open("docs/cx_filter_check_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
