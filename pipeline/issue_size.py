# -*- coding: utf-8 -*-
"""
이슈 크기 하한 - 참여도 반분 신뢰도 (12/01 개발자 '그 안으로 진행해줘', D112, 결과 전 커밋) -> cache/landscape/issue_size.json · docs/issue_size_report.md
단위 = 이슈 + 사건, 소속 = 제목에 사건 낱말 모두 (12/01 결과 뒤 수정 - 전엔 이슈 = 거르기 하한 집합 · 사건 = 제목 또는 전문), 특검 · 북한 · 지방선거 말뭉치.
지수 = 참여도 기사 값 log(1 + 기사 댓글 수 rc) 의 단위 평균 (댓글 수만 있으면 됨 - 다른 지수는 따로).
크기 n (10 · 20 · 40 · 80 · 160 · 320) 마다: 단위 가운데 기사 n 개 이상인 것만 - 단위마다 n 개를 무작위로 뽑아 반 (n / 2) 둘로 나눠 각각 평균, 단위들 사이 Spearman 상관 r → Spearman-Brown 2r / (1 + r).
200 번 반복, 중앙값 + 2.5 ~ 97.5 백분위수 구간. 단위 6 개 밑이면 쓰지 않음. 씨앗 112.
하한 = 중앙값 신뢰도가 .70 이상인 가장 작은 n. 하한 아래 단위 = 사건 (지수 안 잼). 구간 아래 끝이 .70 밑이면 '불확실'로 적음.
python pipeline/issue_size.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import axes as AX
from issue_keywords import SRC_ALL, hit, members
import topics

NS = [10, 20, 40, 80, 160, 320]; REP = 200; MINU = 6; TARGET = 0.70


def main():
    F = members("main")
    units = []   # (이름, 종류, [log(1+rc)])
    for name, ts, EV, d0, d1 in SRC_ALL:
        rc = {}
        for T in ts:
            for a in AX.J(T, "base").get("articles", []): rc.setdefault(a["u"].split("?")[0], float(a.get("rc") or 0))
        title = {}
        if ts == ["지방선거"]:
            for b in json.load(open("cache/지방_선거/all_now_naver/data.json", encoding="utf-8"))["articles"]: title.setdefault(b["url"].split("?")[0], b["title"])
        else:
            for T in ts:
                for b in json.load(open(f"{topics.load()[T]['d']}/bodies.json", encoding="utf-8")): title.setdefault(b["url"].split("?")[0], b["title"])
        for i, v in F[name].items():
            units.append((f"{name[:2]} · {i}", "이슈", [np.log1p(rc[u]) for u in v if u in rc]))
        for i, E in EV.items():
            for e, ws in E.items():
                us = [u for u in rc if u in title and hit(title[u], ws)]
                if len(us) >= 10: units.append((f"{name[:2]} · {e}", "사건", [np.log1p(rc[u]) for u in us]))
    L = ["# 이슈 크기 하한 - 참여도 반분 신뢰도 (D112, 방법 확인용)", "", "`python pipeline/issue_size.py`. 지수 = 참여도 (log(1 + 기사 댓글 수) 단위 평균), 단위 = 이슈 + 사건, 단위마다 기사 n 개를 뽑아 반으로 나눈 값끼리 단위 사이 Spearman → Spearman-Brown, 200 번 중앙값 (구간 2.5 ~ 97.5).", "",
         f"단위 {len(units)} (이슈 {sum(u[1] == '이슈' for u in units)} · 사건 {sum(u[1] == '사건' for u in units)}) · 기사 수 " + " · ".join(f"{u[0]} {len(u[2])}" for u in sorted(units, key=lambda u: -len(u[2]))[:0]), ""]
    rng = np.random.default_rng(112); res = {}
    L += ["| n (기사) | 쓴 단위 | 신뢰도 중앙값 | 구간 | 이슈만 중앙값 |", "|---|---|---|---|---|"]
    bound = None
    for n in NS:
        use = [u for u in units if len(u[2]) >= n]
        if len(use) < MINU: L.append(f"| {n} | {len(use)} | 단위 {MINU} 개 밑 | | |"); continue
        iss = [k for k, u in enumerate(use) if u[1] == "이슈"]; R = []; Ri = []
        for _ in range(REP):
            a = []; b = []
            for u in use:
                p = rng.permutation(len(u[2]))[:n]; x = np.array(u[2])[p]; a.append(x[: n // 2].mean()); b.append(x[n // 2:].mean())
            r = spearmanr(a, b)[0]; R.append(2 * r / (1 + r))
            if len(iss) >= MINU: ri = spearmanr([a[k] for k in iss], [b[k] for k in iss])[0]; Ri.append(2 * ri / (1 + ri))
        med = float(np.nanmedian(R)); lo, hi = np.nanpercentile(R, [2.5, 97.5]); res[n] = dict(units=len(use), med=med, lo=float(lo), hi=float(hi))
        L.append(f"| {n} | {len(use)} | {med:.2f} | {lo:.2f} ~ {hi:.2f} | {(f'{np.nanmedian(Ri):.2f} ({len(iss)} 개)' if Ri else '-')} |")
        if bound is None and med >= TARGET: bound = n
    L += ["", f"**하한 = {bound if bound else '찾지 못함 (n 320 까지 .70 못 넘음)'}** (중앙값 .70 이상인 가장 작은 n)" + (f" · 그 n 의 구간 아래 끝 {res[bound]['lo']:.2f}" + (" → 불확실" if res[bound]['lo'] < TARGET else "") if bound else ""), "",
          "## 단위 크기와 하한", "", "| 단위 | 종류 | 기사 | 하한 이상 |", "|---|---|---|---|"]
    for u in sorted(units, key=lambda u: -len(u[2])): L.append(f"| {u[0]} | {u[1]} | {len(u[2])} | {'예' if bound and len(u[2]) >= bound else '아니오'} |")
    json.dump(dict(res=res, bound=bound, units=[(u[0], u[1], len(u[2])) for u in units]), open("cache/landscape/issue_size.json", "w", encoding="utf-8"), ensure_ascii=False)
    open("docs/issue_size_report.md", "w", encoding="utf-8").write(chr(10).join(L) + chr(10))
    print(chr(10).join(L))


if __name__ == "__main__":
    main()
