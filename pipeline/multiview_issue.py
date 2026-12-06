# -*- coding: utf-8 -*-
"""
Multi-View 이슈 단위 계산 (D116, 식은 D102 ~ D108 그대로 - multiview_resolution.value 재사용, 단위만 이슈 = 제목에 사건 낱말 모두 (issue_keywords.members main, 12/01 결과 뒤 수정 - 전 거르기 하한 집합))
참여도 = log(1 + 댓글) 평균 · 갈등 한 표 (대표, D116) · 갈등 반응 무게 (줄) · 파급력 R̄ × 흩어짐 · 복잡도 이어짐 · 관심 주기 = 하루 기사 · 댓글 곡선 (정점 몫 · 살아 있는 날 25%)
구간 = 이슈 안 기사 다시 뽑기 100 번 (씨앗 116). 비교 = 이슈끼리 순위 (특검 5 · 북한 5 · 지방선거 6) (1 = 가장 큼).
-> cache/landscape/multiview_issue.json · docs/multiview_issue_report.md
python pipeline/multiview_issue.py
"""
import json, os, sys
from collections import Counter
from email.utils import parsedate_to_datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import topics
from issue_keywords import SRC_ALL, members, pub_dates, BULLETIN
import multiview_resolution as MR

NB = 100; ALIVE = 0.25
IND = [("참여도", "참여도"), ("갈등 (한 표)", "갈등 한 표"), ("갈등", "갈등 반응 무게"), ("파급력", "파급력"), ("복잡도 (이어짐)", "복잡도")]


def combine(ts):
    parts = []; row = {}; day = []
    for T in ts:
        try: D = MR.load(T)
        except Exception as e: print("건너뜀", T, str(e)[:60]); continue
        pd = {u: t.strftime("%Y-%m-%d") for u, t in pub_dates(T).items()}
        keep = [i for i, a in enumerate(D["A"]) if a["u"].split("?")[0] not in row]
        parts.append((D, keep, pd))
        for i in keep: row[D["A"][i]["u"].split("?")[0]] = None
    row = {}; off = 0; out = {k: [] for k in ("X", "logc", "nc", "nv", "nneg", "L", "Dk", "R", "g")}; C = []
    for D, keep, pd in parts:
        for i in keep:
            u = D["A"][i]["u"].split("?")[0]; row[u] = len(day); day.append(pd.get(u))
        for k in out: out[k].append(np.asarray(D[k])[keep] + (off if k == "g" else 0))
        C.append(D["C"]); off += len(D["C"])
    G = {k: np.concatenate(v) for k, v in out.items()}; G["C"] = np.vstack(C); return G, row, day


def main():
    F = members("main"); rg = np.random.default_rng(116); res = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, day = combine(ts)
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row]); r = dict(n=len(idx), vals={}, ci={})
            for key, lab in IND:
                x = MR.value(key, idx, D); r["vals"][lab] = x; bs = []
                for _ in range(NB):
                    y = MR.value(key, rg.choice(idx, len(idx)), D)
                    if y is not None: bs.append(y)
                r["ci"][lab] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None
            ds = sorted({day[k] for k in idx if day[k]}); art = Counter(day[k] for k in idx if day[k]); com = Counter()
            for k in idx:
                if day[k]: com[day[k]] += float(D["nc"][k])
            tot = sum(art.values()); pk = max(art.values()); alive = sum(1 for dd in ds if art[dd] >= ALIVE * pk)
            r["curve"] = dict(days=ds, art=[art[dd] for dd in ds], com=[com[dd] for dd in ds], peak_share=pk / tot, alive=alive, span=len(ds), first=ds[0], last=ds[-1], peak_day=max(art, key=art.get))
            if ts == ["지방선거"]:   # 민감도 (12/01 결정): 시각 · 수치형 속보 뺀 값, 본 값은 남긴 쪽
                tt = {b["url"].split("?")[0]: b["title"] for b in json.load(open("cache/지방_선거/all_now_naver/data.json", encoding="utf-8"))["articles"]}
                nb = np.array([row[u] for u in v if u in row and not BULLETIN.search(tt.get(u, ""))])
                r["no_bulletin"] = dict(n=len(nb), vals={lab: (MR.value(key, nb, D) if len(nb) >= MR.MINA else None) for key, lab in IND})
            res[f"{name[:2]} · {i}"] = r; print(name[:2], i, r["n"], {k: (round(x, 3) if x is not None else None) for k, x in r["vals"].items()}, flush=True)
    labs = [lab for _, lab in IND]
    for lab in labs:
        xs = {k: r["vals"][lab] for k, r in res.items() if r["vals"][lab] is not None}; o = sorted(xs, key=lambda k: -xs[k])
        for k in res: res[k].setdefault("rank", {})[lab] = (o.index(k) + 1) if k in xs else None
    L = ["# Multi-View 이슈 단위 값 (D116)", "", "`python pipeline/multiview_issue.py`. 식 = D102 ~ D108 그대로, 단위 = 이슈 (제목 소속, 12/01 결과 뒤 수정). 구간 = 기사 다시 뽑기 95%. 순위 = 이슈 16 개 안 (1 = 가장 큼) - 비교군이 작아 거칠다.", "",
         "| 이슈 | 기사 | " + " | ".join(labs) + " | 정점 몫 | 살아 있는 날 |", "|---|---|" + "---|" * (len(labs) + 2)]
    for k, r in res.items():
        L.append(f"| {k} | {r['n']} | " + " | ".join((f"{r['vals'][lb]:.3f} ({r['rank'][lb]}위)" if r["vals"][lb] is not None else "-") for lb in labs) + f" | {r['curve']['peak_share']:.0%} | {r['curve']['alive']} / {r['curve']['span']} |")
    nbk = [k for k, r in res.items() if "no_bulletin" in r]
    if nbk:
        L += ["", "민감도 - 지방선거, 시각 · 수치형 속보 (속보 · N시 · N.N%) 뺀 값 (본 값은 남긴 쪽, 12/01 결정):", "", "| 이슈 | 기사 | " + " | ".join(labs) + " |", "|---|---|" + "---|" * len(labs)]
        for k in nbk:
            q = res[k]["no_bulletin"]; L.append(f"| {k} | {res[k]['n']} → {q['n']} | " + " | ".join((f"{res[k]['vals'][lb]:.3f} → {q['vals'][lb]:.3f}" if q["vals"][lb] is not None and res[k]["vals"][lb] is not None else "-") for lb in labs) + " |")
    json.dump(res, open("cache/landscape/multiview_issue.json", "w", encoding="utf-8"), ensure_ascii=False); open("docs/multiview_issue_report.md", "w", encoding="utf-8").write(chr(10).join(L) + chr(10))


if __name__ == "__main__":
    main()
