# -*- coding: utf-8 -*-
"""정서 연속 분포 시험 (12/18, 제안 · 승인 전): 댓글마다 KOTE 43 확률 -> 쾌-불쾌 x 각성 좌표 (확률 가중 평균) -> 이슈별 2 차원 밀도.
python pipeline/emotion_va_try.py -> cache/landscape/emotion_va_try.npz · docs/emotion_va_try.png · docs/emotion_va_try_report.md
좌표 = emotion_heatmap_try.GRID 의 칸 번호 (임시, 박인조 · 민경환 2005 실수 좌표로 대체 예정). 이슈 간 차이 = 평균 밀도 대비, 잡음 기준 = 같은 이슈를 반으로 쪼갠 두 밀도의 거리.
LLM 없음. 댓글 원문은 저장 안 함."""
import os, sys, pickle
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import emotion_heatmap_try as H
import topics
from issue_keywords import SRC_ALL, members
from multiview_raw import rows, ok
import multiview_issue_time as MT

NMAX, G, SIG = 3000, 40, 1.6
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False


def coords(labs):
    V = np.array([(H.GRID[l][0] - 3) / 2 if l in H.GRID else 0 for l in labs]); A = np.array([(H.GRID[l][1] - 2.5) / 1.5 if l in H.GRID else 0 for l in labs])
    keep = np.array([l in H.GRID for l in labs]); return V, A, keep


def dens(v, a):
    h, _, _ = np.histogram2d(v, a, bins=G, range=[[-1, 1], [-1, 1]]); h = gaussian_filter(h, SIG); return h / h.sum()


def js(p, q):
    m = (p + q) / 2; k = lambda x, y: np.sum(np.where(x > 0, x * np.log(x / np.where(y > 0, y, 1)), 0)); return float(np.sqrt((k(p, m) + k(q, m)) / 2))


def main():
    m = pickle.load(open("cache/landscape/kote_model.pkl", "rb")); vec, clf, labs = m["vec"], m["clf"], m["labs"]
    V, A, keep = coords(labs); F = members("main"); rng = np.random.default_rng(0); res = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                per[i] = [" ".join(c["text"].split()) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for iss, v in F[name].items():
            T = [t for j in (row[u] for u in v if u in row) for t in per.get(j, [])]
            if len(T) < 300: continue
            if len(T) > NMAX: T = [T[i] for i in rng.choice(len(T), NMAX, replace=False)]
            P = clf.predict_proba(vec.transform(T))[:, keep]; W = P / P.sum(1, keepdims=True)
            res[f"{name[:2]} · {iss}"] = (W @ V[keep], W @ A[keep]); print(name, iss, len(T), flush=True)
    np.savez("cache/landscape/emotion_va_try.npz", **{k + "|v": x[0] for k, x in res.items()}, **{k + "|a": x[1] for k, x in res.items()})
    ks = list(res); pv = np.concatenate([res[k][0] for k in ks]); pa = np.concatenate([res[k][1] for k in ks]); pool = dens(pv, pa)
    L = ["# 정서 연속 분포 시험 (12/18, 제안 · 승인 전)", "", "좌표 = 댓글마다 KOTE 확률 가중 평균 (쾌-불쾌 -1~1, 각성 -1~1; 임시 좌표는 격자 칸 번호). 밀도 = 40x40 + 가우시안 평활. **거리 = 이슈 밀도와 전체 평균 밀도의 Jensen-Shannon 거리**, **잡음 = 같은 이슈를 반으로 쪼갠 두 밀도의 거리 (표본 크기 같게 맞춤)**.", "",
         "| 이슈 | 댓글 | 쾌-불쾌 평균 | 각성 평균 | 평균과의 거리 | 잡음 | 거리 ÷ 잡음 |", "|---|---|---|---|---|---|---|"]
    dist = {}
    for k in ks:
        v, a = res[k]; n = len(v); idx = rng.permutation(n); h = n // 2
        noise = np.mean([js(dens(v[idx[:h]], a[idx[:h]]), dens(v[idx[h:2 * h]], a[idx[h:2 * h]])) for _ in range(1)])
        d = js(dens(v[idx[:h]], a[idx[:h]]), pool); dist[k] = (d, noise)
        L.append(f"| {k} | {n} | {v.mean():+.3f} | {a.mean():+.3f} | {d:.3f} | {noise:.3f} | {d / noise:.1f} |")
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax[0, 0].imshow(pool.T, origin="lower", extent=[-1, 1, -1, 1], cmap="Greys"); ax[0, 0].set_title("16 이슈 합친 밀도")
    for l, (vv, aa) in {l: ((H.GRID[l][0] - 3) / 2, (H.GRID[l][1] - 2.5) / 1.5) for l in H.GRID}.items(): ax[0, 0].text(vv, aa, l[:4], fontsize=6, ha="center", color="#c1666b")
    pick = sorted(ks, key=lambda k: -dist[k][0] / dist[k][1])[:5]
    for a_, k in zip(ax.flat[1:], pick):
        v, a = res[k]; df = dens(v, a) - pool; mx = np.abs(df).max()
        a_.imshow(df.T, origin="lower", extent=[-1, 1, -1, 1], cmap="RdBu_r", vmin=-mx, vmax=mx); a_.set_title(k[:22] + " (평균 대비)", fontsize=10)
    for a_ in ax.flat: a_.set_xlabel("불쾌 ← 쾌-불쾌 → 쾌"); a_.set_ylabel("각성 낮음 ↔ 높음")
    plt.tight_layout(); plt.savefig("docs/emotion_va_try.png", dpi=110)
    open("docs/emotion_va_try_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__": main()
