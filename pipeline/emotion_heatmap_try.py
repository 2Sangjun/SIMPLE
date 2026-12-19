# -*- coding: utf-8 -*-
"""정서 히트맵 시안 (12/17, 제안 · D 번호 없음, 승인 전): KOTE 43 감정을 쾌-불쾌 (가로 5) × 각성 (세로 4) 격자에 놓고 이슈의 감정 몫을 칸 색 · 숫자로.
python pipeline/emotion_heatmap_try.py [이슈 이름 ...] -> docs/emotion_heatmap_try.png · docs/emotion_heatmap_try_report.md
읽는 것: cache/landscape/emotion_issue.json (emotion_kote.py apply: 댓글마다 KOTE 43 확률, 이슈 평균 = 감정 라벨이 달릴 기대 몫, 보정 ECE .006). LLM 없음.
칸 값 = 칸 안 라벨 평균확률의 합 ÷ 전체 합 (감정 몫 100% 로 정규화). 오른쪽 그림 = 16 이슈 평균 대비 차이 (퍼센트포인트).
격자 배치 GRID 는 손으로 둔 것 (Russell 1980 원형 · 예일 무드 미터 배치를 따름, 박인조 · 민경환 2005 좌표표로 대조 전) = 승인 대상."""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from emotion_grid import GRID   # 격자 배치 (손 배치, 승인 대상)
XL = ["매우 불쾌", "불쾌", "중립", "쾌", "매우 쾌"]; YL = ["각성 낮음", "", "", "각성 높음"]
SRC, OUT_PNG, OUT_MD = "cache/landscape/emotion_issue.json", "docs/emotion_heatmap_try.png", "docs/emotion_heatmap_try_report.md"


def cells(p):
    """p = {라벨: 평균확률} -> (4, 5) 몫 배열 (행 = 각성 낮음 -> 높음) + 칸마다 (라벨, 몫) 목록."""
    tot = sum(p[l] for l in GRID); A = np.zeros((4, 5)); L = {}
    for l, (v, a) in GRID.items():
        A[a - 1, v - 1] += p[l] / tot; L.setdefault((a - 1, v - 1), []).append((l, p[l] / tot))
    return A, L


def draw(ax, A, L, title, vmax, diff=False):
    cmap = "RdBu_r" if diff else "Blues"
    ax.imshow(A * 100, origin="lower", cmap=cmap, vmin=(-vmax if diff else 0), vmax=vmax, aspect="auto")
    for (a, v), ls in L.items():
        ls = sorted(ls, key=lambda z: -z[1])[:3]
        txt = "\n".join(l.split("(")[0] for l, _ in ls)
        val = A[a, v] * 100; dark = abs(val) > vmax * .6
        ax.text(v, a - .12, ("%+.1f" if diff else "%.1f") % val + "%p" * diff + ("%" * (not diff)), ha="center", va="center", fontsize=11, fontweight="bold", color="white" if dark else "#14213d")
        ax.text(v, a + .22, txt, ha="center", va="center", fontsize=7, color="white" if dark else "#14213d", linespacing=1.05)
    ax.set_xticks(range(5)); ax.set_xticklabels(XL, fontsize=9); ax.set_yticks(range(4)); ax.set_yticklabels(YL, fontsize=9)
    ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 4), minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold")


def main():
    for f in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist): plt.rcParams["font.family"] = f; break
    plt.rcParams["axes.unicode_minus"] = False
    E = json.load(open(SRC, encoding="utf-8")); names = sys.argv[1:] or ["지방 · 서울시장 대결", "지방 · 투표용지 부족 사태"]
    AL = {k: cells(v["평균확률"]) for k, v in E.items()}; base = np.mean([a for a, _ in AL.values()], axis=0)
    vmax = max(AL[k][0].max() for k in names) * 100; dmax = max(abs(AL[k][0] - base).max() for k in names) * 100
    fig, axs = plt.subplots(len(names), 2, figsize=(12.5, 4.3 * len(names)))
    axs = np.atleast_2d(axs)
    for r, k in enumerate(names):
        A, L = AL[k]; draw(axs[r, 0], A, L, f"{k}: 감정 몫 (칸 합 = 100%, 댓글 {E[k]['n']:,}개)", vmax)
        draw(axs[r, 1], A - base, L, f"{k}: 16 이슈 평균 대비 (빨강 = 더 짙음, 파랑 = 더 옅음)", dmax, diff=True)
    fig.tight_layout(); fig.savefig(OUT_PNG, dpi=130)
    # 보고: 이슈마다 가장 짙은 칸 · 사분면 몫
    qd = lambda A: dict(고각성불쾌=A[2:, :2].sum(), 고각성쾌=A[2:, 3:].sum(), 저각성불쾌=A[:2, :2].sum(), 저각성쾌=A[:2, 3:].sum(), 중립열=A[:, 2].sum())
    L = ["# 정서 히트맵 시안 (12/17, 제안 · 승인 전)", "", "`python pipeline/emotion_heatmap_try.py` -> [그림](emotion_heatmap_try.png). 칸 = 쾌-불쾌 5 × 각성 4. 값 = 칸 안 KOTE 라벨 평균확률 합 ÷ 전체 합 (이슈 안 감정 몫 100%). 배치는 손으로 (승인 대상).", "",
         "| 이슈 | 고각성 불쾌 | 저각성 불쾌 | 중립 열 | 고각성 쾌 | 저각성 쾌 | 가장 짙은 칸 (라벨) |", "|---|---|---|---|---|---|---|"]
    for k, (A, Ls) in sorted(AL.items(), key=lambda z: -qd(z[1][0])["고각성불쾌"]):
        q = qd(A); a, v = np.unravel_index(A.argmax(), A.shape); lab = " · ".join(l.split("(")[0] for l, _ in sorted(Ls[(a, v)], key=lambda z: -z[1])[:3])
        L.append(f"| {k} | {q['고각성불쾌']:.0%} | {q['저각성불쾌']:.0%} | {q['중립열']:.0%} | {q['고각성쾌']:.0%} | {q['저각성쾌']:.0%} | {XL[v]} · {'각성 ' + ['낮음', '중하', '중상', '높음'][a]}: {lab} ({A[a, v]:.0%}) |")
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT_PNG, OUT_MD)


if __name__ == "__main__": main()
