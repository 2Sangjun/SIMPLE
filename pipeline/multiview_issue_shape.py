# -*- coding: utf-8 -*-
"""다양성 후보 (12/08, 탐색 · D 번호 없음, 승인 전): 이슈 댓글 임베딩 지형의 '모양' 으로 이야기 다양성을 잰다 (12/08 07:30 개발자: 주제 수 말고 모양).
python pipeline/multiview_issue_shape.py -> cache/landscape/multiview_issue_shape.json · docs/multiview_issue_shape_report.md
값 (이슈마다 댓글 N 개 무작위 표본 x 반복, 같은 N 으로 크기 효과 통제, 문턱 없음):
  쌍거리 = 다른 기사 댓글 쌍의 평균 1-cos (같은 기사 쌍 제외: 기사 안 이웃 몰림 3 배 교란), 실효 차원 = 공분산 고윳값 참여비 (Σλ)²/Σλ²,
  길이 통제 = 표본을 글자 수 층으로 뽑지 않고 쌍거리를 글자 수와 순위 상관으로 따로 보고 (ρ).
비교: 주제 수 (D140, ui.json vals) · 기존 댓글 쌍거리. LLM 없음."""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from scipy.stats import spearmanr
import multiview_conflict_field as CF
from issue_keywords import SRC_ALL, members

N, REP_, OUT, REP = int(os.getenv("SHAPE_N", 1000)), 5,"cache/landscape/multiview_issue_shape.json", "docs/multiview_issue_shape_report.md"


def one(X, ART, LEN, rng):
    pd_, ed_ = [], []
    for _ in range(REP_):
        ix = rng.choice(len(X), N, replace=False); x = X[ix]; a = ART[ix]
        S = x @ x.T; diff = a[:, None] != a[None, :]; iu = np.triu(diff, 1)
        pd_.append(float(1 - S[iu].mean()))
        ev = np.clip(np.linalg.eigvalsh(np.cov(x.T)), 0, None); ed_.append(float(ev.sum() ** 2 / (ev ** 2).sum()))
    return float(np.mean(pd_)), float(np.mean(ed_))


def main():
    M = members("main"); rng = np.random.default_rng(CF.SEED); res = {}
    for nm, *_ in SRC_ALL:
        for iss in M[nm]:
            name = f"{nm[:2]} · {iss}"
            try: n, TX, ART, X, LK, DL, DT = CF.load(name, rng, set())
            except BaseException as e: print("건너뜀", name, repr(e)[:60]); continue
            X = np.asarray(X, float); X /= np.linalg.norm(X, axis=1, keepdims=True); ART = np.asarray(ART)
            if len(X) < N or len(np.unique(ART)) < 5: print("작음", name, len(X)); continue
            LEN = np.array([len(t) for t in TX]); pdist, ed = one(X, ART, LEN, rng)
            res[name] = dict(n=int(len(X)), art=int(len(np.unique(ART))), pair=pdist, effdim=ed, len_med=float(np.median(LEN)))
            print(name, res[name], flush=True)
    try: ui = json.load(open("cache/landscape/multiview_ui.json", encoding="utf-8"))["issues"] or {}   # 보고서 비교 열만 (없어도 됨)
    except (FileNotFoundError, KeyError): ui = {}
    for k, r in res.items():
        v = (ui.get(k) or {}).get("vals", {}); r["topics"] = v.get("파급력 주제 수"); r["cpair"] = v.get("복잡도 댓글 쌍거리")
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ks = sorted(res, key=lambda k: -res[k]["pair"])
    def rho(a, b):
        z = [(res[k][a], res[k][b]) for k in res if res[k].get(a) is not None and res[k].get(b) is not None]
        return spearmanr([p for p, _ in z], [q for _, q in z])[0] if len(z) > 3 else float("nan")
    L = ["# 다양성 후보: 댓글 임베딩 모양 (12/08, 탐색 · 승인 전)", "", f"`python pipeline/multiview_issue_shape.py`. 이슈마다 댓글 {N} 개 표본 x {REP_} 회 (크기 통제), 쌍거리는 다른 기사 쌍만.", "",
         "| 이슈 | 댓글 | 기사 | **쌍거리 (다른 기사)** | 실효 차원 | 글자 중앙 | 주제 수 (D140) | 기존 댓글 쌍거리 |", "|---|---|---|---|---|---|---|---|"]
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"
    for k in ks: r = res[k]; L.append(f"| {k} | {r['n']} | {r['art']} | **{r['pair']:.3f}** | {r['effdim']:.1f} | {r['len_med']:.0f} | {f(r['topics'],1)} | {f(r['cpair'])} |")
    L += ["", "순위 상관 (스피어만, 이슈 간): " + " · ".join(f"{a} ↔ {b} {rho(a, b):.2f}" for a, b in (("pair", "effdim"), ("pair", "topics"), ("pair", "cpair"), ("effdim", "topics"), ("pair", "len_med"), ("effdim", "len_med"), ("pair", "art")))]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", REP)


if __name__ == "__main__": main()
