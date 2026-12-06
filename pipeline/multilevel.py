# -*- coding: utf-8 -*-
"""
D76 기사 값의 다층 추정 (설계 docs/multilevel.md, 결과 보기 전에 고정해 커밋 0d3fcc4) -> {SPLIT}/multilevel.json · index_arts.json 에 ml 덧붙임 · docs/multilevel_report.md

지표 · 주제마다 y_i ~ N(θ_i, s_i²), θ_i ~ N(μ, τ²). y = D70 요약값, s = D70 기사 안 다시 뽑기 sd.
μ · τ² = REML, 당긴 값 θ̂ = μ + B(y − μ), 신뢰도 B = τ²/(τ²+s²), τ 구간 = 기사 다시 뽑기 200.
python pipeline/multilevel.py   (social_mbti.py 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import ASP, NB, clean

SPLIT = AX.SPLIT


def reml(y, s2, it=200, tol=1e-10):
    """무작위 효과 REML (고정점 반복, τ² ≥ 0) → μ, τ², μ 의 se"""
    w = 1 / s2; mu = (w * y).sum() / w.sum()
    t2 = max(0.0, ((w * (y - mu) ** 2).sum() - (len(y) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))   # DL 시작값
    for _ in range(it):
        w = 1 / (s2 + t2); mu = (w * y).sum() / w.sum()
        new = max(0.0, (w ** 2 * ((y - mu) ** 2 - s2)).sum() / (w ** 2).sum() + 1 / w.sum())
        if abs(new - t2) < tol: t2 = new; break
        t2 = new
    w = 1 / (s2 + t2); mu = (w * y).sum() / w.sum()
    return float(mu), float(t2), float(np.sqrt(1 / w.sum()))


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    out, arts = {}, {}
    for T in order:
        X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); arts[T] = X; out[T] = {}
        for aid, name, _, poles, ref in ASP:
            ix = [k for k, x in enumerate(X) if x["v"].get(aid) is not None and (x.get("se") or {}).get(aid)]
            if len(ix) < 5: out[T][aid] = dict(n=len(ix)); continue
            y = np.array([X[k]["v"][aid] for k in ix]); s2 = np.array([X[k]["se"][aid] for k in ix]) ** 2
            mu, t2, mse = reml(y, s2)
            rg = np.random.default_rng([76, zlib.crc32(T.encode()), zlib.crc32(aid.encode())])
            Bt = []
            for _ in range(NB):
                j = rg.integers(0, len(y), len(y)); m_, t_, _ = reml(y[j], s2[j]); Bt.append((m_, np.sqrt(t_)))
            Bt = np.array(Bt); B = t2 / (t2 + s2); th = mu + B * (y - mu); psd = np.sqrt(B * s2)
            for r, k in enumerate(ix):
                X[k].setdefault("ml", {})[aid] = dict(th=float(th[r]), psd=float(psd[r]), rel=float(B[r]))
            big = np.array([X[k]["big"] for k in ix])
            out[T][aid] = dict(n=len(y), mu=mu, mu_ci=[float(np.quantile(Bt[:, 0], .025)), float(np.quantile(Bt[:, 0], .975))],
                               mean=float(y.mean()), tau=float(np.sqrt(t2)), tau_ci=[float(np.quantile(Bt[:, 1], .025)), float(np.quantile(Bt[:, 1], .975))],
                               sd_y=float(y.std(ddof=1)), se_med=float(np.sqrt(np.median(s2))), rel_med=float(np.median(B)), rel_half=float((B >= .5).mean()),
                               share_true=float(t2 / y.var(ddof=1)) if y.var() > 0 else None,
                               mean_big=float(y[big].mean()) if big.sum() >= 5 else None, mean_small=float(y[~big].mean()) if (~big).sum() >= 5 else None, ref=float(ref))
            o = out[T][aid]
            print(f"{T:<5} {aid} n {o['n']:>4} μ {mu:+.4f} · 평균 {o['mean']:+.4f} · τ {o['tau']:.4f} [{o['tau_ci'][0]:.4f}, {o['tau_ci'][1]:.4f}] · se 가운데 {o['se_med']:.4f} · 신뢰도 가운데 {o['rel_med']:.2f} · ≥.5 {100 * o['rel_half']:.0f}%")
        json.dump(clean(X), open(f"{SPLIT}/{T}/index_arts.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(clean(dict(D="D76", topic=out, order=order)), open(f"{SPLIT}/multilevel.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(out, order)


def report(out, order):
    f = lambda v, k=3: "—" if v is None else f"{v:.{k}f}"
    L = ["# D76 기사 값의 다층 추정 결과", "", "`python pipeline/multilevel.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [multilevel.md](multilevel.md) (결과 보기 전에 고정, 커밋 0d3fcc4). 네 주제 = 개발용 (D65).", "",
         "읽기: **τ** = 기사 사이 참 차이 (sd). **se** = 기사 하나의 표본 잡음 (가운데값). **신뢰도** = τ²/(τ²+se²) - 기사 값의 흔들림 가운데 참 차이 몫. **참 몫** = τ² / 기사 값 분산 - 기사 값이 퍼진 정도 가운데 잡음이 아닌 몫.", ""]
    for aid, name, _, poles, ref in ASP:
        L += [f"## {aid} {name} ({poles[0]} ↔ {poles[1]}, 기준 {ref:.3f})", "",
              "| 주제 | 기사 | μ REML [구간] | 평균 (D74) | 큰 기사 · 작은 기사 평균 | τ [구간] | se 가운데 | 신뢰도 가운데 | 신뢰도 ≥ .5 | 참 몫 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for T in order:
            o = out[T][aid]
            if "mu" not in o: L.append(f"| {T} | {o['n']} | — | | | | | | | |"); continue
            L.append(f"| {T} | {o['n']} | {f(o['mu'])} [{f(o['mu_ci'][0])}, {f(o['mu_ci'][1])}] | {f(o['mean'])} | {f(o['mean_big'])} · {f(o['mean_small'])} | {f(o['tau'])} [{f(o['tau_ci'][0])}, {f(o['tau_ci'][1])}] | {f(o['se_med'])} | {f(o['rel_med'], 2)} | {100 * o['rel_half']:.0f}% | {f(o['share_true'], 2)} |")
        L.append("")
    open("docs/multilevel_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
