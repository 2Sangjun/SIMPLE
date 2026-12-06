# -*- coding: utf-8 -*-
"""
D78 댓글 지수를 분포의 성질로 (설계 docs/curves.md, 결과 보기 전에 고정해 커밋 1e2a97d) -> {SPLIT}/curves.json · index_arts.json 에 cv 덧붙임 · docs/curves_report.md   (LLM 없음)

기사 단위 = 분포 수준 (rep 답글 받은 몫 · draw 원거리 1−cos · host 유해 평균 · side 논쟁성 4p(1−p)) + D76 REML.
변화 = 기사 안 OLS 기울기, 축 둘 (time = log₂ 경과 시간 · rank = 도착 분위) + REML, 주제 칸 곡선 (기사 다시 뽑기 200). 판정 칸 없음.
python pipeline/curves.py   (index_data.py · social_mbti.py 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import MINC, NB, clean
from multilevel import reml

SPLIT = AX.SPLIT
FEAT = [("rep", "답글 받은 몫", "상호작용성"), ("draw", "기사-댓글 원거리", "주제 이탈"), ("host", "유해 점수", "유해 표현"), ("side", "논쟁성 4p(1−p)", "의견 양극화 (보조)")]
AXES = [("time", "경과 시간", "시간이 두 배 될 때마다"), ("rank", "도착 분위", "첫 댓글 → 마지막 댓글")]
TBIN = np.arange(-6, 7)            # log₂ 시간 칸 [2^k, 2^(k+1)) 시간, 1 분 ~ 128 시간, 양 끝은 끝 칸
FLOOR = 1 / 60                     # D70 M1 과 같은 바닥 (1 분)


def qse(k, n):
    q = (k + .5) / (n + 1); return np.sqrt(q * (1 - q) / n)


def contest(s):
    """s = 가 1 · 나 0 (판정 댓글만) → 4p(1−p), 표준오차 (델타법 · 바닥)"""
    m = len(s); p = s.mean(); q = (s.sum() + .5) / (m + 1)       # 표준오차는 몫과 같이 (k+.5)/(m+1) 로 - p = 0 · 1 에서 0 이 안 되게 (11/21 바로잡음)
    return 4 * p * (1 - p), max(abs(4 * (1 - 2 * q)) * np.sqrt(q * (1 - q) / m), 4 * q * (1 - q) / m)


def level(f, y):
    if f == "rep": return y.mean(), qse(y.sum(), len(y))
    return y.mean(), max(y.std(ddof=1) / np.sqrt(len(y)), 1e-6)


def slope(x, y, binary):
    n = len(y); xm = x.mean(); Sxx = ((x - xm) ** 2).sum()
    if n < MINC or Sxx <= 0: return None
    b = ((x - xm) * (y - y.mean())).sum() / Sxx; r = y - y.mean() - b * (x - xm); s2 = (r ** 2).sum() / (n - 2)
    if binary and s2 < 1e-12: q = (y.sum() + .5) / (n + 1); s2 = q * (1 - q)
    if s2 < 1e-12: return None
    return float(b), float(np.sqrt(s2 / Sxx))


def pool(vals, ses, rg):
    """D76 REML + 기사 다시 뽑기 200 → 주제 값 · τ · 신뢰도 · 당긴 값"""
    y = np.array(vals); s2 = np.array(ses) ** 2
    if len(y) < 5: return dict(n=int(len(y))), None
    mu, t2, _ = reml(y, s2); Bt = []
    for _ in range(NB):
        j = rg.integers(0, len(y), len(y)); m_, t_, _ = reml(y[j], s2[j]); Bt.append((m_, np.sqrt(t_)))
    Bt = np.array(Bt); B = t2 / (t2 + s2)
    st = dict(n=int(len(y)), mu=mu, mu_ci=[float(np.quantile(Bt[:, 0], .025)), float(np.quantile(Bt[:, 0], .975))], mean=float(y.mean()),
              tau=float(np.sqrt(t2)), tau_ci=[float(np.quantile(Bt[:, 1], .025)), float(np.quantile(Bt[:, 1], .975))],
              se_med=float(np.sqrt(np.median(s2))), rel_med=float(np.median(B)), rel_half=float((B >= .5).mean()))
    return st, (mu + B * (y - mu), np.sqrt(B * s2), B)


def curve(arts, f, ax, rg):
    """칸마다 기사 칸 평균 (댓글 3 이상) 의 기사 평균 · 기사 다시 뽑기 95% 구간 (side = 칸 안 판정 댓글 모아 4p(1−p))"""
    bins = TBIN if ax == "time" else np.arange(10); rows = []
    ok = lambda A: np.isfinite(A[f]) & (A["lab"] if f == "side" else True)
    tot = sum(int(ok(A).sum()) for A in arts)                     # D79: 칸 몫 = 칸 댓글 수 / 전체 (보고용)
    for b in bins:
        per = []
        for A in arts:
            k = A["bin"][ax]; m = (k == b) & np.isfinite(A[f])
            if f == "side": m &= A["lab"]
            if m.sum() >= 3: per.append((A[f][m].sum(), m.sum()) if f == "side" else A[f][m].mean())
        if len(per) < 5: continue
        if f == "side":
            P = np.array(per); val = lambda Q: 4 * (Q[:, 0].sum() / Q[:, 1].sum()) * (1 - Q[:, 0].sum() / Q[:, 1].sum()); v = val(P)
            Bs = [val(P[rg.integers(0, len(P), len(P))]) for _ in range(NB)]
        else:
            P = np.array(per); v = P.mean(); Bs = [P[rg.integers(0, len(P), len(P))].mean() for _ in range(NB)]
        nc = sum(int(((A["bin"][ax] == b) & ok(A)).sum()) for A in arts)
        rows.append(dict(nc=nc, share=nc / tot if tot else None, x=float(b + .5) if ax == "time" else float((b + .5) / 10), k=int(b), m=float(v), lo=float(np.quantile(Bs, .025)), hi=float(np.quantile(Bs, .975)), n=len(per)))
    return rows


def run(T):
    IC = json.load(open(f"{SPLIT}/{T}/index_comments.json", encoding="utf-8"))["a"]
    X = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); want = {str(x["i"]): x for x in X}
    arts = []
    for i, x in want.items():
        R = sorted([r for r in IC.get(i, []) if r[0] is not None], key=lambda r: r[0]); n = len(R)
        if n < MINC: continue
        dl = np.array([np.nan if r[1] is None else max(r[1], FLOOR) for r in R], float); tx = np.log2(dl); rx = (np.arange(n) + .5) / n
        side = np.array([1.0 if r[6] == "가" else 0.0 if r[6] == "나" else np.nan for r in R])
        A = dict(i=x["i"], x=x, rep=np.array([1.0 if (r[4] or 0) > 0 else 0.0 for r in R]), draw=np.array([np.nan if len(r) < 9 or r[8] is None else r[8] for r in R], float),
                 host=np.array([np.nan if r[5] is None else r[5] for r in R], float), side=side, lab=np.isfinite(side), ax=dict(time=tx, rank=rx),
                 bin=dict(time=np.where(np.isfinite(tx), np.clip(np.floor(np.nan_to_num(tx, nan=-99)), TBIN[0], TBIN[-1]), -999).astype(int), rank=np.minimum((rx * 10).astype(int), 9)))
        arts.append(A)
    out = dict(level={}, slope={a: {} for a, *_ in AXES}, curve={a: {} for a, *_ in AXES}, n=len(arts))
    for f, *_ in FEAT:
        rg = np.random.default_rng([78, zlib.crc32(T.encode()), zlib.crc32(f.encode())])
        ids, v, s = [], [], []
        for A in arts:
            if f == "side":
                if A["lab"].sum() < MINC: continue
                val, se = contest(A["side"][A["lab"]])
            else:
                y = A[f][np.isfinite(A[f])]
                if len(y) < MINC: continue
                val, se = level(f, y)
            ids.append(A); v.append(val); s.append(se)
        st, sh = pool(v, s, rg); out["level"][f] = st
        if sh:
            for k, A in enumerate(ids): A["x"].setdefault("cv", {"lv": {}, "sl": {"time": {}, "rank": {}}})["lv"][f] = dict(v=v[k], se=s[k], th=float(sh[0][k]), psd=float(sh[1][k]), rel=float(sh[2][k]))
        for ax, *_ in AXES:
            out["curve"][ax][f] = curve(arts, f, ax, rg)
            if f == "side": continue
            ids, v, s = [], [], []
            for A in arts:
                m = np.isfinite(A[f]) & np.isfinite(A["ax"][ax]); r = slope(A["ax"][ax][m], A[f][m], f == "rep") if m.sum() >= MINC else None
                if r: ids.append(A); v.append(r[0]); s.append(r[1])
            st, sh = pool(v, s, rg); out["slope"][ax][f] = st
            if sh:
                for k, A in enumerate(ids): A["x"].setdefault("cv", {"lv": {}, "sl": {"time": {}, "rank": {}}})["sl"][ax][f] = dict(v=v[k], se=s[k], th=float(sh[0][k]), psd=float(sh[1][k]), rel=float(sh[2][k]))
    json.dump(clean(X), open(f"{SPLIT}/{T}/index_arts.json", "w", encoding="utf-8"), ensure_ascii=False)
    g = lambda o, k="rel_med": "—" if not o or k not in o else f"{o[k]:.2f}"
    print(f"{T}: 기사 {len(arts)} · 수준 신뢰도 " + " · ".join(f"{f} {g(out['level'][f])}" for f, *_ in FEAT)
          + " · 기울기 신뢰도 (시간 / 분위) " + " · ".join(f"{f} {g(out['slope']['time'].get(f))}/{g(out['slope']['rank'].get(f))}" for f, *_ in FEAT[:3]))
    return out


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]
    out = {T: run(T) for T in order}
    json.dump(clean(dict(D="D78", feat=FEAT, axes=AXES, tbin=TBIN.tolist(), topic=out, order=order)), open(f"{SPLIT}/curves.json", "w", encoding="utf-8"), ensure_ascii=False)
    report(out, order)


def report(out, order):
    f3 = lambda v: "—" if v is None else f"{v:+.4f}"
    ci = lambda o: "—" if not o or "mu" not in o else f"{f3(o['mu'])} [{f3(o['mu_ci'][0])}, {f3(o['mu_ci'][1])}]"
    L = ["# D78 댓글 지수 - 분포의 성질 결과", "", "`python pipeline/curves.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [curves.md](curves.md) (결과 보기 전에 고정, 커밋 1e2a97d). 네 주제 = 개발용 (D65). 판정 칸 없음 - 값 [95% 구간] · 기사 신뢰도 (D76).", "",
         "## 기사 단위 = 분포 수준", "", "| 재료 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
    for f, nm, asp in FEAT:
        L.append(f"| {nm} ({asp}) | " + " | ".join(f"{ci(out[T]['level'][f])} · τ {out[T]['level'][f].get('tau', 0):.4f} · 신뢰도 {out[T]['level'][f].get('rel_med', 0):.2f}" if out[T]['level'][f].get('mu') is not None else "—" for T in order) + " |")
    for ax, an, unit in AXES:
        L += ["", f"## 변화 - 축 = {an} (기울기 = {unit})", "", "| 재료 | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
        for f, nm, asp in FEAT[:3]:
            L.append(f"| {nm} | " + " | ".join(f"{ci(out[T]['slope'][ax][f])} · 신뢰도 {out[T]['slope'][ax][f].get('rel_med', 0):.2f}" if out[T]['slope'][ax][f].get('mu') is not None else "—" for T in order) + " |")
    L += ["", "주제 곡선 (칸마다 기사 평균 · 95% 구간) 은 curves.json 의 topic.{주제}.curve 에, 화면에서 축을 골라 봄.", ""]
    open("docs/curves_report.md", "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
