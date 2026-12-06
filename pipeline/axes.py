# -*- coding: utf-8 -*-
"""
사회적 축 넷 (D57, 11/18 승인) -> {SPLIT}/{주제}/axes.json   (LLM 없음, 화면 = /axes, axes_template.html)

선행 계산식 그대로 (근거: docs/social_axes_research.md 7 절, 검증: experiments/fb1112/axes_eval.py)
  주목도     언론 현저성 = 쟁점 기사 몫 · 독자 인기 = 기사당 댓글 (Nagornyy & Koltsova 2017)
  의제 괴리   주제: 기사 몫 vs 댓글 몫의 젠슨-섀넌 거리 (밑 2) · 정규화 엔트로피 (Pinto 외 2019)
             쟁점: 댓글 몫 ÷ 기사 몫 (= 주목도 평면에서 대각선과의 거리, 따로 점수로 세우지 않음)
  지속↔폭발  수명 = 기사가 나온 12시간 칸 수 (Figueras 외 2022) · 정점 몫 = 정점 칸 댓글 ÷ 정점 ±7 칸 댓글 (Lehmann 외 2012)
  논쟁성     대립 = 4p(1−p), p = 편 가 몫 (Jang 외 2017 contention), 편 판정 댓글 30 이상 쟁점만
구간: 쟁점 안 기사 다시 뽑기 200 번 2.5 ~ 97.5% (쟁점 값) · 모든 쟁점의 기사를 같이 다시 뽑기 (주제 JSD · H)
손 값: 칸 12시간 · 창 ±7 칸 · 편 판정 30 (D57) · 화면에 싣는 쟁점 = 기사 10 이상 (작은 쟁점은 구간이 넓어 색이 안 칠해짐)
시간 따라 (11/18 개발자 '시계열 변화가 노벨티 - 애니메이션으로 추적'): 6 시간마다, 그 시각 ±12 시간 창 (24 시간)
  쟁점마다 창 안 기사 수 a · 댓글 수 c (댓글은 기사 쓴 시각에 둠 - 댓글 97.5% 가 첫 댓글 하루 안, censor_check) · 몫 비 lr = log(댓글 몫 ÷ 기사 몫)
  주제마다 JSD · 대립. 구간 = 포아송 다시 뽑기 (기사마다 무게 ~ Poisson(1), Hanley & MacGibbon 2006) 200 번 2.5 ~ 97.5%
  움직임 검정: 쟁점 안 lr 의 시간 변동 (쟁점 평균 뺀 제곱합, 기사 수 무게) 과 JSD 시간 분산을, 쟁점 안에서 댓글 수를 기사끼리 섞은
  영분포 200 번과 견줌 → p. 섞으면 기사 시각 · 기사 수는 그대로, '언제 댓글이 몰렸나' 만 지워짐 (D53 의 시각 섞기와 같은 생각)
펼치기: {주제}/axes_arts.json = 쟁점마다 기사 [번호, 시각, 댓글 수, 제목, 언론사, 주소, 표본 댓글 수, 공감, 비공감] + 편 이름 (side.json)
누가 먼저 (11/18): lead.issues[쟁점] = 6 시간 칸 기사 수 x · 댓글 수 y (실제 단 시각) · 그레인저 p · BH q · 시차 상관 (leadlag 참고)
쟁점별 대립 시간값 (11/18): time.con_i · con_i_lo · con_i_hi · con_n · con_move_p (contention_t 참고)
보이는 여론 쏠림 (11/19 후보): vis.issues[쟁점] = 공감 위 10 개 다수 편 몫 − 전체 (visible_skew 참고) · vis.alt = 위 5 · 20 개
대화 (11/19, D60): talk.issues[쟁점] = 답글 받은 표본 댓글 몫 (talk 참고) · talk.alt = 댓글당 답글 수 · 기사 표본 5 이상
공감 집중 · 보이는 댓글 적대 · 정서 양극화 (11/19, D60): conc · vis_emo · aff (likes_conc · vis_emo · aff_pol 참고, 적대 = D50 점수)
새 칸의 시간 변화 (11/19, D60): time.m[측정] = {g, v, lo, hi, n, move_p, move_ratio} (art_time 참고)
python pipeline/axes.py [주제 ...]        (SPLIT_DIR 없으면 데모 폴더, 주제 없으면 meta.json order 전부)
"""
import json, os, sys
import numpy as np
SPLIT = os.getenv('SPLIT_DIR', 'cache/spread_demo_1103'); BIN = 12; WIN = 7; MINSIDE = 30; MINART = 10; NB = 200
rng = np.random.default_rng(0)


def J(T, f):
    p = f"{SPLIT}/{T}/{f}.json"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def H(p):
    p = np.asarray([x for x in p if x > 0], float); p = p / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0


def JSD(p, q):
    np.seterr(divide="ignore", invalid="ignore")
    p = np.asarray(p, float) / np.sum(p); q = np.asarray(q, float) / np.sum(q); m = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / b), 0)))
    return float(np.sqrt(max((kl(p, m) + kl(q, m)) / 2, 0)))


def ci(x): x = np.asarray([v for v in x if v is not None and np.isfinite(v)]); return [float(np.quantile(x, .025)), float(np.quantile(x, .975))] if len(x) > 20 else None


def shape(h, rc, nb):
    k = (h // BIN).astype(int); ab = np.bincount(k, minlength=nb); cb = np.bincount(k, weights=rc, minlength=nb)
    pk = int(np.argmax(cb)); lo, hi = max(0, pk - WIN), min(nb, pk + WIN + 1); tot = cb[lo:hi].sum()
    return int((ab > 0).sum()), (float(cb[pk] / tot) if tot else None), pk


def curve(h, rc, nb):          # 정점 ±7 칸 (12시간) 댓글 몫 - Lehmann 외 2012 그림 (정점에 맞춰 겹침)
    k = (h // BIN).astype(int); cb = np.bincount(k, weights=rc, minlength=nb); pk = int(np.argmax(cb)); tot = cb[max(0, pk - WIN):pk + WIN + 1].sum()
    return [round(float(cb[q] / tot), 4) if 0 <= q < nb and tot else None for q in range(pk - WIN, pk + WIN + 1)]


def run(T):
    b = J(T, "base"); A = b["articles"]; nm = b["issues"]["names"]; CR = J(T, "cmrel").get("leaves", {}); L = J(T, "likes").get("arts", {})
    side = {}
    for v in CR.values():
        for i, (x, y) in (v.get("arts") or {}).items(): side[int(i)] = (x, y)
    ok = [i for i, a in enumerate(A) if a.get("g") is not None and a.get("h") is not None]
    h = np.array([A[i]["h"] for i in ok], float); rc = np.array([A[i].get("rc") or 0 for i in ok], float); g = np.array([A[i]["g"] for i in ok])
    sa = np.array([side.get(i, (0, 0))[0] for i in ok], float); sb = np.array([side.get(i, (0, 0))[1] for i in ok], float)
    lk = np.array([L[str(i)][4] if str(i) in L else 0 for i in ok], float); dl = np.array([L[str(i)][5] if str(i) in L else 0 for i in ok], float)
    nb = int(h.max() // BIN) + 1; G = sorted(set(g.tolist())); ix = {q: np.nonzero(g == q)[0] for q in G}
    MA = np.array([len(ix[q]) for q in G], float); PA = np.array([rc[ix[q]].sum() for q in G])
    # 주제 층 - 의제 괴리 · 다양성 (구간: 쟁점마다 기사 다시 뽑기를 같이)
    bj, bhm, bhp = [], [], []
    for _ in range(NB):
        ma = MA.copy(); pa = np.array([rc[rng.choice(ix[q], len(ix[q]))].sum() for q in G])
        bj.append(JSD(ma, pa)); bhp.append(H(pa))
    day = []
    for d0 in range(0, nb, 2):
        m = (h // BIN >= d0) & (h // BIN < d0 + 2)
        ma = np.array([(m & (g == q)).sum() for q in G], float); pa = np.array([rc[m & (g == q)].sum() for q in G])
        day.append({"d": d0 // 2, "art": int(ma.sum()), "cm": int(pa.sum()), "jsd": JSD(ma, pa) if ma.sum() >= 20 and pa.sum() >= 200 else None})
    t0 = (b.get("issue") or {}).get("t0")
    out = {"topic": T, "n_art": int(MA.sum()), "n_cm": int(PA.sum()), "n_iss": len(G), "bins": nb, "t0": t0,
           "jsd": JSD(MA, PA), "jsd_ci": ci(bj), "H_media": H(MA), "H_public": H(PA), "H_public_ci": ci(bhp),
           "cpa": float(PA.sum() / MA.sum()), "day": day, "issues": []}
    for j, q in enumerate(G):
        I = ix[q]
        if len(I) < MINART: continue
        life, fp, pk = shape(h[I], rc[I], nb); ns = sa[I].sum() + sb[I].sum()
        con = float(4 * sa[I].sum() / ns * (1 - sa[I].sum() / ns)) if ns >= MINSIDE else None
        br, bl, bf, bc = [], [], [], []
        for _ in range(NB):
            r = rng.choice(I, len(I)); c = rc[r].sum()
            br.append(np.log((c / PA.sum()) / (MA[j] / MA.sum())) if c > 0 else None); bl.append(np.log1p(c / len(I)))
            l_, f_, _p = shape(h[r], rc[r], nb); bf.append(f_)
            n2 = sa[r].sum() + sb[r].sum(); bc.append(4 * sa[r].sum() / n2 * (1 - sa[r].sum() / n2) if n2 >= MINSIDE else None)
        out["issues"].append({"g": int(q), "name": nm[q], "n": int(MA[j]), "cm": int(PA[j]),
            "ma": float(MA[j] / MA.sum()), "pa": float(PA[j] / PA.sum()),
            "lr": float(np.log((PA[j] / PA.sum()) / (MA[j] / MA.sum()))) if PA[j] > 0 else None, "lr_ci": ci(br),
            "cpa": float(PA[j] / MA[j]), "life": life, "fp": fp, "curve": curve(h[I], rc[I], nb), "fp_ci": ci(bf), "peak_h": pk * BIN,
            "con": con, "con_ci": ci(bc) if con is not None else None, "n_side": int(ns),
            "like": float(lk[I].sum() / (lk[I].sum() + dl[I].sum())) if lk[I].sum() + dl[I].sum() else None})
    out["time"] = timeline(h, rc, g, G, sa, sb)
    CMS = cm_sample(T, A, G)
    out["lead"] = leadlag(h, g, G, CMS)
    out["time"].update(contention_t(out["time"]["t"], G, CMS))
    out["talk"] = {"issues": talk(T, A, G), "alt": {"rate": {g_: v_["v"] for g_, v_ in talk(T, A, G, stat="rate", nb=1).items()}, "mn5": {g_: v_["v"] for g_, v_ in talk(T, A, G, mn=5, nb=1).items()}}}
    out["art_gap"] = {"issues": art_gap(A, G), "alt": {"eq": {g_: v_["v"] for g_, v_ in art_gap(A, G, weight=False, nb=1).items()}}}
    out["cm_div"] = {"issues": cm_div(T, A, G), "alt": {"w": {g_: v_["v"] for g_, v_ in cm_div(T, A, G, weight=True, nb=1).items()}, "mn20": {g_: v_["v"] for g_, v_ in cm_div(T, A, G, mn=20, nb=1).items()}}}
    out["top_share"] = {"k": VK, "issues": top_share(T, A, G), "alt": {str(k_): {g_: v_["v"] for g_, v_ in top_share(T, A, G, k=k_, nb=1).items()} for k_ in (5, 20)}}
    ST = art_stats(T, A, G); out["time"]["m"] = {}
    for m_ in ART_T:
        out["time"]["m"][m_] = art_time(m_, out["time"]["t"], ST[m_])
        print(f"{T}: {ART_T[m_]} 시간 변화 p {out['time']['m'][m_]['move_p']:.3f} (×{out['time']['m'][m_]['move_ratio'] or 0:.2f})")
    del ST
    out["conc"] = {"issues": likes_conc(T, A, G), "alt": {"mn30": {g_: v_["v"] for g_, v_ in likes_conc(T, A, G, mn=30, nb=1).items()}, "log": {g_: v_["v"] for g_, v_ in likes_conc(T, A, G, log=True, nb=1).items()}}}
    out["vis_emo"] = {"k": VK, "issues": vis_emo(T, A, G), "alt": {str(k_): {g_: v_["v"] for g_, v_ in vis_emo(T, A, G, k=k_, nb=1).items()} for k_ in (5, 20)}}
    out["aff"] = {"side": aff_pol(T, G), "rel": aff_pol(T, G, by="rel"), "issues": aff_issue(T, G), "alt": {"mn20": {g_: v_["v"] for g_, v_ in aff_issue(T, G, mn=20, nb=1).items()}}}
    print(f"{T}: 정서 양극화 D (편) {out['aff']['side'].get('D')} p {out['aff']['side'].get('p')} n {out['aff']['side']['n_out']}/{out['aff']['side']['n_in']} · (반박/지지) {out['aff']['rel'].get('D')} p {out['aff']['rel'].get('p')}")
    out["vis"] = {"k": VK, "issues": visible_skew(T, A, G), "alt": {str(k_): {g_: v_["vis"] for g_, v_ in visible_skew(T, A, G, k=k_, nb=1).items()} for k_ in (5, 20)}}
    # 펼치기용 기사 목록 (쟁점 → 기사 → 댓글, 댓글은 화면이 cm/{쟁점}.json 을 받음) - base.json (13MB) 대신 가벼운 판
    SD = J(T, "side").get("leaves", {})
    arts = {str(q): [] for q in G}
    for i, a in enumerate(A):
        if a.get("g") is None or a.get("h") is None: continue
        r = L.get(str(i))
        arts[str(a["g"])].append([i, round(a["h"], 2), a.get("rc") or 0, a.get("ti") or "", a.get("s") or "", a.get("u") or "", a.get("nc") or 0, r[4] if r else 0, r[5] if r else 0])
    camps = {k: v.get("names") for k, v in SD.items() if v.get("names")}
    json.dump({"arts": arts, "camps": camps}, open(f"{SPLIT}/{T}/axes_arts.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(out, open(f"{SPLIT}/{T}/axes.json", "w", encoding="utf-8"), ensure_ascii=False)
    L_ = out["lead"]; print(f"{T}: 누가 먼저 - 검정 쟁점 {L_['n_test']} · 댓글→기사 q<.05 {L_['c2a_sig']} · 기사→댓글 q<.05 {L_['a2c_sig']} · 대립 움직임 p {out['time']['con_move_p']:.3f} (×{out['time']['con_move_ratio'] or 0:.2f})")
    tm = out["time"]; print(f"{T}: 움직임 p {tm['move_p']:.3f} (×{tm['move_ratio']:.2f}) · JSD 시간 p {tm['jsd_p']:.3f} (×{tm['jsd_ratio']:.2f}) · 칸 {len(tm['t'])}")
    print(f"{T}: 쟁점 {len(out['issues'])}/{len(G)} · JSD {out['jsd']:.3f} {out['jsd_ci']} · H {out['H_media']:.2f}/{out['H_public']:.2f}")


STEP, HALF, NR = 6, 12, 200


def timeline(h, rc, g, G, sa, sb, step=None, half=None, nr=None, mina=3):
    step, half, nr = step or STEP, half or HALF, nr or NR      # 기본 = D57 · D58 값, validate.py 강건성 대안이 바꿈
    ts = np.arange(0, h.max() + step, step)
    W = (np.abs(h[None, :] - ts[:, None]) <= half).astype(float)            # 칸 × 기사
    O = (g[:, None] == np.array(G)[None, :]).astype(float)                  # 기사 × 쟁점
    def frame(w):                                                            # w = 기사 무게 → 칸 × 쟁점 a · c
        return W @ (O * w[:, None]), W @ (O * (w * rc)[:, None])
    def lr_of(A, C):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log((C / C.sum(1, keepdims=True)) / (A / A.sum(1, keepdims=True)))
    def jsd_rows(A, C): return np.array([JSD(a, c) if a.sum() >= 20 and c.sum() >= 200 else np.nan for a, c in zip(A, C)])
    one = np.ones(len(h)); A, C = frame(one); LR = lr_of(A, C); JS = jsd_rows(A, C)
    SA, SB = W @ sa, W @ sb
    with np.errstate(divide="ignore", invalid="ignore"): CON = np.where(SA + SB >= 30, 4 * SA / (SA + SB) * (1 - SA / (SA + SB)), np.nan)
    bl, bj, bc = [], [], []
    for _ in range(nr):
        w = rng.poisson(1.0, len(h)).astype(float); Ab, Cb = frame(w); bl.append(lr_of(Ab, Cb)); bj.append(jsd_rows(Ab, Cb))
        a_, b_ = W @ (sa * w), W @ (sb * w)
        with np.errstate(divide="ignore", invalid="ignore"): bc.append(np.where(a_ + b_ >= 30, 4 * a_ / (a_ + b_) * (1 - a_ / (a_ + b_)), np.nan))
    q = lambda B: (np.nanquantile(np.array(B), .025, 0), np.nanquantile(np.array(B), .975, 0))
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        lrl, lrh = q(bl); jl, jh = q(bj); cl, chh = q(bc)
    # 움직임 검정 - 댓글 수를 쟁점 안 기사끼리 섞기
    def move(A, C):
        L = lr_of(A, C); ok = (A >= mina) & np.isfinite(L); s = 0.0
        for j in range(L.shape[1]):
            m = ok[:, j]
            if m.sum() >= 3: x, w = L[m, j], A[m, j]; s += float((w * (x - np.average(x, weights=w)) ** 2).sum())
        J = jsd_rows(A, C); return s, float(np.nanvar(J))
    s0, j0 = move(A, C); ns, nj = [], []
    for _ in range(nr):
        rp = rc.copy()
        for q_ in G:
            ii = np.nonzero(g == q_)[0]; rp[ii] = rp[rng.permutation(ii)]
        a2, c2 = W @ O, W @ (O * rp[:, None]); s_, j_ = move(a2, c2); ns.append(s_); nj.append(j_)
    r = lambda v, k: None if not np.isfinite(v) else round(float(v), k)
    return {"step": step, "half": half, "t": ts.tolist(),
            "a": A.astype(int).T.tolist(), "c": C.astype(int).T.tolist(),
            "lr": [[r(v, 3) for v in row] for row in LR.T], "lr_lo": [[r(v, 3) for v in row] for row in lrl.T], "lr_hi": [[r(v, 3) for v in row] for row in lrh.T],
            "jsd": [r(v, 3) for v in JS], "jsd_lo": [r(v, 3) for v in jl], "jsd_hi": [r(v, 3) for v in jh],
            "con": [r(v, 3) for v in CON], "con_lo": [r(v, 3) for v in cl], "con_hi": [r(v, 3) for v in chh],
            "n_art": A.sum(1).astype(int).tolist(), "n_cm": C.sum(1).astype(int).tolist(), "g": [int(x) for x in G],
            "move_p": (1 + sum(x >= s0 for x in ns)) / (1 + nr), "move_ratio": s0 / float(np.mean(ns)),
            "jsd_p": (1 + sum(x >= j0 for x in nj)) / (1 + nr), "jsd_ratio": j0 / float(np.mean(nj))}


def cm_sample(T, A, G):
    """표본 댓글 (cm/{쟁점}.json) → 쟁점마다 [댓글 시각, 무게, 편]. 무게 = 기사 실제 댓글 수 ÷ 그 기사 표본 수 (기사마다 표본 비율이 달라서)"""
    out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        rows = []
        if os.path.exists(f):
            C = json.load(open(f, encoding="utf-8"))
            for i, R in C.get("a", {}).items():
                if not R: continue
                w = max(A[int(i)].get("rc") or 0, len(R)) / len(R)
                rows += [(r[0], w, r[6], int(i), r[0] - r[1]) for r in R if r[0] is not None]   # 시각 · 무게 · 편 · 기사 · 기사 시각
        out[q] = rows
    return out


LB, LMAX = 6, 4   # 누가 먼저: 칸 6 시간 (겹치지 않음), 시차 1 ~ 4 칸 (6 ~ 24 시간)


def leadlag(h, g, G, CMS, lb=None, lmax=None, tail=24):
    """누가 먼저 (Neuman 외 2014 - 보도 양과 관심 양의 그레인저 인과). 쟁점마다 6 시간 칸 기사 수 x · 댓글 수 y (실제 단 시각, 표본 × 무게)
    log1p 수준, 시차 = VAR AIC 로 1 ~ 4 칸, 양쪽 F 검정 (statsmodels). 주제 안 BH 보정 q. 칸 16 개 · 기사 20 개 이상 쟁점만.
    주의: 댓글은 기사에 달리므로 기사 → 댓글 은 반쯤 기계적. 뜻있는 쪽은 댓글 → 기사 (관심이 늘면 언론이 더 쓰나)."""
    LB_, LMAX_ = lb or LB, lmax or LMAX
    import warnings
    from statsmodels.tsa.api import VAR
    from statsmodels.tsa.stattools import grangercausalitytests
    nb = int((h.max() + tail) // LB_) + 1          # 기간 끝 + 하루까지 (수집이 늦은 주제는 몇 달 뒤 댓글까지 있음 - 11/18 지방선거 145 일)
    res, ps = {}, []
    for q in G:
        x = np.bincount((h[g == q] // LB_).astype(int), minlength=nb).astype(float)
        R = CMS[q]; y = np.zeros(nb)
        for t_, w_, *_ in R:
            if t_ < nb * LB_: y[int(t_ // LB_)] += w_
        nz = np.nonzero(x + y)[0]
        r = {"x": x.astype(int).tolist(), "y": [round(v) for v in y], "bin": LB_}
        if len(nz) and x.sum() >= 20:
            a, b = nz.min(), nz.max() + 1; X = np.log1p(np.column_stack([x[a:b], y[a:b]]))
            if b - a >= 16 and X[:, 0].std() > 0 and X[:, 1].std() > 0:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try: lag = max(1, int(VAR(X).select_order(LMAX_).aic))
                    except Exception: lag = 1
                    lag = min(lag, LMAX_)
                    try:
                        c2a = grangercausalitytests(X[:, [0, 1]], [lag], verbose=False)[lag][0]["ssr_ftest"][1]   # 댓글 → 기사
                        a2c = grangercausalitytests(X[:, [1, 0]], [lag], verbose=False)[lag][0]["ssr_ftest"][1]   # 기사 → 댓글
                    except Exception: c2a = a2c = None
                xc = []
                for L_ in range(-LMAX_, LMAX_ + 1):     # 시차 상관: + = 기사가 앞섬 (기사 t → 댓글 t+L)
                    u, v = (X[:len(X) - L_, 0], X[L_:, 1]) if L_ >= 0 else (X[-L_:, 0], X[:len(X) + L_, 1])
                    xc.append(round(float(np.corrcoef(u, v)[0, 1]), 3) if len(u) > 3 and u.std() > 0 and v.std() > 0 else None)
                r.update({"n": int(b - a), "lag": lag, "a2c": a2c, "c2a": c2a, "xc": xc, "from": int(a)})
                if c2a is not None: ps += [(q, "c2a", c2a), (q, "a2c", a2c)]
        res[str(q)] = r
    if ps:                                     # BH 보정 (주제 안 모든 검정)
        o = sorted(range(len(ps)), key=lambda i: ps[i][2]); m = len(ps); qv = [0] * m; prev = 1
        for rank in range(m, 0, -1): i = o[rank - 1]; prev = min(prev, ps[i][2] * m / rank); qv[i] = prev
        for (q, k, _), v in zip(ps, qv): res[str(q)][k + "_q"] = float(v)
    n = sum(1 for r in res.values() if r.get("c2a") is not None)
    return {"issues": res, "n_test": n, "c2a_sig": sum(1 for r in res.values() if (r.get("c2a_q") or 1) < .05), "a2c_sig": sum(1 for r in res.values() if (r.get("a2c_q") or 1) < .05)}


def contention_t(ts, G, CMS, half=None, nmin=30, nr=None):
    """쟁점별 대립의 시간값: 그 시각 ±12 시간에 달린 편 판정 댓글로 4p(1−p) (30 개 이상). 구간 = 댓글마다 포아송 무게 200 번.
    움직임 검정 = 쟁점 안에서 기사 시각을 기사끼리 섞은 200 번과 견줌 (댓글은 제 기사에 묶인 채 함께 옮겨짐 - 같은 기사 댓글끼리
    편이 몰리는 묶임을 지킴. 댓글 하나씩 섞으면 묶임이 깨져 영분포가 좁아짐, 11/18 첫 판 ×8 ~ ×23 이 그 탓) - 시간 변동 (판정 수 무게 제곱합)."""
    half, nr = half or HALF, nr or NR
    ts = np.asarray(ts, float); CON, LO, HI, NN = [], [], [], []; s0 = 0.0; null = np.zeros(nr)
    for q in G:
        R = [(t_, s_, i_, h_) for t_, _, s_, i_, h_ in CMS[q] if s_ in ("가", "나")]
        if not R: CON.append([None] * len(ts)); LO.append([None] * len(ts)); HI.append([None] * len(ts)); NN.append([0] * len(ts)); continue
        tt = np.array([r[0] for r in R]); ga = np.array([r[1] == "가" for r in R], float)
        W = (np.abs(tt[None, :] - ts[:, None]) <= half).astype(np.float32)
        def con(a, n):
            with np.errstate(all="ignore"): return np.where(n >= nmin, 4 * (a / n) * (1 - a / n), np.nan)
        n = W.sum(1); c = con(W @ ga, n)
        B = rng.poisson(1.0, (len(R), nr)).astype(np.float32); cb = con(W @ (B * ga[:, None]), W @ B)
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore"); lo, hi = np.nanquantile(cb, .025, 1), np.nanquantile(cb, .975, 1)
        r_ = lambda v: None if not np.isfinite(v) else round(float(v), 3)
        CON.append([r_(v) for v in c]); LO.append([r_(v) for v in lo]); HI.append([r_(v) for v in hi]); NN.append(n.astype(int).tolist())
        def var(cc):
            m = np.isfinite(cc)
            return float((n[m] * (cc[m] - np.average(cc[m], weights=n[m])) ** 2).sum()) if m.sum() >= 3 else 0.0
        s0 += var(c)
        arts = np.array([r[2] for r in R]); ah = np.array([r[3] for r in R]); ua, inv = np.unique(arts, return_inverse=True)
        h0 = np.array([ah[inv == u].mean() for u in range(len(ua))])
        for k in range(nr):
            tp = tt - ah + h0[rng.permutation(len(ua))][inv]; Wp = (np.abs(tp[None, :] - ts[:, None]) <= half).astype(np.float32); npk = Wp.sum(1)
            cc = con(Wp @ ga, npk); m_ = np.isfinite(cc)
            null[k] += float((npk[m_] * (cc[m_] - np.average(cc[m_], weights=npk[m_])) ** 2).sum()) if m_.sum() >= 3 else 0.0
    return {"con_i": CON, "con_i_lo": LO, "con_i_hi": HI, "con_n": NN,
            "con_move_p": float((1 + (null >= s0).sum()) / (1 + nr)), "con_move_ratio": float(s0 / null.mean()) if null.mean() else None}


VK = 10   # 보이는 댓글 = 기사마다 공감 많은 10 개 (네이버 첫 화면 · Zhou & Herring 2023 · Böwing & Gildersleve 2024 가 첫 10 개를 봄)


def visible_skew(T, A, G, k=VK, nb=200):
    """보이는 여론 쏠림 (11/19 후보, 체크리스트 7): 공감 많은 댓글 (기사마다 위 k 개) 에서 다수 편 몫 − 판정 댓글 전체에서 다수 편 몫.
    + = 보이는 곳에서 다수 편이 실제보다 더 커 보임 (침묵의 나선 쪽) · − = 소수 편이 더 보임. 다수 편 = 전체 판정 댓글로 정함.
    기사 무게 = 기사 실제 댓글 수 ÷ 표본 수 (cm_sample 과 같음). 구간 = 기사 다시 뽑기. 위 k 개 중 판정 댓글 30 미만 쟁점은 뺌.
    주의: 표본에 공감순으로 모은 댓글이 섞여 있어 (특검 21.7%) '전체' 도 이미 공감 쪽으로 기움 → 쏠림을 작게 잼"""
    out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        C = json.load(open(f, encoding="utf-8")); arts = []
        for i, R in C.get("a", {}).items():
            if not R: continue
            w = max(A[int(i)].get("rc") or 0, len(R)) / len(R)
            top = set(sorted(range(len(R)), key=lambda n: -(R[n][4] or 0))[:k])
            ga_all = sum(1 for r in R if r[6] == "가"); na_all = sum(1 for r in R if r[6] == "나")
            ga_top = sum(1 for n in top if R[n][6] == "가"); na_top = sum(1 for n in top if R[n][6] == "나")
            arts.append((w, ga_all, na_all, ga_top, na_top))
        if not arts: continue
        X = np.array(arts, float)
        def skew(X):
            ga = (X[:, 0] * X[:, 1]).sum(); na = (X[:, 0] * X[:, 2]).sum(); gt = (X[:, 0] * X[:, 3]).sum(); nt = (X[:, 0] * X[:, 4]).sum()
            if ga + na == 0 or gt + nt == 0: return None, None
            pa = ga / (ga + na); pt = gt / (gt + nt); maj = "가" if pa >= .5 else "나"
            return (pt - pa) if maj == "가" else ((1 - pt) - (1 - pa)), maj
        ntop = int(X[:, 3].sum() + X[:, 4].sum())
        if ntop < 30: continue
        v, maj = skew(X)
        bs = []
        for _ in range(nb):
            Xb = X[rng.integers(0, len(X), len(X))]; ga = (Xb[:, 0] * Xb[:, 1]).sum(); na = (Xb[:, 0] * Xb[:, 2]).sum(); gt = (Xb[:, 0] * Xb[:, 3]).sum(); nt = (Xb[:, 0] * Xb[:, 4]).sum()
            if ga + na and gt + nt:
                pa, pt = ga / (ga + na), gt / (gt + nt); bs.append((pt - pa) if maj == "가" else (pa - pt))
        out[str(q)] = {"vis": round(float(v), 4), "maj": maj, "n_top": ntop, "n_all": int(X[:, 1].sum() + X[:, 2].sum()),
                       "se": round(float(np.std(bs)), 4) if len(bs) > 20 else None, "ci": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)] if len(bs) > 20 else None}
    return out


def talk(T, A, G, stat="share", mn=1, nb=200):
    """대화 (11/19, D60 댓글 ↔ 댓글 × 상호작용): 표본 댓글 중 답글을 받은 댓글 몫 (stat="share") 또는 댓글당 답글 수 (stat="rate").
    답글을 부르는 댓글 = 상호작용성 (Ziegele, Breiner & Quiring 2014 의 종속 변수 - 초록 확인). 기사 무게 = 실제 댓글 ÷ 표본 (cm_sample 과 같음).
    표본 댓글이 mn 개 미만인 기사는 뺌 · 쟁점 판정 댓글 30 미만이면 뺌. 구간 = 기사 다시 뽑기.
    주의: 답글은 수집한 것만 셈 (nrep) · 표본에 공감순 댓글이 섞여 (공감 많은 댓글이 답글도 많음) 수준은 위로 기움 - 쟁점끼리 견주기용"""
    out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        C = json.load(open(f, encoding="utf-8")); X = []
        for i, R in C.get("a", {}).items():
            if len(R) < mn: continue
            w = max(A[int(i)].get("rc") or 0, len(R)) / len(R)
            X.append((w, len(R), sum(1 for r in R if r[9]), sum(r[9] or 0 for r in R)))
        if not X: continue
        X = np.array(X, float)
        if X[:, 1].sum() < 30: continue
        col = 2 if stat == "share" else 3
        val = lambda Y: float((Y[:, 0] * Y[:, col]).sum() / (Y[:, 0] * Y[:, 1]).sum())
        bs = [val(X[rng.integers(0, len(X), len(X))]) for _ in range(nb)] if nb > 1 else []
        out[str(q)] = {"v": round(val(X), 4), "n": int(X[:, 1].sum()), "n_art": len(X),
                       "se": round(float(np.std(bs)), 4) if len(bs) > 20 else None, "ci": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)] if len(bs) > 20 else None}
    return out


_HOST = None
def host():
    """D50 적대 점수 (cache/hostile/scores.json, pipeline/hostile.py) → {글 앞 80 자 (공백 정리): 적대 점수 = 1 − clean}. 표본 댓글 글이 80 자로 잘려 있어 앞 80 자로 맞춤 (서로 다른 점수가 겹치는 열쇠는 뺌)"""
    global _HOST
    if _HOST is None:
        S = json.load(open("cache/hostile/scores.json", encoding="utf-8")); K = {}
        for t, v in S.items():
            k = " ".join(t.split())[:80]
            K[k] = None if k in K and K[k] is not None and abs(K[k] - v[1]) > 1e-3 else v[1]
        _HOST = K
    return _HOST


def _boot(X, f, nb):
    bs = [f(X[rng.integers(0, len(X), len(X))]) for _ in range(nb)] if nb > 1 else []
    bs = [b for b in bs if b is not None and np.isfinite(b)]
    return (round(float(np.std(bs)), 4), [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]) if len(bs) > 20 else (None, None)


def likes_conc(T, A, G, mn=10, log=False, nb=200):
    """공감 집중 (11/19, D60 댓글 ↔ 댓글 × 관심): 기사마다 표본 댓글 공감의 지니 계수, 쟁점 = 기사 댓글 수 무게 평균. 표본 mn 개 미만 기사는 뺌.
    출처 확인 전 (참여 불평등 - 기억). 주의: 표본에 공감순 댓글이 섞여 위쪽 꼬리가 더 들어옴"""
    def gini(x):
        x = np.sort(np.asarray(x, float)); n = len(x)
        return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else None
    out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        X = []
        for i, R in json.load(open(f, encoding="utf-8")).get("a", {}).items():
            if len(R) < mn: continue
            g_ = gini([np.log1p(r[4] or 0) if log else (r[4] or 0) for r in R])   # log = Pecile 외 2026 의 로그 지니 (대안)
            if g_ is not None: X.append((max(A[int(i)].get("rc") or 0, len(R)), g_))
        if len(X) < 5: continue
        X = np.array(X, float); val = lambda Y: float(Y[:, 0] @ Y[:, 1] / Y[:, 0].sum())
        se, c = _boot(X, val, nb); out[str(q)] = {"v": round(val(X), 4), "n_art": len(X), "se": se, "ci": c}
    return out


def vis_emo(T, A, G, k=VK, nb=200):
    """보이는 댓글의 적대 (11/19, D60 보이는 ↔ 전체 × 감정 · 적대): 기사마다 공감 위 k 개의 평균 적대 − 표본 전체 평균 적대 (D50 점수).
    − = 보이는 댓글이 덜 적대적 (Zhou & Herring 2023: 'best' 정렬 위쪽이 덜 부정적, 본문). 기사 무게 = 실제 댓글 ÷ 표본 (cm_sample 과 같음). 위 k 개 점수 30 미만 쟁점은 뺌"""
    K = host(); out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        X = []
        for i, R in json.load(open(f, encoding="utf-8")).get("a", {}).items():
            hs = [K.get(r[7]) for r in R]
            ok = [n for n in range(len(R)) if hs[n] is not None]
            if len(ok) < 3: continue
            top = sorted(ok, key=lambda n: -(R[n][4] or 0))[:k]
            w = max(A[int(i)].get("rc") or 0, len(R)) / len(R)
            X.append((w, len(ok), sum(hs[n] for n in ok), len(top), sum(hs[n] for n in top)))
        if not X: continue
        X = np.array(X, float)
        if X[:, 3].sum() < 30: continue
        val = lambda Y: float((Y[:, 0] * Y[:, 4]).sum() / (Y[:, 0] * Y[:, 3]).sum() - (Y[:, 0] * Y[:, 2]).sum() / (Y[:, 0] * Y[:, 1]).sum())
        se, c = _boot(X, val, nb)
        out[str(q)] = {"v": round(val(X), 4), "top": round(float((X[:, 0] * X[:, 4]).sum() / (X[:, 0] * X[:, 3]).sum()), 4),
                       "all": round(float((X[:, 0] * X[:, 2]).sum() / (X[:, 0] * X[:, 1]).sum()), 4), "n_top": int(X[:, 3].sum()), "se": se, "ci": c}
    return out


def aff_pol(T, G, by="side", nb=1000):
    """정서 양극화 (11/19, D60 댓글 ↔ 댓글 × 감정 · 적대) - Falkenberg 외 2023 (본문) 식: 답글의 적대 점수를 주제 안 분위로 바꾼 뒤
    D = median(Q_상대 편에게) − median(Q_같은 편에게), 검정 = 맨-휘트니, 구간 = 다시 뽑기 1,000. + = 상대 편에게 더 적대적.
    by="side": 답글 편 ≠ 부모 댓글 편 (둘 다 LLM 편 판정, D41) · by="rel": 반박 vs 지지 (D41 관계 판정) - 대안.
    답글 편 판정이 쟁점마다 적어 (주제마다 400 ~ 800) 주제 하나에 값 하나"""
    from scipy.stats import mannwhitneyu
    K = host(); out_, in_ = [], []
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        C = json.load(open(f, encoding="utf-8"))
        for i, RR in C.get("r", {}).items():
            R = C["a"].get(i, [])
            for j, reps in RR.items():
                ps = R[int(j)][6] if int(j) < len(R) else None
                for x in reps:
                    h = K.get(x[7])
                    if h is None: continue
                    if by == "side":
                        if x[6] not in ("가", "나") or ps not in ("가", "나"): continue
                        (out_ if x[6] != ps else in_).append(h)
                    else:
                        if x[10] == "반박": out_.append(h)
                        elif x[10] == "지지": in_.append(h)
    if len(out_) < 30 or len(in_) < 30: return {"n_out": len(out_), "n_in": len(in_), "D": None}
    a = np.array(out_ + in_); rk = a.argsort().argsort() / (len(a) - 1); qo, qi = rk[:len(out_)], rk[len(out_):]
    D = float(np.median(qo) - np.median(qi)); p = float(mannwhitneyu(qo, qi).pvalue)
    bs = [np.median(rng.choice(qo, len(qo))) - np.median(rng.choice(qi, len(qi))) for _ in range(nb)]
    return {"D": round(D, 4), "p": p, "ci": [round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)], "n_out": len(qo), "n_in": len(qi),
            "h_out": round(float(np.mean(out_)), 4), "h_in": round(float(np.mean(in_)), 4)}


def aff_issue(T, G, mn=10, nb=200):
    """정서 양극화 쟁점 값 (D64, 11/20 - 주제 값 하나로는 신뢰도를 못 재서): aff_pol 과 같은 식을 쟁점마다.
    분위 Q 는 주제 안 모든 편 판정 답글로 매김 (쟁점끼리 같은 잣대). D_쟁점 = median(Q_상대) − median(Q_같은), 상대 · 같은 편 답글 각 mn 개 이상 쟁점만.
    SE = 쟁점 안 기사 다시 뽑기 (다른 쟁점 측정과 같은 단위)"""
    K = host(); rows = []                     # (쟁점, 기사, 상대 편이면 1, 적대)
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        C = json.load(open(f, encoding="utf-8"))
        for i, RR in C.get("r", {}).items():
            R = C["a"].get(i, [])
            for j, reps in RR.items():
                ps = R[int(j)][6] if int(j) < len(R) else None
                for x in reps:
                    h = K.get(x[7])
                    if h is None or x[6] not in ("가", "나") or ps not in ("가", "나"): continue
                    rows.append((q, i, int(x[6] != ps), h))
    if not rows: return {}
    a = np.array([r[3] for r in rows]); Q = a.argsort().argsort() / max(len(a) - 1, 1)
    def d(P):
        o = [x for k, x in P if k]; s = [x for k, x in P if not k]
        return float(np.median(o) - np.median(s)) if len(o) >= mn and len(s) >= mn else None
    out = {}
    for q in G:
        by = {}
        for (qq, i, k, _), x in zip(rows, Q):
            if qq == q: by.setdefault(i, []).append((k, x))
        P = [y for v in by.values() for y in v]; v0 = d(P)
        if v0 is None: continue
        ks = list(by); bs = []
        for _ in range(nb if nb > 1 else 0):
            bs.append(d([y for k_ in rng.choice(len(ks), len(ks)) for y in by[ks[k_]]]))
        bs = [b for b in bs if b is not None]
        out[str(q)] = {"v": round(v0, 4), "n_out": sum(k for k, _ in P), "n_in": sum(1 - k for k, _ in P), "n_art": len(ks),
                       "se": round(float(np.std(bs)), 4) if len(bs) > 20 else None}
    return out


def art_gap(A, G, weight=True, nb=200):
    """엇갈림 (11/19, D60 기사 ↔ 댓글 × 의미): 기사마다 rm = 댓글이 기사 글에서 떨어진 임베딩 거리 ÷ 아무 댓글이 그 기사에서 떨어진 거리 (D23, base.json)
    - 1 에 가까울수록 댓글이 기사와 상관없는 이야기. 쟁점 = 기사 댓글 수 무게 평균 (weight=False = 기사마다 같은 무게, 대안). 구간 = 기사 다시 뽑기"""
    out = {}
    for q in G:
        X = np.array([((a.get("rc") or 0) if weight else 1.0, a["rm"]) for a in A if a.get("g") == q and a.get("rm") is not None and (a.get("rc") or 0) > 0], float)
        if len(X) < 5: continue
        val = lambda Y: float(Y[:, 0] @ Y[:, 1] / Y[:, 0].sum())
        se, c = _boot(X, val, nb); out[str(q)] = {"v": round(val(X), 4), "n_art": len(X), "se": se, "ci": c}
    return out


def _emb(T):
    """댓글 임베딩 (bge, 주제마다) → {글 앞 80 자: 벡터}. 표본 댓글 글이 80 자로 잘려 있어 앞 80 자로 맞춤"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import topics
    z = np.load(f"{topics.load()[T]['d']}/bge_comment_full.npz", allow_pickle=True); E = {}
    for k, v in zip(z["keys"], z["emb"]): E.setdefault(" ".join(str(k).split())[:80], v)
    return E


def cm_div(T, A, G, mn=5, weight=False, nb=200):
    """댓글 간 의미적 비유사성 (11/19, D60 댓글 ↔ 댓글 × 내용 - Pellert 2025 식, 본문 확인): 기사마다 표본 댓글 임베딩 (bge) 쌍 평균 코사인 거리,
    쟁점 = 기사 평균 (원 논문처럼 같은 무게, weight=True = 기사 댓글 수 무게 - 대안). 표본 mn 개 미만 기사는 뺌. 구간 = 기사 다시 뽑기.
    원 논문도 이것을 다양성 · 양극화로 해석하지 않음 - 글이 얼마나 다른가"""
    E = _emb(T); out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        X = []
        for i, R in json.load(open(f, encoding="utf-8")).get("a", {}).items():
            V = [E[r[7]] for r in R if r[7] in E]
            if len(V) < mn: continue
            X.append(((max(A[int(i)].get("rc") or 0, len(R)) if weight else 1.0), _pdist(V)))
        if len(X) < 5: continue
        X = np.array(X, float); val = lambda Y: float(Y[:, 0] @ Y[:, 1] / Y[:, 0].sum())
        se, c = _boot(X, val, nb); out[str(q)] = {"v": round(val(X), 4), "n_art": len(X), "se": se, "ci": c}
    return out


def _pdist(V):
    """쌍 평균 코사인 거리 (자기 쌍 뺌)"""
    U = np.array(V, np.float64); U /= np.linalg.norm(U, axis=1, keepdims=True); n = len(U); sv = U.sum(0)
    return float(1 - (sv @ sv - n) / (n * (n - 1)))


def top_share(T, A, G, k=VK, mn=20, nb=200):
    """공감 독점 (11/19, D60 보이는 ↔ 전체 × 관심): 기사마다 공감 위 k 개가 표본 댓글 공감 합에서 가져간 몫, 쟁점 = 기사 댓글 수 무게 평균.
    공감 집중 (지니) 과 구조상 거의 같은 양 - 보이는 쪽으로 읽은 것. 표본 mn 개 미만 · 공감 0 기사는 뺌"""
    out = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        if not os.path.exists(f): continue
        X = []
        for i, R in json.load(open(f, encoding="utf-8")).get("a", {}).items():
            lk = sorted((r[4] or 0 for r in R), reverse=True)
            if len(R) >= mn and sum(lk) > 0: X.append((max(A[int(i)].get("rc") or 0, len(R)), sum(lk[:k]) / sum(lk)))
        if len(X) < 5: continue
        X = np.array(X, float); val = lambda Y: float(Y[:, 0] @ Y[:, 1] / Y[:, 0].sum())
        se, c = _boot(X, val, nb); out[str(q)] = {"v": round(val(X), 4), "n_art": len(X), "se": se, "ci": c}
    return out


# ---------- 새 칸의 '변화' 읽기 (11/19, D60) ----------
# 기사마다 더할 수 있는 값 (분자 · 분모 …) 을 기사 시각에 두고, 시각 ±12 시간 창에 든 기사들로 값을 다시 냄 (주목도 평면과 같은 창 · 같은 6 시간 간격).
# 움직임 검정 = 대립과 같은 기사 단위 섞기: 쟁점 안에서 기사 시각만 기사끼리 섞음 (기사 값은 그대로) → '언제 그 값이 나왔나' 만 지움.
# 통계량 = 쟁점 안 시간 변동 (창 기사 수 무게 제곱합) 을 쟁점마다 더한 것. 구간 = 기사마다 포아송 무게 200 번.
ART_T = {"talk": "상호작용성", "vis_emo": "노출 댓글 유해성 차이", "conc": "공감 집중도", "top_share": "상위 노출 공감 점유율", "art_gap": "기사-댓글 주제 이탈", "cm_div": "댓글 간 의미적 비유사성"}


def _fval(mid, S):
    """창 안 기사 합 S (..., k) → 측정 값 (분모 0 이면 nan)"""
    with np.errstate(all="ignore"):
        if mid == "vis_emo": return S[..., 0] / S[..., 1] - S[..., 2] / S[..., 3]
        return S[..., 0] / S[..., 1]


def art_stats(T, A, G, idx=False):
    """측정마다 {쟁점: (기사 시각 h, 기사 합 행렬 S)} (idx=True 면 + 기사 번호 배열, D68 claim_levels.py) - 쟁점 값 함수 (talk · vis_emo · likes_conc · top_share · art_gap · cm_div) 와 같은 거름 · 같은 무게"""
    K = host(); E = _emb(T); out = {m: {} for m in ART_T}; raw = {}
    for q in G:
        f = f"{SPLIT}/{T}/cm/{q}.json"
        raw[q] = json.load(open(f, encoding="utf-8")).get("a", {}) if os.path.exists(f) else {}
    for q in G:
        rows = {m: [] for m in ART_T}
        for ai, a in enumerate(A):                                      # 엇갈림은 기사 값 (base.json rm) - 표본 댓글 없이도
            if a.get("g") == q and a.get("rm") is not None and (a.get("rc") or 0) > 0 and a.get("h") is not None: rows["art_gap"].append((a["h"], [a["rc"] * a["rm"], a["rc"]], ai))
        for i, R in raw[q].items():
            a = A[int(i)]; h = a.get("h")
            if h is None or not R: continue
            n = len(R); rcw = max(a.get("rc") or 0, n); w = rcw / n
            rows["talk"].append((h, [w * sum(1 for r in R if r[9]), w * n], int(i)))
            hs = [K.get(r[7]) for r in R]; ok = [k for k in range(n) if hs[k] is not None]
            if len(ok) >= 3:
                top = sorted(ok, key=lambda k: -(R[k][4] or 0))[:VK]
                rows["vis_emo"].append((h, [w * sum(hs[k] for k in top), w * len(top), w * sum(hs[k] for k in ok), w * len(ok)], int(i)))
            lk = np.array([r[4] or 0 for r in R], float)
            if n >= 10 and lk.sum() > 0:
                x = np.sort(lk); gi = float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())); rows["conc"].append((h, [rcw * gi, rcw], int(i)))
            if n >= 20 and lk.sum() > 0: rows["top_share"].append((h, [rcw * np.sort(lk)[::-1][:VK].sum() / lk.sum(), rcw], int(i)))
            V = [E[r[7]] for r in R if r[7] in E]
            if len(V) >= 5: rows["cm_div"].append((h, [_pdist(V), 1.0], int(i)))     # Pellert 2025: 기사 안 쌍 평균 거리, 기사 같은 무게
        for m in ART_T:
            if rows[m]: out[m][q] = (np.array([r[0] for r in rows[m]], float), np.array([r[1] for r in rows[m]], np.float64)) + ((np.array([r[2] for r in rows[m]], int),) if idx else ())
    return out


def art_time(mid, ts, ST, half=None, mina=3, nr=None, nb=None):
    """한 측정의 쟁점별 시간값 + 움직임 검정 (위 설명). ST = art_stats(...)[mid]"""
    half, nr = half or HALF, nr or NR; nb = NR if nb is None else nb
    ts = np.asarray(ts, float); V, LO, HI, NN = [], [], [], []; s0 = 0.0; null = np.zeros(nr); keys = []
    def var(v, n):
        m = np.isfinite(v) & (n >= mina)
        return float((n[m] * (v[m] - np.average(v[m], weights=n[m])) ** 2).sum()) if m.sum() >= 3 else 0.0
    for q, (H, S) in ST.items():
        W = (np.abs(H[None, :] - ts[:, None]) <= half).astype(np.float64); n = W.sum(1)
        v = _fval(mid, W @ S); v[n < mina] = np.nan
        if nb:
            B = rng.poisson(1.0, (nb, len(H))).astype(np.float64)
            vb = np.array([_fval(mid, W @ (S * b[:, None])) for b in B])
            with np.errstate(all="ignore"):
                import warnings; warnings.simplefilter("ignore"); lo, hi = np.nanquantile(vb, .025, 0), np.nanquantile(vb, .975, 0)
        else: lo = hi = np.full(len(ts), np.nan)
        r_ = lambda x: None if not np.isfinite(x) else round(float(x), 4)
        keys.append(str(q)); V.append([r_(x) for x in v]); LO.append([r_(x) if nn >= mina else None for x, nn in zip(lo, n)]); HI.append([r_(x) if nn >= mina else None for x, nn in zip(hi, n)]); NN.append(n.astype(int).tolist())
        s0 += var(v, n)
        for k in range(nr):
            Wp = (np.abs(H[rng.permutation(len(H))][None, :] - ts[:, None]) <= half).astype(np.float64); npk = Wp.sum(1)
            null[k] += var(_fval(mid, Wp @ S), npk)
    return {"g": keys, "v": V, "lo": LO, "hi": HI, "n": NN, "move_p": float((1 + (null >= s0).sum()) / (1 + nr)), "move_ratio": float(s0 / null.mean()) if null.mean() else None}


def add_aff(T):
    """axes.json 전체를 다시 돌리지 않고 정서 양극화 쟁점 값 (D64) 만 더함 - run() 과 같은 값"""
    out = J(T, "axes"); G = sorted({a["g"] for a in J(T, "base")["articles"] if a.get("g") is not None})
    out["aff"].update({"issues": aff_issue(T, G), "alt": {"mn20": {g_: v_["v"] for g_, v_ in aff_issue(T, G, mn=20, nb=1).items()}}})
    json.dump(out, open(f"{SPLIT}/{T}/axes.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{T}: 정서 양극화 쟁점 {len(out['aff']['issues'])} 개")


if __name__ == "__main__":
    a = sys.argv[1:]; only = a[0] == "--aff" if a else False
    for T in [x for x in a if not x.startswith("--")] or json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]: (add_aff if only else run)(T)
