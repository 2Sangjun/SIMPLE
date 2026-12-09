# -*- coding: utf-8 -*-
"""시험 (D 번호 없음, 승인 전): 화면 ④ 갈등 지도 자료. python pipeline/multiview_conflict_map_ui_data.py  (-I 없이)
-> cache/landscape/multiview_conflict_map_ui.json (점 · 지형 격자 · 구획 · 요구 낱말 · 정서 기준, 원문 없음)
-> cache/landscape/multiview_conflict_map_text.json (점마다 원문 160 자, 서버에서만 줌 - 스냅숏엔 안 넣음)
지형 12/08 개정: 참여도 = 이웃 30 개 평균 log(공감+비공감), 갈등 = 2·min(이웃 공감 합, 이웃 비공감 합) ÷ 합 (한 댓글 몫 95 백분위로 자름). 가우시안 격자, 참여도 · 갈등 중앙값 네 칸, 얼룩 지움, 큰 덩어리 5 개 (방식은 multiview_conflict_story.py 와 같음).
다른 점: 좌표를 0~1000 으로 맞추고 격자 칸을 8 단위로 고정해 화면 (JS) 이 같은 식으로 시간 창 안 점만으로 지형을 다시 그린다 (색 눈금 · 구획은 이슈 전체 기준 고정).
점 정서는 안 쓴다 (신호 약함, 12/08): 구획 카드 막대에만 참고용으로 남기려고 점마다 정서 범주 (g 0~3, 4 = 그 밖) · 거친 말투 (h) 만 담는다."""
import json, os, pickle, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np
from datetime import datetime
from scipy import ndimage
import umap
import multiview_conflict_field as CF
import demand_topic as DT
import hostile_lex as HL
from emotion_cats import cat_of_label
import advocacy_blame as AB

ISSUES = ["특검 · 부캉이", "특검 · 특검 재판", "특검 · 조희대 사법부 갈등", "특검 · 선관위 특검", "특검 · 조작기소 특검법 공방", "북한 · 바이낸스 해킹 (북한 가상자산)", "북한 · 북한 무력시위", "북한 · 대남 확성기 · 군사회담", "북한 · 북미 대화 · 북한 외교", "북한 · 한미동맹 · 전작권 공방", "지방 · 사전투표 · 투표율", "지방 · 투표용지 부족 사태", "지방 · 서울시장 대결", "지방 · 여야 막판 유세 · 심판론", "지방 · 출구조사 · 개표 · 당선", "지방 · 여론조사 · 판세"]   # 12/08 밤: 5 -> 16 이슈 전부 (통합 화면용)
OUT, OUTT = "cache/landscape/multiview_conflict_map_ui.json", "cache/landscape/multiview_conflict_map_text.json"
GRP = {"anger": 0, "cynic": 1, "distrust": 1, "letdown": 2, "worry": 2, "support": 3, "etc": 4}
EMO = ["불평 · 분노", "냉소 · 불신", "실망 · 불안", "응원 · 기대", "거친 말투"]
QN = {0: "조용", 1: "참여 큼 · 갈등 작음", 2: "갈등 큼 · 참여 작음", 3: "참여 · 갈등 둘 다 큼"}   # 비트 1 = 참여도 중앙값 위, 비트 2 = 갈등 중앙값 위
KNB, NREG, CELL = 30, 5, 8


def naive_min(s, o):
    return int(round((datetime.fromisoformat(s[:19]) - o).total_seconds() / 60))


def one(NAME, vec, clf, labs, items):
    rng = np.random.default_rng(CF.SEED)
    lab = {CF.nz(x["text"]) for x in items if x["issue"] == NAME}
    n, TX, ART, X, LK, DL, DTT = CF.load(NAME, rng, lab)
    N = len(TX); ll, ld = np.log1p(LK), np.log1p(DL)
    NB = CF.cross_nb(X, ART, KNB); ok = NB >= 0; cnt = np.maximum(ok.sum(1), 1)
    sl = np.where(ok, ll[np.maximum(NB, 0)], 0).sum(1) / cnt; sd = np.where(ok, ld[np.maximum(NB, 0)], 0).sum(1) / cnt
    nb_ = np.maximum(NB, 0); pL, pD = np.percentile(LK, 95), np.percentile(DL, 95)           # 이웃 (다른 기사 30 개) 합: 참여도 = 반응 수 (log) 평균, 갈등 = 이웃 공감 합 · 비공감 합 (한 댓글 몫은 95 백분위로 자름)
    sh = np.where(ok, np.log1p(LK + DL)[nb_], 0).sum(1) / cnt; nl = np.where(ok, np.minimum(LK, pL)[nb_], 0).sum(1); nd = np.where(ok, np.minimum(DL, pD)[nb_], 0).sum(1)
    P = umap.UMAP(n_components=2, metric="cosine", random_state=CF.SEED).fit_transform(X)
    smax = (P.max(0) - P.min(0)).max(); P = (P - P.min(0)) / smax * 1000.0
    W, Hh = P[:, 0].max(), P[:, 1].max(); pad = 30
    nx, ny = int(np.ceil((W + 2 * pad) / CELL)), int(np.ceil((Hh + 2 * pad) / CELL))
    gx = -pad + CELL * (np.arange(nx) + .5); gy = -pad + CELL * (np.arange(ny) + .5)
    GX, GY = np.meshgrid(gx, gy); h = 45.0
    Dn = np.zeros((ny, nx)); SH = np.zeros((ny, nx)); NL = np.zeros((ny, nx)); ND = np.zeros((ny, nx))
    for i in range(N):
        k = np.exp(-(((GX - P[i, 0]) ** 2 + (GY - P[i, 1]) ** 2) / (2 * h * h))); Dn += k; SH += sh[i] * k; NL += nl[i] * k; ND += nd[i] * k
    Hf, Sf = SH / np.maximum(Dn, 1e-9), 2 * np.minimum(NL, ND) / np.maximum(NL + ND, 1e-9); show = Dn > 0.12 * Dn.max()
    lL, hL = np.percentile(Hf[show], [5, 95]); lD, hD = np.percentile(Sf[show], [5, 95])
    ml, md = np.median(Hf[show]), np.median(Sf[show]); Q0 = (Hf > ml).astype(int) + 2 * (Sf > md).astype(int)
    Q = ndimage.median_filter(Q0, size=15)
    cx = np.clip(np.floor((P[:, 0] + pad) / CELL).astype(int), 0, nx - 1); cy = np.clip(np.floor((P[:, 1] + pad) / CELL).astype(int), 0, ny - 1)
    comps = []
    for q_ in range(4):
        lb, k_ = ndimage.label(show & (Q == q_))
        comps += [(q_, lb == c) for c in range(1, k_ + 1) if (lb == c).sum() >= 0.03 * show.sum()]
    cn = [int(m[cy, cx].sum()) for q_, m in comps]; comps = [comps[i] for i in np.argsort(cn)[::-1][:NREG]]
    R = np.full((ny, nx), -1)
    for r, (q_, m) in enumerate(comps): R[m] = r
    grp = R[cy, cx]
    gk = (np.array([GRP[cat_of_label(labs[i])] for i in clf.predict_proba(vec.transform(TX)).argmax(1)]) if clf is not None
          else np.full(N, GRP["etc"]))   # KOTE 모델이 없으면 정서 묶음 없음 (모두 '기타')
    hs = np.array([HL.lex(t) for t in TX], bool)
    E = np.column_stack([gk == e for e in range(4)] + [hs]).astype(float); base = E.mean(0)
    V = DT.fit_global(); docs = [DT.doc(t) for t in TX]
    terms = np.array(V.get_feature_names_out()); has = np.array([bool(d) for d in docs]); Wm = V.transform([d if d else [] for d in docs])
    def top(v, k=28):
        o = {}
        for j in np.argsort(-v)[:60]:
            if v[j] > 0: w = terms[j].split(":", 1)[-1]; o[w] = o.get(w, 0) + float(v[j])
        return [[w, round(x, 4)] for w, x in sorted(o.items(), key=lambda z: -z[1])[:k]]
    Wc = Wm.tocsr(); words = [t.split(":", 1)[-1] for t in terms]; uw = sorted(set(words)); wid = {w: i for i, w in enumerate(uw)}; jw = np.array([wid[w] for w in words])
    dp, dt_, dx_ = [0], [], []                                    # 댓글마다 요구 낱말 (희소 행): 화면이 시간 창 안 댓글로 워드 클라우드를 다시 셈
    for i in range(N):
        if has[i]:
            s_, e_ = Wc.indptr[i], Wc.indptr[i + 1]
            for j, v in zip(Wc.indices[s_:e_], Wc.data[s_:e_]): dt_.append(int(jw[j])); dx_.append(int(round(float(v) * 1000)))
        dp.append(len(dt_))
    regs = []
    for r, (q_, m) in enumerate(comps):
        a = np.flatnonzero((grp == r) & has); b = np.flatnonzero((grp != r) & has); fa = fb = []
        if len(a) >= 8:
            ma = np.asarray(Wm[a].mean(0)).ravel(); mb = np.asarray(Wm[b].mean(0)).ravel() if len(b) else 0 * ma
            fa, fb = top(ma), top(ma - mb)
        yy, xx = ndimage.center_of_mass(m)
        regs.append({"q": QN[q_], "cx": round(float(gx[0] + xx * CELL), 1), "cy": round(float(gy[0] + yy * CELL), 1), "n": int(len(a)), "gen": fa, "con": fb})
    o = min(datetime.fromisoformat(s[:19]) for s in DTT if s)
    tm = [naive_min(s, o) if s else 0 for s in DTT]
    rl = lambda a: "".join(str(int(v) + 1) for v in a.ravel())      # 0 = 구획 밖, 1.. = 구획 번호
    dat = {"o": o.strftime("%Y-%m-%dT%H:%M:%S"), "n": N, "x": [int(round(v)) for v in P[:, 0]], "y": [int(round(v)) for v in P[:, 1]], "t": tm, "a": [int(v) for v in np.unique(ART, return_inverse=True)[1]],
           "lk": [int(v) for v in LK], "dl": [int(v) for v in DL], "sl": [round(float(v), 3) for v in sl], "sd": [round(float(v), 3) for v in sd], "sh": [round(float(v), 3) for v in sh], "nl": [int(round(v)) for v in nl], "nd": [int(round(v)) for v in nd],
           "g": [int(v) for v in gk], "h": [int(v) for v in hs], "r": [int(v) for v in grp],
           "grid": {"nx": nx, "ny": ny, "cell": CELL, "x0": -pad, "y0": -pad, "h": h, "lab": rl(R), "ho": [round(float(lL), 3), round(float(hL), 3)], "so": [round(float(lD), 3), round(float(hD), 3)], "dmax": round(float(Dn.max()), 3)},
           "dv": uw, "dp": dp, "dt": dt_, "dx": dx_, "regions": regs, "emo": EMO, "base": [round(float(v), 4) for v in base], "p95": [round(float(pL), 1), round(float(pD), 1)]}
    return dat, [t[:160] for t in TX]


def main():
    KM = "cache/landscape/kote_model.pkl"   # 정서 모델 (emotion_kote.py) · LLM 판정 표본 (advocacy_blame.py) 은 없어도 돈다
    if os.path.exists(KM): M = pickle.load(open(KM, "rb")); vec, clf, labs = M["vec"], M["clf"], M["labs"]
    else: vec = clf = labs = None; print("KOTE 모델 없음 - 정서 묶음 없이", flush=True)
    try: items = AB.load_items()
    except FileNotFoundError: items = []
    out, txt = {}, {}
    from issue_keywords import SRC_ALL, members
    F = members("main"); have = [f"{nm[:2]} · {i}" for nm, *_ in SRC_ALL for i in F.get(nm, {})]
    for NAME in (ARGS or [x for x in ISSUES if x in have] or have):   # 개발 자료가 아니면 이슈 규칙의 이슈 전부
        out[NAME], txt[NAME] = one(NAME, vec, clf, labs, items); print(NAME, out[NAME]["n"], [(r["q"], r["n"]) for r in out[NAME]["regions"]], flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    json.dump(txt, open(OUTT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(OUT, os.path.getsize(OUT), OUTT, os.path.getsize(OUTT))


if __name__ == "__main__":
    main()
