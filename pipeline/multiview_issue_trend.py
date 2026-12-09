"""D150 · D151 (초안, 승인 대기) 이슈 시간 화면 자료 - 공통 시간축 (선형 경과 시간) + 관점별 기울기.
python pipeline/multiview_issue_trend.py  -> cache/landscape/multiview_issue_trend.json

공통 시간축 = 날짜 (선형). 화면은 이슈 생애 곡선 (확장 기사 포함) 첫날을 0 으로 경과 일을 그린다. 댓글 줄은 수집 기사가 있는 날에만 있다.
첫날 48 시간 확대는 뺌: 이슈 첫 기사 뒤 48 시간 안 댓글 몫이 이슈마다 0 ~ 100% (가운데 약 1/3) 라 '첫날 몰림' 전제가 이슈 단위에선 맞지 않음.
관점 줄 (댓글 작성 시각 기준, 1 단 댓글 · 지워지지 않음 = MR.load 와 같은 거르기):
  참여도  = 칸별 댓글 수 (기사 수는 기사 시각)
  갈등    = 반응 1 이상 댓글 중 비공감 > 공감 몫 (D118 의 댓글 단위)
  갈림    = Σ min(공감, 비공감) ÷ Σ (공감 + 비공감) = 반응 중 그 댓글에서 소수 쪽에 간 몫 (D130 맞붙음의 절반, 12/07 갈등 메인으로, D152). 댓글 단위 min/반응합 을 반응 합으로 가중한 평균
  정서    = KOTE 1순위 라벨 → 부호 (긍정 · 부정 · 중립, emotion_cats.SIGN_LABS) 몫 + 라벨별 하루 개수 (emo_lab). 옛 범주 6 줄도 남김
          (옛: KOTE 1순위 범주 몫 (emotion_kote.py 모델 · emotion_cats.py 범주, 분노 포함 원 몫))
  요구    = 요구 있음 몫 (요구 문형이 든 댓글) + 이슈마다 TF-IDF 로 찾은 요구 묶음별 몫 (demand_topic.py, 12/07; 낱말 사전 7 유형은 안 씀)
  파급력  = 갈래 (쟁점 g) 별 하루 기사 수
기울기 (D151) = 댓글 하나하나의 값 (0/1) 을 경과 시간에 OLS 로 맞춘 기울기, 구간 = 기사 단위 다시 뽑기 200 (2.5 · 97.5%).
  단위: 하루당 %p. 참여도는 log(1 + 하루 댓글) 의 하루당 기울기.
LLM 없음 · 읽기만.
"""
import json, os, pickle, sys
from collections import defaultdict
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from emotion_cats import EMO_CATS, CAT2NAME, DEMAND_TYPES, cat_scores, SIGN_NAMES, sign_of_label
import demand_topic as DT

OUT = "cache/landscape/multiview_issue_trend.json"
H48, BIN_H, NB = 48, 2, 200
CATS = [c["key"] for c in EMO_CATS] + ["etc"]
RNG = np.random.default_rng(1206)


def slope_boot(art, x, y, unit, w=None):
    """art: 댓글별 기사 번호, x: 경과 시간, y: 0/1. 기사 단위 다시 뽑기로 OLS 기울기 구간. 반환 [기울기, lo, hi] (unit 배)."""
    if len(x) < 30 or np.ptp(x) == 0: return None
    ua, inv = np.unique(art, return_inverse=True); K = len(ua)
    w = np.ones_like(x) if w is None else w   # 가중 (갈림: 댓글 반응 합)
    S = np.zeros((K, 5))
    for j, v in enumerate((w, w * x, w * y, w * x * y, w * x * x)): S[:, j] = np.bincount(inv, weights=v, minlength=K)
    def b(s):
        n, sx, sy, sxy, sxx = s; d = n * sxx - sx * sx
        return (n * sxy - sx * sy) / d if d > 0 else np.nan
    W = RNG.multinomial(K, np.ones(K) / K, size=NB)
    bs = np.array([b(w @ S) for w in W]); bs = bs[np.isfinite(bs)]
    return [float(b(S.sum(0)) * unit), float(np.percentile(bs, 2.5) * unit), float(np.percentile(bs, 97.5) * unit)]


def dstr(ref, h):
    from datetime import timedelta
    return (ref + timedelta(hours=float(h))).strftime("%Y-%m-%d")


def dord(d):
    return datetime.strptime(d, "%Y-%m-%d").toordinal()


def series(t, y, edges, mask=None):
    """칸별 [몫, n]. y None 이면 개수."""
    idx = np.digitize(t, edges) - 1; nb = len(edges) - 1; out = []
    for k in range(nb):
        m = idx == k
        if mask is not None: m = m & mask
        n = int(m.sum())
        out.append([float(y[m].mean()) if (y is not None and n) else None, n] if y is not None else n)
    return out


def main():
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    if os.path.exists("cache/landscape/kote_model.pkl"):
        m = pickle.load(open("cache/landscape/kote_model.pkl", "rb")); vec, clf, labs = m["vec"], m["clf"], m["labs"]
    else:   # 정서 모델이 없으면 정서 줄만 뺀다 (만들기: KOTE raw.json 을 external/kote/ 에 두고 python pipeline/emotion_kote.py train)
        print("kote_model.pkl 없음 - 정서 줄 없이 계속", flush=True); clf = None
    V = DT.fit_global()   # 요구 TF-IDF (IDF = 전체 이슈 요구 절)
    F = members("main"); out = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                L = []
                for c in x.get("comments", []):
                    if (c.get("level") or 1) not in (1, "1") or not ok(c) or not c.get("date"): continue
                    L.append(((datetime.fromisoformat(c["date"][:19]) - ref).total_seconds() / 3600, " ".join(c["text"].split()),
                              int(c.get("likes") or 0), int(c.get("dislikes") or 0)))
                per[i] = L
        H = np.asarray(D["h"], float); G = np.asarray(D["g"])
        for iss, urls in F[name].items():
            key = f"{name[:2]} · {iss}"
            ai = sorted({row[u] for u in urls if u in row})
            if not ai: continue
            t0 = H[ai].min()
            A, TT, TX, LK, DK = [], [], [], [], []
            for i in ai:
                for t, tx, lk, dk in per.get(i, []):
                    if t < t0: continue
                    A.append(i); TT.append(t); TX.append(tx); LK.append(lk); DK.append(dk)
            A, TT, LK, DK = map(np.asarray, (A, TT, LK, DK))
            if len(TT) < 30: continue
            PR = None if clf is None else clf.predict_proba(vec.transform(TX))
            top = None if PR is None else np.array([CATS.index(max(c, key=lambda k: c[k])) for c in (cat_scores(labs, p) for p in PR)])
            tl = None if PR is None else PR.argmax(1)   # 12/07 댓글마다 1순위 라벨 (43 중)
            sg = None if tl is None else np.array([SIGN_NAMES.index(sign_of_label(labs[i])) for i in tl])
            dt = DT.assign(V, TX); dp = dt["lab"]   # 요구 댓글마다 묶음 번호 (없으면 -1), 0 = 가장 큰 묶음
            cd = np.array([dstr(ref, t) for t in TT]); ad = np.array([dstr(ref, t) for t in H[ai]])
            days = sorted(set(cd) | set(ad)); day = TT / 24
            react = (LK + DK) >= 1; neg = (DK > LK).astype(float)
            ys = {"갈등": (neg, react)}
            TV = (LK + DK).astype(float); gy = np.where(TV > 0, np.minimum(LK, DK) / np.maximum(TV, 1), 0.0)   # 갈림: 댓글마다 min/합, 합으로 가중 (= Σmin ÷ Σ합, 최대 .5)
            for k in (CATS if top is not None else []): ys["정서:" + k] = ((top == CATS.index(k)).astype(float), None)
            for j, k in enumerate(SIGN_NAMES if sg is not None else []): ys["정서부호:" + k] = ((sg == j).astype(float), None)
            ys["요구:있음"] = ((dp >= 0).astype(float), None)
            for j in range(len(dt["names"])): ys["요구:c%d" % j] = ((dp == j).astype(float), None)
            lines, slopes = {}, {}
            lines["갈림"] = {}
            for d in days:
                q = react & (cd == d)
                if q.any(): lines["갈림"][d] = [float((gy[q] * TV[q]).sum() / TV[q].sum()), int(q.sum()), float(TV[q].sum())]
            slopes["갈림"] = slope_boot(A[react], day[react], gy[react], 100.0, TV[react])
            # 갈림 시소: 날마다 반응 수를 [공감 쪽 댓글의 공감, 그 댓글의 비공감 (소수), 비공감 쪽 댓글의 비공감, 그 댓글의 공감 (소수), 동률 댓글 반응] 으로 나눠 더함
            Lr, Dr = LK[react].astype(float), DK[react].astype(float); cr = cd[react]; up, dn, tie = Lr > Dr, Dr > Lr, Lr == Dr
            see = {d: [float(Lr[(cr == d) & up].sum()), float(Dr[(cr == d) & up].sum()), float(Dr[(cr == d) & dn].sum()), float(Lr[(cr == d) & dn].sum()), float((Lr + Dr)[(cr == d) & tie].sum())] for d in days if (cr == d).any()}
            pv_gal = float((gy[react] * TV[react]).sum() / TV[react].sum())
            for k, (y, msk) in ys.items():
                mm = np.ones(len(y), bool) if msk is None else msk
                lines[k] = {d: [float(y[mm & (cd == d)].mean()), int((mm & (cd == d)).sum())] for d in days if (mm & (cd == d)).any()}
                slopes[k] = slope_boot(A[mm], day[mm], y[mm], 100.0)
            # 참여도: log(1 + 하루 댓글) 의 하루당 기울기 (댓글 있는 날 범위), 기사 단위 다시 뽑기
            dset = sorted(set(cd)); di = {d: j for j, d in enumerate(dset)}; xd = np.array([dord(d) for d in dset], float)
            ua, inv = np.unique(A, return_inverse=True); M = np.zeros((len(ua), len(dset)))
            np.add.at(M, (inv, np.array([di[d] for d in cd])), 1)
            if len(dset) >= 3:
                lsl = lambda v: np.polyfit(xd, np.log1p(v), 1)[0]
                W = RNG.multinomial(len(ua), np.ones(len(ua)) / len(ua), size=NB); bs = np.array([lsl(w @ M) for w in W])
                slopes["참여도"] = [float(lsl(M.sum(0))), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            # 파급력: 갈래 (쟁점 g) 별 날짜별 기사 수 - 상위 6 갈래, 나머지 '그 밖'
            gg = G[ai]; cnt = defaultdict(int)
            for g in gg: cnt[int(g)] += 1
            topg = [g for g, _ in sorted(cnt.items(), key=lambda z: -z[1])[:6]]
            br = {str(g): {d: int(((gg == g) & (ad == d)).sum()) for d in sorted(set(ad[gg == g]))} for g in topg}
            first = {str(g): min(ad[gg == g]) for g in topg}
            # 참여도 머리 그림: 기사마다 댓글 수 (댓글 0 기사 포함). 갈등 머리 그림: 반응 댓글의 공감 우세 · 반반 · 비공감 우세 날별 수
            # 참여도 둘째 값: 댓글 유효 시간 = exp(엔트로피) of 1 시간 칸 댓글 몫 (시간 칸 수 단위, 한 칸에 몰릴수록 1, 고르게 퍼질수록 큼)
            hb = np.floor(TT).astype(int); hc = np.bincount(hb - hb.min()); hp = hc[hc > 0] / hc.sum(); eff_h = float(np.exp(-(hp * np.log(hp)).sum()))
            cpa = sorted((int((A == i).sum()) for i in ai), reverse=True)
            sd = np.sign(LK - DK)
            side = {d: [int((react & (cd == d) & (sd > 0)).sum()), int((react & (cd == d) & (sd == 0)).sum()), int((react & (cd == d) & (sd < 0)).sum())] for d in dset}
            out[key] = dict(eff_h=eff_h, gal=pv_gal, gal_see=see, hour_bins=[int(x) for x in hc], cpa=cpa, side=side, n_com=int(len(TT)), dem_types=dt["names"], dem_k_sil=dt["sil"], art_day={d: int((ad == d).sum()) for d in sorted(set(ad))},
                            com_day={d: int((cd == d).sum()) for d in dset}, emo_lab=(None if tl is None else dict(labs=list(labs), sign=[sign_of_label(l) for l in labs], day={d: np.bincount(tl[cd == d], minlength=len(labs)).tolist() for d in dset})), lines=lines, slopes=slopes, branch_day=br, branch_first=first)
            print(f"{key}: 댓글 {len(TT):,} · 댓글 날 {dset[0]}~{dset[-1]} · 갈등/일 {slopes['갈등']}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("저장", OUT)


if __name__ == "__main__":
    main()
