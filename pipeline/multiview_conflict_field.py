"""시험 (D 번호 없음, 승인 전): 클러스터 없이 '갈등 장' - 댓글마다 임베딩 이웃의 공감/비공감 갈림을 연속 값으로.
python pipeline/multiview_conflict_field.py [이슈 이름 ...]  -> cache/landscape/multiview_conflict_field.json · docs/multiview_conflict_field_report.md

이슈마다 댓글 전부 (최대 NMAX), bge 코사인 이웃 K (다른 기사 이웃만 = 기사 노출 효과 제거).
  1 장이 매끈한가   내 비공감 몫 q = 비공감 ÷ (공감 + 비공감) (반응 >= MIN_OWN) ↔ 이웃 풀 q 의 스피어만 ρ.
                   영 = 같은 기사 안에서 (공감, 비공감) 쌍을 섞은 것 (기사 효과는 유지, 의미 위치와의 연결만 끊음). 영보다 크면 의미 위치가 반응 갈림을 예측.
  2 옹호 · 비난과   이슈의 맞붙음 최대 대상 T (ab_issue.json) 의 옹호만 / 비난만 댓글: 반응 q 비교,
                   가까운 T 댓글 (표본 안) 이웃 중 반대편 몫 (혼합) ↔ 그 자리의 장 값 (풀 갈등 2min/(L+D)) 상관.
LLM 없음. 라벨 = cache/unified/ab_issue.jsonl (초벌, 사람 대조 전). 표본은 공감 3층 층화라 반응 비교는 참고.
"""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
import topics
from issue_keywords import SRC_ALL, members
from multiview_raw import rows, ok
import multiview_issue_time as MT
import advocacy_blame as AB
import pickle
import hostile_lex as HL

NMAX, K, MIN_OWN, MIN_LOC, NPERM, SEED = 12000, 20, 5, 30, 20, 7
OUT = "cache/landscape/multiview_conflict_field.json"; REP = "docs/multiview_conflict_field_report.md"
_E = {}


def emb(T):
    if T not in _E:
        z = np.load(f"{topics.load()[T]['d']}/bge_comment_full.npz", allow_pickle=True)
        _E[T] = dict(zip(map(str, z["keys"]), z["emb"]))
    return _E[T]


def nz(t): return " ".join(str(t).split())


def load(name, rng, force):
    F = members("main")
    for nm, ts, EV, d0, d1 in SRC_ALL:
        for iss, urls in F[nm].items():
            if f"{nm[:2]} · {iss}" != name: continue
            D, row, ref = MT.combine_h(ts)
            want = {row[u] for u in urls if u in row}
            TX, ART, E, LK, DL, DT = [], [], [], [], [], []; seen = set()
            for T in ts:
                eb = emb(T)
                for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                    i = row.get(x.get("u", "").split("?")[0])
                    if i not in want or i in seen: continue
                    seen.add(i)
                    for c in x.get("comments", []):
                        if (c.get("level") or 1) not in (1, "1") or not ok(c): continue
                        t = c["text"]; a = eb.get(t)
                        if a is None: continue
                        TX.append(nz(t)); ART.append(i); E.append(a); LK.append(c.get("likes") or 0); DL.append(c.get("dislikes") or 0); DT.append(c.get("date") or "")
            n = len(TX)
            if n > NMAX:
                keep = np.zeros(n, bool); keep[[j for j, t in enumerate(TX) if t in force]] = True
                rest = np.flatnonzero(~keep); keep[rng.choice(rest, NMAX - keep.sum(), replace=False)] = True
                ix = np.flatnonzero(keep)
            else: ix = np.arange(n)
            X = np.asarray(E, np.float32)[ix]; X /= np.linalg.norm(X, axis=1, keepdims=True)
            return n, [TX[j] for j in ix], np.asarray(ART)[ix], X, np.asarray(LK, float)[ix], np.asarray(DL, float)[ix], np.asarray(DT)[ix]
    raise SystemExit("이슈 이름 없음: " + name)


def cross_nb(X, ART, k):
    """다른 기사 이웃 k 개 (한 번에 3k 뽑아 같은 기사 뺌). 모자라면 -1."""
    m = min(len(X), 4 * k + 1)
    ix = NearestNeighbors(n_neighbors=m, metric="cosine").fit(X).kneighbors(X, return_distance=False)
    NB = np.full((len(X), k), -1)
    for i, r in enumerate(ix):
        r = r[(r != i) & (ART[r] != ART[i])][:k]; NB[i, :len(r)] = r
    return NB


def pool(NB, l, d):
    v = NB >= 0; L = np.where(v, l[np.maximum(NB, 0)], 0).sum(1); D = np.where(v, d[np.maximum(NB, 0)], 0).sum(1)
    return L, D


def field(NB, l, d):
    L, D = pool(NB, l, d); s = L + D
    q = np.where(s >= MIN_LOC, D / np.maximum(s, 1), np.nan); c = np.where(s >= MIN_LOC, 2 * np.minimum(L, D) / np.maximum(s, 1), np.nan)
    return q, c


def rho(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    return float(spearmanr(a[m], b[m])[0]) if m.sum() > 30 else None


def covars(TX, DT):
    """길이 십분위 + 날짜 (분위 20) + 하루 중 시각 (4 시간 6 칸) 더미."""
    from datetime import datetime
    ln = np.log1p([len(t) for t in TX]); dec = np.digitize(ln, np.quantile(ln, np.linspace(0, 1, 11)[1:-1]))
    ts = np.array([datetime.strptime(d[:19], "%Y-%m-%dT%H:%M:%S").timestamp() if d else np.nan for d in DT])
    hr = np.array([datetime.fromtimestamp(t).hour // 4 if t == t else 0 for t in ts]); ok_ = ~np.isnan(ts)
    day = np.digitize(np.where(ok_, ts, np.nanmedian(ts)), np.nanquantile(ts, np.linspace(0, 1, 21)[1:-1]))
    cols = [(dec == k) for k in range(10)] + [(day == k) for k in range(1, 20)] + [(hr == k) for k in range(1, 6)]
    return np.column_stack([np.ones(len(TX))] + cols).astype(float)


def controlled(NB, ART, q_own, tot, C, rng):
    """q 에서 길이 · 날짜 · 시각 효과를 뺀 잔차의 이웃 가중 평균 ↔ 내 잔차. 영 = 기사 안 잔차 섞기."""
    v = ~np.isnan(q_own); beta = np.linalg.lstsq(C[v], q_own[v], rcond=None)[0]
    res = np.where(v, q_own - C @ beta, np.nan)
    def one(rv):
        vv = ~np.isnan(rv); W = np.where((NB >= 0) & vv[np.maximum(NB, 0)], tot[np.maximum(NB, 0)], 0.0)
        loc = np.where(W.sum(1) > 0, (W * np.nan_to_num(rv[np.maximum(NB, 0)])).sum(1) / np.maximum(W.sum(1), 1e-9), np.nan)
        loc[(W > 0).sum(1) < 5] = np.nan; return rho(rv, loc)
    nulls = []
    for _ in range(NPERM):
        r2 = res.copy()
        for a in np.unique(ART):
            w = np.flatnonzero(ART == a); r2[w] = res[rng.permutation(w)]
        nulls.append(one(r2))
    nulls = [x for x in nulls if x is not None]
    # 같은 추정기로 통제 전 값
    raw_ = one(np.where(v, q_own, np.nan))
    return raw_, one(res), float(np.mean(nulls)), float(np.std(nulls))


HOST = ["증오/혐오", "화남/분노", "역겨움/징그러움", "우쭐댐/무시함", "한심함", "짜증"]


def harsh(TX, M):
    """거친 말투 통제 열: 적대 감정 확률 (KOTE 여섯 라벨 평균) 십분위 + 사전 걸림 (hostile_lex) + 부정 감정 확률 십분위."""
    from emotion_cats import sign_of_label
    vec, clf, labs = M["vec"], M["clf"], M["labs"]; P = clf.predict_proba(vec.transform(TX))
    h = P[:, [labs.index(x) for x in HOST]].mean(1); ng = P[:, [i for i, l in enumerate(labs) if sign_of_label(l) == "부정"]].mean(1)
    dz = lambda v: np.digitize(v, np.quantile(v, np.linspace(0, 1, 11)[1:-1]))
    lx = np.array([HL.lex(t) for t in TX], float)
    cols = [(dz(h) == k) for k in range(1, 10)] + [(dz(ng) == k) for k in range(1, 10)] + [lx > 0]
    return np.column_stack(cols).astype(float), float(lx.mean()), float(np.corrcoef(h, ng)[0, 1])


def main():
    rng = np.random.default_rng(SEED)
    M = pickle.load(open("cache/landscape/kote_model.pkl", "rb"))
    ab = json.load(open(AB.OUT, encoding="utf-8"))["issues"]
    items = AB.load_items(); allnames = sorted({x["issue"] for x in items})
    ARGS = sys.argv[1:]; res = {}; pooled = []
    for name in (ARGS or allnames):
        key = name if name in ab else next((k for k in ab if k.endswith(name)), None)
        if key is None: print("라벨 없음", name); continue
        iss = key
        lab = {nz(x["text"]) for x in items if x["issue"] == iss}
        # 이슈 이름 -> SRC_ALL 이름 (앞 두 글자 · 이슈)
        cand = [f"{nm[:2]} · {i}" for nm, ts, EV, d0, d1 in SRC_ALL for i in members("main")[nm] if i == iss or f"{nm[:2]} · {i}" == iss]
        if not cand: print("이슈 못 찾음", iss); continue
        cname = cand[0]
        try: n, TX, ART, X, LK, DL, DT = load(cname, rng, lab)
        except SystemExit as e: print(e); continue
        if len(TX) < 500: print("건너뜀", cname, len(TX)); continue
        NB = cross_nb(X, ART, K); q_loc, c_loc = field(NB, LK, DL)
        tot = LK + DL; q_own = np.where(tot >= MIN_OWN, DL / np.maximum(tot, 1), np.nan)
        r_real = rho(q_own, q_loc); nulls = []
        for _ in range(NPERM):
            l2, d2 = LK.copy(), DL.copy()
            for a in np.unique(ART):
                w = np.flatnonzero(ART == a); p = rng.permutation(w); l2[w] = LK[p]; d2[w] = DL[p]
            t2 = l2 + d2; qo = np.where(t2 >= MIN_OWN, d2 / np.maximum(t2, 1), np.nan); ql, _ = field(NB, l2, d2); nulls.append(rho(qo, ql))
        nulls = [v for v in nulls if v is not None]
        C0 = covars(TX, DT); Hc, lxr, _ = harsh(TX, M); cr = controlled(NB, ART, q_own, tot, C0, rng); ch = controlled(NB, ART, q_own, tot, np.column_stack([C0, Hc]), rng)
        r = dict(rho_harsh=ch[1], harsh_null=ch[2], harsh_sd=ch[3], lex_rate=lxr, rho_raw2=cr[0], rho_ctrl=cr[1], ctrl_null=cr[2], ctrl_sd=cr[3], n_all=n, n=len(TX), n_own=int((~np.isnan(q_own)).sum()), rho=r_real, null_mean=float(np.mean(nulls)), null_sd=float(np.std(nulls)),
                 q_loc_med=float(np.nanmedian(q_loc)), c_loc_med=float(np.nanmedian(c_loc)))
        # 2 옹호 · 비난
        T = max(ab[iss].get("clash", {}).items(), key=lambda kv: kv[1], default=(None, 0))[0]
        r["target"] = T
        if T:
            idx = {t: j for j, t in enumerate(TX)}; side = {}
            raw = {}
            for l in open(AB.RAW, encoding="utf-8"):
                if l.strip():
                    o = json.loads(l); raw[o["id"]] = o
            for x in items:
                if x["issue"] != iss or x["id"] not in raw or not raw[x["id"]]["a"]: continue
                j = idx.get(nz(x["text"]))
                if j is None: continue
                b, a, *_ = AB.clean(raw[x["id"]]["a"], x)
                if T in b and T not in a: side[j] = -1
                elif T in a and T not in b: side[j] = 1
            J = np.array(sorted(side)); S = np.array([side[j] for j in J])
            r["n_adv"], r["n_bl"] = int((S > 0).sum()), int((S < 0).sum())
            if len(J) >= 20 and (S > 0).sum() >= 5 and (S < 0).sum() >= 5:
                def qshare(m):
                    l, d = LK[J[m]].sum(), DL[J[m]].sum(); return float(d / max(l + d, 1))
                r["q_adv"], r["q_bl"] = qshare(S > 0), qshare(S < 0)
                kk = min(5, len(J) - 1); nn = NearestNeighbors(n_neighbors=kk + 1, metric="cosine").fit(X[J]).kneighbors(X[J], return_distance=False)[:, 1:]
                opp = (S[nn] != S[:, None]).mean(1); pa = (S > 0).mean(); exp = 2 * pa * (1 - pa)
                cv = c_loc[J]
                r["opp"], r["opp_exp"] = float(opp.mean()), float(exp); r["rho_opp_conflict"] = rho(opp, cv)
                pooled.append((opp, cv))
        res[cname] = r
        print(cname, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    if pooled:
        o = np.concatenate([a for a, _ in pooled]); c = np.concatenate([b for _, b in pooled]); res["_pooled_rho_opp_conflict"] = [rho(o, c), len(o)]
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = lambda v, p=2: "-" if v is None else f"{v:.{p}f}"
    L = ["# 클러스터 없는 갈등 장 (초벌, D 번호 없음)", "",
         f"이슈마다 댓글 전부 (최대 {NMAX}), bge 코사인, 다른 기사 이웃 {K}. 내 비공감 몫 q = 비공감 ÷ (공감 + 비공감) (반응 ≥ {MIN_OWN}). 장 값 = 이웃 풀 (반응 ≥ {MIN_LOC}).",
         "1) ρ = 내 q ↔ 이웃 풀 q 스피어만. 영 = 같은 기사 안에서 (공감, 비공감) 쌍을 섞음 (평균 ± sd, 20 회). ρ 가 영보다 크면 의미 위치가 반응 갈림을 예측.",
         "2) 맞붙음 최대 대상 T 의 옹호만 · 비난만 댓글 (표본 층화 → 반응 비교는 참고): q 옹호 · 비난, 가까운 T 댓글 5 개 중 반대편 몫 (무작위 기대), 그 몫 ↔ 장 값 (풀 갈등) ρ.", "",
         "| 이슈 | n | 반응 있는 n | ρ (풀) | ρ 이웃평균 | ρ 통제 (길이 · 날짜 · 시각) | 통제 영 | ρ + 거친 말투 통제 | 영 | 사전 걸림 몫 | 영 | 장 q 중앙 | T | 옹호 · 비난 n | q 옹호 / 비난 | 반대편 몫 (기대) | ρ(반대편, 장) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, r in res.items():
        if nm.startswith("_"): continue
        L.append(f"| {nm} | {r['n']} | {r['n_own']} | {f(r['rho'])} | {f(r['rho_raw2'])} | {f(r['rho_ctrl'])} | {f(r['ctrl_null'])} ± {f(r['ctrl_sd'])} | {f(r['rho_harsh'])} | {f(r['harsh_null'])} ± {f(r['harsh_sd'])} | {f(r['lex_rate'])} | {f(r['null_mean'])} ± {f(r['null_sd'])} | {f(r['q_loc_med'])} | {r.get('target') or '-'} | {r.get('n_adv', '-')} · {r.get('n_bl', '-')} | {f(r.get('q_adv'))} / {f(r.get('q_bl'))} | {f(r.get('opp'))} ({f(r.get('opp_exp'))}) | {f(r.get('rho_opp_conflict'))} |")
    if pooled: L += ["", f"이슈 합친 ρ(반대편 몫, 장 값) = {f(res['_pooled_rho_opp_conflict'][0])} (n = {res['_pooled_rho_opp_conflict'][1]})"]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT, REP)


if __name__ == "__main__":
    main()
