# -*- coding: utf-8 -*-
"""
Multi-View 이슈 단위 시간 변화 (D117, 설계 docs/pipeline_gates.md D117). 식 = multiview_resolution.value (D102~D108) 그대로, 단위 = D116 이슈 (제목 소속, 12/01 수정 · 전 issue_filter 하한 집합, multiview_issue 와 같은 소속),
창 규칙 = D106 그대로 (가운데 W/4 간격 · 폭 ±W/2 · 기사 5 이상 · 다시 뽑기 100 -> 값 + 95% 구간). LLM 없음 · 읽기만.
D119 댓글 흐름 = 댓글 작성 시각 창 (comment_flow). W: 참여도 12 · 파급력 12 · 복잡도 (이어짐) 12 · 갈등 두 줄 48 (해상도 없음 - readable=false, 표시용 선택).
기사 시각 h 는 주제마다 자기 t0 기준이라 절대 시각으로 바꿔 합침.
-> cache/landscape/multiview_issue_time.json · docs/multiview_issue_time_report.md
python pipeline/multiview_issue_time.py
"""
import json, os, sys, zlib
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from issue_keywords import SRC_ALL, members, pub_dates
import multiview_resolution as MR
from multiview_issue import IND
from email.utils import parsedate_to_datetime

NB = 100; MINA = MR.MINA
K118 = 80   # D118: 갈등 시간 창 = 시간 가까운 기사 80 개 (후보 20 · 40 · 80 중 R_t ≥ .70 · 층 ≥ 2 를 넘는 가장 작은 것, 주제 단위 R_t .76 · 층 2.7)
WIN = {"참여도": (12, True), "갈등 한 표": (48, False), "갈등 반응 무게": (48, False), "파급력": (12, True), "복잡도": (12, True)}


def combine_h(ts):
    """multiview_issue.combine 과 같은 합치기 (같은 순서 · 같은 중복 제거) + 절대 시각 (시간 단위, 기준 = 가장 이른 주제 t0)."""
    t0s = {}
    for T in ts:
        try: t0s[T] = datetime.fromisoformat(AX.J(T, "base")["issue"]["t0"])
        except Exception: pass
    ref = min(t0s.values()); parts = []; row = {}; day = []
    for T in ts:
        try: D = MR.load(T)
        except Exception as e: print("건너뜀", T, str(e)[:60]); continue
        pd = {u: t.strftime("%Y-%m-%d") for u, t in pub_dates(T).items()}
        keep = [i for i, a in enumerate(D["A"]) if a["u"].split("?")[0] not in row]
        parts.append((D, keep, pd, (t0s[T] - ref).total_seconds() / 3600))
        for i in keep: row[D["A"][i]["u"].split("?")[0]] = None
    row = {}; off = 0; keys = ("X", "logc", "nc", "nv", "nneg", "L", "Dk", "R", "g", "h"); out = {k: [] for k in keys}; C = []
    for D, keep, pd, dh in parts:
        for i in keep:
            u = D["A"][i]["u"].split("?")[0]; row[u] = len(day); day.append(pd.get(u))
        for k in keys:
            a = np.asarray(D[k])[keep]
            out[k].append(a + (off if k == "g" else dh if k == "h" else 0))
        out.setdefault("ti", []).append(np.array([D["A"][i].get("ti", "") for i in keep], dtype=object))
        C.append(D["C"]); off += len(D["C"])
    G = {k: np.concatenate(v) for k, v in out.items()}; G["C"] = np.vstack(C); return G, row, ref  # ti = 기사 제목 (창 대표 제목용)


def heads(D, sel, m=2):
    """창 대표 제목: 창 기사 중 댓글 많은 순 m 개 (D106 사례 읽기와 같은 고르기). 화면 해석용, 값 계산엔 안 씀."""
    o = sel[np.argsort(-D["nc"][sel], kind="stable")][:m]; return [str(D["ti"][i])[:70] for i in o]


def eb_share(nneg, nv):
    """D118: 기사마다 '반응 1 이상 댓글 중 비공감 > 공감' 몫을 이슈 안 베타 사전 (적률법) 으로 줄임 -> 댓글 적은 기사가 튀지 않고, 댓글 많은 기사가 창을 혼자 끌지 않음 (기사 같은 무게)."""
    m = nv >= 1; p = nneg[m] / nv[m]; mu = nneg[m].sum() / nv[m].sum()
    vb = max(np.var(p) - np.mean(mu * (1 - mu) / nv[m]), 1e-6); s = max(mu * (1 - mu) / vb - 1, 1)
    return (nneg + mu * s) / (nv + s), m


def conflict_k(D, idx, ref, key):
    """D118 갈등 시간 줄: 이슈 기사를 시각순으로 놓고 K118 개씩 (K/4 간격) 창. 값 = 창 안 기사 EB 몫 평균, 구간 = 기사 다시 뽑기 100. 시각 = 창 기사 시각 가운데값."""
    e, m = eb_share(D["nneg"][idx], D["nv"][idx]); j = idx[m]; e = e[m]; o = np.argsort(D["h"][j]); j, e = j[o], e[o]; h = D["h"][j]
    rg = np.random.default_rng([118, zlib.crc32(key.encode())]); pts = []
    for s in range(0, len(j) - K118 + 1, K118 // 4):
        w = e[s:s + K118]; bs = [rg.choice(w, K118).mean() for _ in range(NB)]
        pts.append(dict(t=(ref + timedelta(hours=float(np.median(h[s:s + K118])))).strftime("%Y-%m-%dT%H:%M"), v=float(w.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=K118,
                        a=(ref + timedelta(hours=float(h[s]))).strftime("%Y-%m-%dT%H:%M"), b=(ref + timedelta(hours=float(h[s + K118 - 1]))).strftime("%Y-%m-%dT%H:%M"), tt=heads(D, j[s:s + K118])))
    return dict(K=K118, readable=True, pv=float(e.mean()) if len(e) else None, n_art=int(len(j)), t0=(ref + timedelta(hours=float(h.min()) if len(h) else 0)).strftime("%Y-%m-%dT%H:%M"), pts=pts)


def comment_times(ts, row, ref, X=None):
    """D119 · D121: 기사 줄 번호 -> 댓글 [작성 시각 (h, combine_h 기준 ref), 댓글 거리]. 댓글 거르기 = MR.load 와 같음 (1 단 · 지워지지 않음). 같은 URL 은 처음 본 주제 것만.
    댓글 거리 (D121) = (1 − cos(댓글, 자기 기사)) ÷ (1 − cos(댓글, 비교군 기사 평균 방향)) - 1 이면 아무 뉴스 기사만큼 멀다. bge-m3 (기사 · 댓글 같은 모델, 이미 받은 것). 임베딩 없는 댓글은 거리 nan."""
    from multiview_raw import rows, ok
    from multiview_spread_tangle import _ZR
    rbar = _ZR.mean(0); CT = {}
    for T in ts:
        d = topics.load()[T]['d']; E = {}
        if X is not None and os.path.exists(f"{d}/bge_comment_full.npz"):
            z = np.load(f"{d}/bge_comment_full.npz", allow_pickle=True); E = {str(k): j for j, k in enumerate(z["keys"])}; Z = z["emb"]
        for x in rows(f"{d}/full_comments.jsonl"):
            i = row.get(x.get("u", "").split("?")[0])
            if i is None or i in CT: continue
            L = []
            for c in x.get("comments", []):
                if (c.get("level") or 1) not in (1, "1") or not ok(c) or not c.get("date"): continue
                t = (datetime.fromisoformat(c["date"][:19]) - ref).total_seconds() / 3600; dd = np.nan; j = E.get(c["text"])
                if j is not None and len(c["text"]) >= 20:   # D121 점검: 20 자 미만 짧은 댓글은 거리가 길이 따라 멀게 나옴 (북한 4.1 만 댓글 ρ −.38, <20 자 .90 · 100 자+ .76) -> 거리에서만 뺌 (댓글 흐름엔 그대로)
                    v = Z[j].astype("float32"); v /= np.linalg.norm(v); dd = float((1 - v @ X[i]) / max(1 - v @ rbar, 1e-6))
                L.append((t, dd, int(c.get("likes") or 0), int(c.get("dislikes") or 0), float(zlib.crc32(str(c.get("author_masked_id") or "").encode())) if c.get("author_masked_id") else -1.0, int(c.get("reply_count") or 0)))   # D129: 댓글 공감 · 비공감도 같이 (갈등 줄을 댓글 시각 창으로)
            CT[i] = np.array(L) if L else np.zeros((0, 6))   # D141: 열 4 = 가린 계정 (crc32, 없으면 -1) · 열 5 = 받은 답글 수
    return CT


W0 = int(os.environ.get("SIMPLE_W0", 12)); SFX = "" if W0 == 12 else f"_w{W0}"   # 12/03: 시작 창 선택 (12 · 24 · 48 h). 12 가 아니면 파일 이름에 _w{W0} 이 붙고 보고서는 안 씀
WS = tuple(w for w in (12, 24, 48) if w >= W0); WS_BASE = WS   # 12/03: 고른 창 (12 · 24 h) 에서 값이 안 나오는 칸만 더 넓은 창으로 넓혀 시간 축을 채움 (화면에서 선이 흐려짐)   # D120: 창은 12 h 로 시작, 기사 (댓글 줄은 댓글 단 기사) 5 미만이면 24 · 48 로 넓힘 (D106 이 시험한 세 창 그대로, 새 손 값 없음)


def grid(D, idx, CT):
    """D120 공통 가로축: 이슈 첫 기사 ~ 마지막 기사 · 댓글, 3 h 간격. 그 시각 ±6 h 에 기사나 댓글이 하나라도 있는 점만 (살아 있는 때)."""
    h = D["h"][idx]; ct = np.concatenate([CT[j][:, 0] for j in idx if j in CT and len(CT[j])] or [np.zeros(0)])
    al = np.concatenate([h, ct]); g = np.arange(np.floor(al.min() / 3) * 3, al.max() + 3, 3); al = np.sort(al)
    return np.array([c for c in g if np.searchsorted(al, c + 6, "right") > np.searchsorted(al, c - 6, "left")])


WS_WIDE = tuple(w for w in (12, 24, 48, 96, 192, 384, 768, 1536) if w >= W0)   # 12/03: 파급력 · 지지도는 값이 나오는 구간이 너무 좁아 (48 h 로도 기사 · 댓글이 모자란 곳은 점 없음) 창을 이슈 전체 길이까지 넓힘 (넓힌 곳은 줄 밑 회색 막대)


def series(G, ref, key, lab, unit_t, fval, fsel=None, n_need=1, ws=None):   # 12/03: 최소 개수 문턱 없음 (근거 없음) - 값이 정의되는 최소 조건 (fval 이 None 을 안 낼 때) 만 지키고, 안 나올 때만 창을 넓힘
    """G 의 점마다 창 W = 12 → 24 → 48: unit_t (단위마다 시각 배열 목록) 에서 ±W/2 안에 든 단위가 n_need 이상인 가장 작은 W. 값 = fval(단위 번호, 창 마스크), 구간 = 단위 다시 뽑기 100."""
    rg = np.random.default_rng([120, zlib.crc32((lab + key).encode())]); pts = []
    for c in G:
        x = None
        for W in (ws or WS):   # 12/03: 단위 수만 채우고 값이 비면 (예: 방향 있는 댓글 모자람) 그 칸을 버리지 않고 더 넓은 창을 시도
            m = [np.abs(t - c) <= W / 2 for t in unit_t]; u = np.array([k for k, mm in enumerate(m) if mm.any()])
            if len(u) < n_need: continue
            x = fval(u, m)
            if x is not None: break
        if x is None: continue
        bs = [fval(u[rg.integers(0, len(u), len(u))], m) for _ in range(NB)]; bs = [b for b in bs if b is not None and np.isfinite(b)]
        lo, hi = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if len(bs) >= NB // 2 else (float(x), float(x))   # 글이 너무 적어 다시 뽑은 값이 안 나오면 띠 없음 (점은 그대로 찍음)
        pts.append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), v=float(x), lo=lo, hi=hi, n=int(len(u)), W=W))
    v = np.array([p["v"] for p in pts]); se = np.array([(p["hi"] - p["lo"]) / 3.92 for p in pts if p["hi"] > p["lo"]])
    Rt = float(1 - np.mean(se ** 2) / np.var(v, ddof=1)) if len(v) > 2 and len(se) and np.var(v) > 0 else None
    return dict(readable=Rt is not None and Rt >= .70, Rt=Rt, W=12, pts=pts)


SECS = ["정치", "경제", "사회", "생활/문화", "IT/과학", "세계", "오피니언", "연예", "스포츠", "기타"]   # D136: 네이버 뉴스 섹션 (기사 페이지에서 받은 것, 라벨 아님)


def section_band(G, idx, ref, D, CT, row):
    """D136 면 띠: 창마다 기사 (또는 댓글 줄은 댓글) 가 어느 섹션 기사였나. art = 창 안 기사 수 · com = 창 안 댓글 수 (댓글이 달린 기사의 섹션). 창 규칙은 series 와 같다."""
    sm = json.load(open("cache/section/sections.json", encoding="utf-8")) if os.path.exists("cache/section/sections.json") else {}
    inv = {i: u for u, i in row.items()}; cat = []
    for j in idx:
        a = (sm.get(inv[j]) or {}).get("act"); cat.append(SECS.index(a) if a in SECS else len(SECS) - 1)
    cat = np.array(cat); h = D["h"][idx]; ct = [CT[j][:, 0] if j in CT and len(CT[j]) else np.zeros(0) for j in idx]; out = {"art": [], "com": []}
    for c in G:
        for W in WS:
            m = np.abs(h - c) <= W / 2
            if m.sum() >= MINA: break
        else: m = None
        if m is not None: out["art"].append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), n=np.bincount(cat[m], minlength=len(SECS)).tolist(), W=W))
        for W in WS:
            k = np.array([int((np.abs(t - c) <= W / 2).sum()) for t in ct])
            if (k > 0).sum() >= MINA: break
        else: continue
        out["com"].append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), n=np.bincount(cat, weights=k, minlength=len(SECS)).astype(int).tolist(), W=W))
    return out


def issue_rows(D, idx, ref, key, CT):
    """D120 이슈 화면 줄 (모두 같은 가로축 G). 기사 시각 줄: 참여도 (기사당 댓글) · 갈등 (D118 EB 몫) · 파급력 · 복잡도. 댓글 시각 줄: 댓글 흐름 (D119) · 댓글 거리 (D121)."""
    G = grid(D, idx, CT); h = D["h"][idx]; at = [np.array([x]) for x in h]; r = {}
    for mkey, lab in (("참여도", "참여도"), ("파급력", "파급력"), ("복잡도 (이어짐)", "복잡도")):
        if lab == "복잡도":   # D124: 창 안 쟁점이 하나뿐이면 서로 다른 쟁점 쌍이 없으니 얽힘 = 0 (끊지 않음)
            r[lab] = series(G, ref, key, lab, at, lambda u, m, mk=mkey: (lambda x: 0.0 if x is None and len(u) else x)(MR.value(mk, idx[u], D)))
        else:
            r[lab] = series(G, ref, key, lab, at, lambda u, m, mk=mkey: MR.value(mk, idx[u], D), ws=WS_WIDE if lab == "파급력" else None)
    for q, lab in enumerate(("복잡도 고름", "복잡도 다름", "복잡도 이어짐")):   # D125
        r[lab] = series(G, ref, key, lab, at, lambda u, m, q=q: (lambda x: None if x is None else x[q])(MR.complex_parts(idx[u], D)) if len(u) else None)
        pp = MR.complex_parts(idx, D); r[lab]["pv"] = None if pp is None else pp[q]
    e, mm = eb_share(D["nneg"][idx], D["nv"][idx]); ji = np.where(mm)[0]
    r["갈등 한 표"] = series(G, ref, key, "갈등", [np.array([h[k]]) for k in ji], lambda u, m: float(e[ji[u]].mean()))
    # D127 갈등 세부 (기사 시각 창, 창 안 기사들의 공감 · 비공감 합): 반응 무게 = 비공감 ÷ (공감 + 비공감) · 찬반 균형 = 1 − |공감 − 비공감| ÷ (공감 + 비공감) (Reddit 논쟁도와 같은 꼴: 한쪽이 압도하지 않고 팽팽할수록 큼)
    def bal(u):
        Ls, Ds = D["L"][idx[u]].sum(), D["Dk"][idx[u]].sum(); return float(1 - abs(Ls - Ds) / (Ls + Ds)) if Ls + Ds > 0 else None
    r["갈등 반응 무게"] = series(G, ref, key, "갈등 반응 무게", at, lambda u, m: MR.value("갈등", idx[u], D))
    r["갈등 반응 무게"]["pv"] = MR.value("갈등", idx, D)
    r["갈등 찬반 균형"] = series(G, ref, key, "갈등 찬반 균형", at, lambda u, m: bal(u))
    r["갈등 찬반 균형"]["pv"] = bal(np.arange(len(idx)))
    # D127 기사 흐름 (참여도): 창 안 기사 수 ÷ 창 폭 (시간당), log(1 + x) - 댓글 흐름과 같은 꼴
    pts = []
    for c in G:   # 12/03: 시간당 개수는 글이 적은 것 자체가 값 (낮은 흐름) 이라 최소 개수 · 넓히기 없이 고른 창 폭 그대로 개수 ÷ 폭 (0 포함)
        W = WS[0]; n = int((np.abs(h - c) <= W / 2).sum())
        pts.append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), v=float(np.log1p(n / W)), lo=float(np.log1p(n / W)), hi=float(np.log1p(n / W)), n=n, W=W))
    r["기사 흐름"] = dict(readable=True, Rt=None, W=12, pts=pts, pv=float(np.log1p(len(idx) / max(float(G.max() - G.min()), 12.0))) if len(G) else None)
    J = [j for j in idx if j in CT and len(CT[j])]; ct = [CT[j][:, 0] for j in J]; cd = [CT[j][:, 1] for j in J]
    # 댓글 흐름 (D119): 창 폭으로 나눠야 해서 series 를 안 씀
    rg = np.random.default_rng([119, zlib.crc32(key.encode())]); pts = []
    for c in G:   # 12/03: 최소 개수 · 넓히기 없이 고른 창 폭 그대로 (위 기사 흐름과 같은 이유)
        W = WS[0]; w = np.array([(np.abs(t - c) <= W / 2).sum() for t in ct], float)
        ww = w[w > 0]; jj = np.array(J)[w > 0]; bs = [np.log1p(ww[rg.integers(0, len(ww), len(ww))].sum() / W) for _ in range(NB)] if len(ww) else [0.0]
        pts.append(dict(t=(ref + timedelta(hours=float(c))).strftime("%Y-%m-%dT%H:%M"), v=float(np.log1p(ww.sum() / W)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                        n=int(len(ww)), nc=int(ww.sum()), W=W, tt=[str(D["ti"][i])[:70] for i in jj[np.argsort(-ww, kind="stable")][:2]]))
    v = np.array([p["v"] for p in pts]); se = np.array([(p["hi"] - p["lo"]) / 3.92 for p in pts]); Rt = float(1 - np.mean(se ** 2) / np.var(v, ddof=1)) if len(v) > 2 else None
    allc = np.concatenate(ct) if ct else np.zeros(0)
    r["댓글 흐름"] = dict(readable=Rt is not None and Rt >= .70, Rt=Rt, W=12, n_com=int(len(allc)), late24=float(np.mean([(CT[j][:, 0] - D["h"][j] > 24).mean() for j in J])) if J else None, pts=pts)
    def dist(u, m):
        num = sum(np.nansum(cd[k][m[k]]) for k in u); den = sum((np.isfinite(cd[k]) & m[k]).sum() for k in u); return float(num / den) if den else None
    r["댓글 거리"] = series(G, ref, key, "댓글 거리", ct, dist)
    # D129 갈등 세 줄을 댓글 작성 시각 창으로 (12/02 개발자 '같은 댓글 메타데이터 지표인데 왜 끊기지'): 기사 시각 창은 기사가 끊긴 뒤에도 댓글이 달리는 끝쪽에서 점이 없었음.
    # 단위 = 창 안에 댓글이 있는 기사 (다시 뽑기용), 값은 창 안 댓글 전체. 옛 기사 시각 줄은 '(기사 시각)' 이름으로 데이터에 남김.
    for lab in ("갈등 한 표", "갈등 반응 무게", "갈등 찬반 균형"): r[lab + " (기사 시각)"] = r.pop(lab)
    lk = [CT[j][:, 2] for j in J]; dk = [CT[j][:, 3] for j in J]
    def votes(u, m):
        l = d = nr = nn = sm = 0.0
        for k in u:
            mk = m[k]; l += lk[k][mk].sum(); d += dk[k][mk].sum(); rr = (lk[k] + dk[k] >= 1) & mk; nr += rr.sum(); nn += (rr & (dk[k] > lk[k])).sum(); sm += np.minimum(lk[k], dk[k])[mk].sum()
        return l, d, nr, nn, sm
    fv = {"갈등 한 표": lambda u, m: (lambda v: v[3] / v[2] if v[2] > 0 else None)(votes(u, m)),
          "갈등 반응 무게": lambda u, m: (lambda v: v[1] / (v[0] + v[1]) if v[0] + v[1] > 0 else None)(votes(u, m)),
          "갈등 댓글 맞붙음": lambda u, m: (lambda v: 2 * v[4] / (v[0] + v[1]) if v[0] + v[1] > 0 else None)(votes(u, m))}   # D130: 한 댓글 안에서 공감과 비공감이 맞붙은 몫 = 2 Σ min(공감, 비공감) ÷ Σ(공감 + 비공감) (찬반 균형은 반응 무게의 2 min(w, 1 − w) 라 같은 정보였음)
    allm = [np.ones(len(t), bool) for t in ct]; ua = np.arange(len(J))
    for lab, f in fv.items():
        r[lab] = series(G, ref, key, lab, ct, f); r[lab]["pv"] = f(ua, allm)
    # D141 참여도 세부 (댓글 시각 창, 갈등 세 줄과 같은 단위): 답글 이어짐 = 답글 받은 댓글 몫 · 집중도 = 계정 위 10% 가 낸 댓글 몫 · 지속성 = 창 안 계정 중 서로 다른 기사 2 개 이상에 단 몫.
    # 계정 ID 는 앞 4 자만 가려져 있어 집중도 · 지속성은 합쳐진 사람만큼 위로 기욺 (하한이 아니라 편향 방향이 위). 단위 = 창 안에 댓글이 있는 기사 (다시 뽑기용).
    au = [CT[j][:, 4] for j in J]; rp = [CT[j][:, 5] for j in J]
    def part(u, m):
        ids = np.concatenate([au[k][m[k]] for k in u] or [np.zeros(0)]); art = np.concatenate([np.full(int(m[k].sum()), int(k)) for k in u] or [np.zeros(0, int)]); rr = np.concatenate([rp[k][m[k]] for k in u] or [np.zeros(0)])
        return ids, art, rr
    def f_reply(u, m):
        ids, art, rr = part(u, m); return float((rr >= 1).mean()) if len(rr) else None
    def f_conc(u, m):
        ids, art, rr = part(u, m); ids = ids[ids >= 0]
        if len(ids) < 10: return None
        c = np.sort(np.unique(ids, return_counts=True)[1])[::-1]; kk = max(1, int(np.ceil(len(c) * 0.10))); return float(c[:kk].sum() / c.sum())
    def f_pers(u, m):
        ids, art, rr = part(u, m); g = ids >= 0; ids, art = ids[g], art[g]
        if len(ids) < 10: return None
        S = {}
        for i, a in zip(ids.tolist(), art.tolist()): S.setdefault(i, set()).add(a)
        return float(np.mean([len(v) >= 2 for v in S.values()]))
    for lab, f in (("답글 이어짐", f_reply), ("집중도", f_conc), ("지속성", f_pers)):
        r[lab] = series(G, ref, key, lab, ct, f); r[lab]["pv"] = f(ua, allm)
    u = np.arange(len(J)); pv = dist(u, allm); rg = np.random.default_rng([121, zlib.crc32(key.encode())])
    bs = [dist(u[rg.integers(0, len(u), len(u))], allm) for _ in range(NB)]; bs = [b for b in bs if b is not None]
    r["댓글 거리"].update(pv=pv, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None)
    # 창 대표 제목 (기사 시각 줄): 그 점 ±W/2 기사 중 댓글 많은 것
    for lab in ("참여도", "파급력", "복잡도", "복잡도 고름", "복잡도 다름", "복잡도 이어짐", "갈등 한 표", "갈등 반응 무게", "갈등 댓글 맞붙음", "댓글 거리"):
        for p in r[lab]["pts"]:
            c = (datetime.fromisoformat(p["t"]) - ref).total_seconds() / 3600; sel = idx[np.abs(h - c) <= p["W"] / 2]
            p["tt"] = heads(D, sel) if len(sel) else []
            if lab.startswith("복잡도") and len(sel): p["one"] = bool(len(np.unique(D["g"][sel])) < 2)   # D127: 창 안 쟁점이 하나뿐 (D124 로 0 을 둔 곳) - 화면에서 빈 점
    # D127 기사 점 (분포): 기사마다 값을 시각과 함께 (창 평균 뒤 흩어짐을 그대로 보임)
    rawv = {"참여도": D["logc"][idx], "파급력": D["R"][idx]}
    for lab, v in rawv.items():
        ok = np.isfinite(v); r[lab]["raw"] = dict(t0=ref.strftime("%Y-%m-%dT%H:%M"), h=[round(float(x), 2) for x in h[ok]], v=[round(float(x), 3) for x in v[ok]])
    r["_grid"] = dict(a=(ref + timedelta(hours=float(G.min()))).strftime("%Y-%m-%dT%H:%M"), b=(ref + timedelta(hours=float(G.max()))).strftime("%Y-%m-%dT%H:%M"), n=int(len(G)))
    return r


def main():
    """D120 · D121: 이슈마다 issue_rows (공통 축). 갈등 80 (D118 기사 수 창) 은 기록용으로 같이 둠."""
    F = members("main"); res = {}; cnt = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = combine_h(ts); CT = comment_times(ts, row, ref, D["X"])
        for i, v in F[name].items():
            idx = np.array([row[u] for u in v if u in row]); key = f"{name[:2]} · {i}"
            r = issue_rows(D, idx, ref, key, CT); r["_section"] = dict(cats=SECS, **section_band(grid(D, idx, CT), idx, ref, D, CT, row)); r["갈등 80"] = conflict_k(D, idx, ref, key)
            cnt[key] = {"기사": len(idx), "축 점": r["_grid"]["n"], **{lab: (len(r[lab]["pts"]), r[lab].get("Rt")) for lab in LABS}}
            res[key] = r; print(key, cnt[key], flush=True)
    L = ["# Multi-View 이슈 시간 변화 (D117 · D119 · D120 · D121)", "", "`python pipeline/multiview_issue_time.py` 가 만든다 - 손으로 고치지 말 것.",
         "공통 가로축 (D120) = 이슈 첫 기사 ~ 마지막 기사 · 댓글, 3 h 간격, ±6 h 에 기사나 댓글이 있는 점. 창은 12 h 로 시작해 단위 5 미만이면 24 · 48 h 로 넓힘. 칸 = 그린 점 수 / 축 점 · R_t (.70 미만 = 참고).", "",
         "| 이슈 | 기사 | 축 점 | " + " | ".join(LABS) + " |", "|---|---|---|" + "---|" * len(LABS)]
    f = lambda x: f"{x[0]} · {x[1]:.2f}" if x[1] is not None else f"{x[0]} · -"
    for k, c in cnt.items(): L.append(f"| {k} | {c['기사']} | {c['축 점']} | " + " | ".join(f(c[lab]) for lab in LABS) + " |")
    json.dump(res, open(f"cache/landscape/multiview_issue_time{SFX}.json", "w", encoding="utf-8"), ensure_ascii=False)
    if not SFX: open("docs/multiview_issue_time_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


LABS = ["답글 이어짐", "집중도", "지속성", "댓글 흐름", "참여도", "갈등 한 표", "파급력", "댓글 거리", "복잡도", "복잡도 고름", "복잡도 다름", "복잡도 이어짐", "갈등 반응 무게", "갈등 댓글 맞붙음", "기사 흐름"]


if __name__ == "__main__":
    main()
