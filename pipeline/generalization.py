# -*- coding: utf-8 -*-
"""
D93 일반화 - 주제 → 댓글 (설계 docs/generalization.md, 결과 보기 전에 고정해 커밋 42144e0) -> {SPLIT}/generalization.json · docs/generalization_report.md
제목 임베딩 = bge-m3 (OpenRouter, map_spread_data.embed 와 같은 호출, 11/24 개발자 승인 '돌려줘', ≈ $0.01 미만) -> cache/gen/title_bge.npz 캐시

p_c = 같은 무리 다른 기사 가운데 cos(c, b) < cos(c, a) 몫 · 천장 p_t = 제목의 같은 몫 · G = 1 − Σ(p̄_a − .5) / Σ(p_t,a − .5)
무리: 주제 = D70 기사 (판정 = 정치 섹션 뺀 기사 무리), 보통 뉴스 = 같은 섹션 · 같은 달 칸. 기준 = 섹션 G 를 주제 섹션 몫으로 (D82), δ = 섹션 G 표준편차.
python pipeline/generalization.py
"""
import concurrent.futures as cf, json, os, random, sys, time, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
try: import orcost
except ImportError: from pipeline import orcost
import axes as AX
import topics
from social_mbti import MINC, NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import tol, verdict
from interaction import is_pol, ok

SPLIT = AX.SPLIT; MINE = 10; CACHE = "cache/gen/title_bge.npz"


def embed(texts, bs=32):
    """map_spread_data.embed 와 같은 호출 (그 파일은 불러오면 위쪽 코드가 돌아서 옮겨 씀)"""
    import requests
    from dotenv import load_dotenv
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")
    def one(batch):
        for k in range(6):
            try:
                r = requests.post("https://openrouter.ai/api/v1/embeddings", headers={"Authorization": f"Bearer {key}"}, json={"model": "baai/bge-m3", "input": batch}, timeout=120)
                if r.status_code == 200:
                    j = r.json(); orcost.log(j, "baai/bge-m3"); d = sorted(j["data"], key=lambda x: x["index"])
                    if len(d) == len(batch): return [x["embedding"] for x in d]
            except requests.RequestException: pass
            time.sleep(min(30, 2 ** k) + random.random())
        return None
    B = [texts[i:i + bs] for i in range(0, len(texts), bs)]
    with cf.ThreadPoolExecutor(8) as ex: res = list(ex.map(one, B))
    k, v = [], []
    for b, r in zip(B, res):
        if r: k += b; v += r
    return k, np.array(v, np.float32)


def titles_vec(texts):
    have = {}
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True); have = {str(k): v for k, v in zip(z["keys"], z["emb"])}
    need = [t for t in dict.fromkeys(texts) if t and t not in have]
    if need:
        k, v = embed(need); have.update(zip(k, v)); os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.savez_compressed(CACHE, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), np.float32))
        print(f"제목 임베딩 새로 {len(k)} / 요청 {len(need)}", flush=True)
    return {t: unit(np.asarray(have[t], "float32")) for t in texts if t in have}


def spec(C, j, TA, tvec):
    """무리 TA (k×d) 의 j 번 기사 · 댓글 C → (p̄ − .5, p_t − .5) - 다른 기사 가운데 자기 기사가 더 가까운 몫"""
    k = TA.shape[0]
    if k < 3: return None
    s = C @ TA.T; o = s[:, j].copy(); s[:, j] = np.inf; pc = (s < o[:, None]).sum(1) / (k - 1)
    st = TA @ tvec; ot = st[j]; st[j] = np.inf; pt = (st < ot).sum() / (k - 1)
    return float(pc.mean() - .5), float(pt - .5)


def G_of(rows): return 1 - sum(r[0] for r in rows) / sum(r[1] for r in rows) if rows and sum(r[1] for r in rows) > 0 else np.nan


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; CEN, sec = centroids()
    # 보통 뉴스 재료
    meta = {json.loads(l)["u"]: json.loads(l) for l in open(f"{REF}/articles.jsonl", encoding="utf-8")}
    body, title = {}, {}
    for l in open(f"{REF}/bodies.jsonl", encoding="utf-8"):
        x = json.loads(l); body[x["u"]] = x.get("text") or ""; title[x["u"]] = x.get("title") or ""
    za = np.load(f"{REF}/bge_article.npz", allow_pickle=True); RA = {str(k): unit(np.asarray(v, "float32")) for k, v in zip(za["keys"], za["emb"])}
    zc = np.load(f"{REF}/bge_comment.npz", allow_pickle=True); EC = {str(k): v for k, v in zip(zc["keys"], zc["emb"])}; del zc
    RC = {}
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = [c for c in r.get("comments", []) if ok(c)]
        if len(cs) >= MINC:
            ce = [c["text"] for c in cs if c["text"] in EC]
            if len(ce) >= MINE: RC[r["u"]] = unit(np.array([EC[t] for t in ce], "float32"))
    # 제목 임베딩 (주제 D70 + 보통 뉴스)
    TT = {}
    for T in order:
        A = AX.J(T, "base")["articles"]; XI = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); TT[T] = {(x.get("u") or A[x["i"]].get("u")): (x["i"], A[x["i"]].get("ti") or "", A[x["i"]].get("h")) for x in XI}
    allt = [t for T in order for (_, t, _) in TT[T].values() if t] + [title[u] for u in meta if title.get(u)]
    print(f"제목 {len(set(allt))} 개 임베딩 (캐시 없는 것만 요청)", flush=True); TV = titles_vec(allt)
    # 보통 뉴스 유사 주제 = 섹션 · 달 칸
    cells = {}
    for u, m in meta.items():
        if body.get(u) in RA and title.get(u) in TV: cells.setdefault((m["sec"], m["ym"]), []).append(u)
    secrows = {s: [] for s in SEC}
    for (s, ym), us in cells.items():
        TA = np.stack([RA[body[u]] for u in us])
        for j, u in enumerate(us):
            if u in RC:
                r = spec(RC[u], j, TA, TV[title[u]])
                if r: secrows[s].append(r)
    rg = np.random.default_rng([93, 0]); SG = {s: G_of(secrows[s]) for s in SEC}
    SB = {s: np.array([G_of([secrows[s][i] for i in rg.integers(0, len(secrows[s]), len(secrows[s]))]) for _ in range(NB)]) if len(secrows[s]) >= 3 else None for s in SEC}
    DL = float(np.std([SG[s] for s in SEC if np.isfinite(SG[s])], ddof=1))
    print("보통 뉴스 섹션 G " + " · ".join(f"{s} {SG[s]:.3f} (기사 {len(secrows[s])})" for s in SEC) + f" · δ {DL:.3f}", flush=True)
    TOP = {}
    for T in order:
        d = topics.load()[T]["d"]; E = topic_emb(T); z = np.load(f"{d}/bge_comment_full.npz", allow_pickle=True); EK = {str(k): v for k, v in zip(z["keys"], z["emb"])}; del z
        art = {}
        for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
            x = json.loads(l); u = x.get("u")
            if u not in TT[T] or u not in E or "comments" not in x: continue
            cs = [c for c in x["comments"] if ok(c)]
            if len(cs) < MINC: continue
            ce = [c["text"] for c in cs if c["text"] in EK]
            if len(ce) < MINE or TT[T][u][1] not in TV: continue
            a = unit(np.asarray(E[u], "float32")); es = SEC[int(np.argmax(CEN @ a))]
            art[u] = dict(C=unit(np.array([EK[t] for t in ce], "float32")), a=a, t=TV[TT[T][u][1]], sec=es, pol=is_pol(u, es), h=TT[T][u][2])
        rt = np.random.default_rng([93, zlib.crc32(T.encode())])
        def block(us):
            TA = np.stack([art[u]["a"] for u in us]); rows = [spec(art[u]["C"], j, TA, art[u]["t"]) for j, u in enumerate(us)]; keep = [(u, r) for u, r in zip(us, rows) if r]
            R = [r for _, r in keep]; g = G_of(R); TB = np.array([G_of([R[i] for i in rt.integers(0, len(R), len(R))]) for _ in range(NB)])
            lab = [art[u]["sec"] for u, _ in keep]; w = {s: lab.count(s) / len(lab) for s in SEC}; use = [s for s in SEC if w[s] > 0 and SB[s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
            ref = float(sum(wi * SG[s] for wi, s in zip(ws, use))); RB = sum(wi * SB[s] for wi, s in zip(ws, use)); lo, hi = np.quantile(TB - RB, [.025, .975])
            days = {}
            for u, r in keep:
                if art[u]["h"] is not None: days.setdefault(int(art[u]["h"] // 24), []).append(r)
            return dict(n=len(R), G=dict(topic=g, ref=ref, d_ci=[float(lo), float(hi)], delta=DL, verdict=verdict(float(lo), float(hi), DL), ci=[float(np.quantile(TB, .025)), float(np.quantile(TB, .975))]),
                        title_spec=float(np.mean([r[1] for r in R]) + .5), comment_spec=float(np.mean([r[0] for r in R]) + .5),
                        day=[dict(d=k, G=G_of(v), n=len(v)) for k, v in sorted(days.items()) if len(v) >= 5 and np.isfinite(G_of(v))])
        us = list(art); oth = [u for u in us if art[u]["pol"] is False]
        o = dict(all=block(us), oth=block(oth) if len(oth) >= 5 else None); J = o["oth"] or o["all"]; o["judge"] = "oth" if o["oth"] else "all"
        o.update(G=J["G"], day=J["day"]); TOP[T] = o
        print(f"{T}: 판정 기사 {J['n']} | G {J['G']['topic']:.3f} [{J['G']['ci'][0]:.3f}, {J['G']['ci'][1]:.3f}] vs 보통 뉴스 {J['G']['ref']:.3f} {J['G']['verdict']} | 제목 특정도 {J['title_spec']:.3f} · 댓글 특정도 {J['comment_spec']:.3f} | 모든 기사 G {o['all']['G']['topic']:.3f}", flush=True)
    out = dict(D="D93", sec_G=SG, sec_n={s: len(secrows[s]) for s in SEC}, delta=DL, topic=TOP, order=order)
    json.dump(clean(tol(out)), open(f"{SPLIT}/generalization.json", "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    L = ["# D93 일반화 - 결과", "", "`python pipeline/generalization.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [generalization.md](generalization.md) (결과 보기 전에 고정, 커밋 42144e0). 네 주제 = 개발용 (D65).", "",
         "G = 1 − 댓글의 기사 특정도 ÷ 제목의 기사 특정도 (0 = 댓글이 제목만큼 그 기사를 말함, 1 = 같은 주제 다른 기사와 다를 바 없음).", "",
         "보통 뉴스 섹션 G (같은 섹션 · 같은 달 유사 주제): " + " · ".join(f"{s} {SG[s]:.3f} (기사 {len(secrows[s])})" for s in SEC) + f" · δ {DL:.3f}", "",
         "| 주제 | 판정 기사 | G [95%] | 보통 뉴스 | 차이 [95%] | 판정 | 제목 특정도 · 댓글 특정도 | 모든 기사 G | 날마다 G |", "|---|---|---|---|---|---|---|---|---|"]
    for T in order:
        o = TOP[T]; J = o[o["judge"]]; g = J["G"]
        L.append(f"| {T} | {J['n']} ({'그 밖' if o['judge'] == 'oth' else '모두'}) | {g['topic']:.3f} [{g['ci'][0]:.3f}, {g['ci'][1]:.3f}] | {g['ref']:.3f} | [{g['d_ci'][0]:+.3f}, {g['d_ci'][1]:+.3f}] | **{g['verdict']}** | {J['title_spec']:.3f} · {J['comment_spec']:.3f} | {o['all']['G']['topic']:.3f} | " + " ".join(f"{z['d'] + 1}일 {z['G']:.2f}" for z in J["day"]) + " |")
    L += ["", "한계: 보통 뉴스 유사 주제는 실제 주제보다 기사끼리 덜 비슷함 - 천장 (제목) 이 함께 움직여 일부 맞추지만 다 맞춘다는 보장은 없음. 높음 = 주제 반응이 더 큼 (기사 내용과 무관한 말이 더 많음)."]
    open("docs/generalization_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
