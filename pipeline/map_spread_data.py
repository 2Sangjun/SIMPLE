# -*- coding: utf-8 -*-
"""
퍼짐 지도 자료 - 키워드에서 시작한 기사가 얼마나 멀리 · 다양하게 번지고, 댓글이 그 기사를 얼마나 따르나.

두 단계를 같은 질문으로 잰다. 거리 d = 1 - cos (bge-m3).

    키워드 -> 기사   얼마나 멀리  R  = d(기사, o) / 바구니 아무 기사의 d 중앙값      o = 제목에 키워드가 든 기사 본문 평균
                     얼마나 다양  창 안 기사들이 o 에서 떠난 방향 w = x - o 가 서로 얼마나 다른가
                                  = 1 - 무게 둔 쌍 cos 평균 (무게 = |w_i||w_j|, 쌍만 써서 개수에 안 치우침). 0 = 모두 한 방향, 1 = 서로 무관
                                  지도 각도가 그리는 것(떠난 방향)과 같은 것을 원공간에서 잰다 - 12시간 창에서 지도에 보이는 방향 다양과 +0.58~+0.64
    기사 -> 댓글     얼마나 멀리  r  = d(댓글, 자기 기사) / 바구니 아무 댓글의 d(·, 자기 기사) 중앙값   (댓글 하나)
                                  rm = 그 기사 댓글들의 r 평균                                           (기사 하나)
                     얼마나 다양  rv = 한 기사 댓글들이 그 기사에서 떠난 방향 w = e - x_a 가 서로 얼마나 다른가 (댓글 10개 이상)
                                  기사 다양과 같은 식 (1 - 길이 무게 쌍 cos 평균)
    두 "멀리"는 같은 식이다: 부모까지 거리 / 아무 것이 부모까지 떨어진 거리. 0 = 부모 그대로, 1 = 아무 것만큼.
    전에 쓰던 "따름"(같은 키워드 다른 기사보다 자기 기사에 가까운 순위 몫)은 버렸다 - 같은 소식 기사가 몰리면
    댓글과 무관하게 낮아졌다 (쌍둥이 기사 수와 +0.29~+0.64, Sonnet "기사 내용에 반응" 판정은 그렇지 않음).
    반응 멀리는 쌍둥이 수와 -0.18~+0.06, Sonnet 판정과 기사 단위 순위상관 +0.27 (따름 +0.24) - docs/map_spread_method.md

댓글은 무작위 표본이 아니다 - 네이버 인기순(공감) 상위 몇 페이지. 반응 값은 모두 "인기 댓글"의 값이다.

바구니 = 세 주제를 합친 기사 · 댓글. 주제끼리 같은 눈금이 된다.
지도 자리: 반지름 = R, 각도 = (기사 - o) 를 이 주제 기사들이 가장 크게 갈리는 두 축(PCA)에 비춘 방향.
    각도가 맡는 일 = 키워드에서 어느 쪽으로 떠났나 (거리는 반지름이 맡는다). 점검(experiments/direction/direction_check.py):
    같은 쪽으로 떠난 기사 쌍의 95~97% 가 지도에서 45도 안 (UMAP 2D 75~90%, 아무 각 25%).
    다만 2축이 방향 분산의 20~23% 라 같은 쪽의 기사가 다 같은 얘기는 아니다.
댓글은 기사 지도에 놓지 않는다 - 놓아 보면 자기 기사 근처에 떨어지지 않는다(댓글 무게중심의 최근접 기사가
    자기 기사인 비율 0~7%). 그래서 지도에서는 기사 점의 후광으로, 누르면 기사 하나를 가운데 둔 판으로 보인다.

아무 시간 창에서나 다양을 화면이 정확히 잴 수 있게 3시간 칸 합 벡터의 내적표(Gram)를 싣는다:
    댓글 흩어짐 = 1 - |평균|^2 (단위 벡터), |합|^2 = 칸 합 벡터끼리 내적의 합.
    기사 방향 다양은 여기에 칸마다 sum x.o (so) 와 sum |x - o| (sw) 를 더 싣는다:
    |sum w|^2 = |S|^2 - 2 m S.o + m^2,  sum |w|^2 = 2m - 2 sum x.o.
표본 흔들림(다시 뽑기)을 화면이 재도록 기사 쌍의 떠난 방향 cos (uu, int8 ×127, 위 삼각) 와 떠난 길이 (wl) 를 싣는다.

입력 (주제마다): 파이프라인의 map_data.json (기사 h·r·ti·s·u), bge_article.npz · bge_comment.npz
    (없으면 OpenRouter bge-m3 로 만든다), 댓글 json, 본문 json
    REF=cache/ref/v1/scale_bge.json,cache/ref/v1/scale_qwen.json SPLIT_DIR=cache/spread_ref python pipeline/map_spread_data.py
    python pipeline/serve.py      # 보기
"""
import base64
import concurrent.futures as cf
import json, os, random, re, sys, time, zlib
from collections import Counter, defaultdict

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
try: import orcost
except ImportError: from pipeline import orcost

sys.path.insert(0, "pipeline")
import topics
TOPICS = topics.load()                         # cache/topics/{주제}/topic.json (L1). ONLY 가 없으면 바구니 주제 (pool) 만
# 주제 하나씩 굽기 - ONLY=특검 이면 그 주제만 굽고 meta.json 에 더한다. REF=cache/ref/v1/scale_bge.json 이면 bge 렌즈의 분모 · 흩어짐 · 눈금을
# 바구니(세 주제) 대신 기준 말뭉치(ref_scale.py)에서 - 그래야 주제 하나만 구워도 다른 주제와 같은 기준이다. 다른 렌즈는 아직 바구니 (ref 에 그 렌즈 벡터가 없다)
ONLY = [t for t in os.getenv("ONLY", "").split(",") if t]
TOPICS = {k: TOPICS[k] for k in ONLY} if ONLY else {k: v for k, v in TOPICS.items() if v.get("pool")}
# REF 는 쉼표로 여럿 (scale_bge.json,scale_qwen.json) - 렌즈마다 그 렌즈 벡터로 낸 기준. 흩어짐 SA · SC 와 판 눈금은 bge 것
REFS = {r["lens"]: r for r in (json.load(open(p, encoding="utf-8")) for p in os.getenv("REF", "").split(",") if p)}
REF = REFS.get("bge") or next(iter(REFS.values()), None)
if ONLY and not REF: print("주의: ONLY 인데 REF 가 없다 - 바구니가 이 주제뿐이라 다른 주제와 기준이 다르다", flush=True)
OUT = "cache/map_spread.json"
BIN, MIN_PER, NC, TXT = 3, 10, 24, 80          # 칸(시간), 반응 다양 최소 댓글, 펼칠 댓글 수, 댓글 글자
NT, NTR = 6, 30                                # 기사마다 답글 판을 여는 댓글 수 (답글 많은 순), 판에 놓을 답글 수 (이른 순)
MIN_RM = 3                                     # 기사의 반응 멀리를 싣는 최소 댓글 수 (한두 개로는 색이 흔들린다)
rng = np.random.default_rng(0)

# ---------- 명사 (kiwi) - 원문에 붙어 있던 조각은 합친다 (추+경호 -> 추경호) ----------
from kiwipiepy import Kiwi
kiwi = Kiwi()
NOUN = {"NNG", "NNP", "SL", "XSN", "NR"}
STOP = set("속보 종합 단독 기자 뉴스 오늘 사진 포토 영상 보도 오전 오후 이날 지난 관련 때문 정도 우리 생각 사람 이번 진짜 그냥 정말 "
           "이제 지금 이거 저거 그거 나라 하나 다음 누가 뭐가 무슨 이런 저런 그런 기사 댓글 얘기 말씀 국민 대한민국".split())


def nouns(text):
    out, cur, end = [], "", -1
    for t in kiwi.tokenize(text or ""):
        if t.tag == "XSN" and t.form in ("님", "들"): continue
        if t.tag in NOUN and not (t.tag == "XSN" and not cur):
            if cur and t.start == end: cur += t.form
            else:
                if cur: out.append(cur)
                cur = t.form
            end = t.start + t.len
        else:
            if cur: out.append(cur)
            cur, end = "", -1
    if cur: out.append(cur)
    return [w.lower() for w in out if len(w) >= 2 and w not in STOP]


# ---------- 임베딩 (bge-m3) ----------
def embed(texts, bs):
    if os.getenv("EMBED_LOCAL"):                     # 서버 없이 내 컴퓨터에서 (local_embed.py)
        import local_embed; return list(texts), local_embed.embed(texts, 16)
    import requests
    from dotenv import load_dotenv
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")

    def one(batch):
        for k in range(6):
            try:
                r = requests.post("https://openrouter.ai/api/v1/embeddings", headers={"Authorization": f"Bearer {key}"},
                                  json={"model": "baai/bge-m3", "input": batch}, timeout=120)
                if r.status_code == 200:
                    j = r.json(); orcost.log(j, "baai/bge-m3"); d = sorted(j["data"], key=lambda x: x["index"])
                    if len(d) == len(batch): return [x["embedding"] for x in d]
            except requests.RequestException: pass
            time.sleep(min(30, 2 ** k) + random.random())
        return None
    batches = [texts[i:i + bs] for i in range(0, len(texts), bs)]
    with cf.ThreadPoolExecutor(8) as ex: res = list(ex.map(one, batches))
    keys, vecs = [], []
    for b, v in zip(batches, res):
        if v: keys += b; vecs += v
    return keys, np.array(vecs, dtype=np.float32)


def load_emb(d, A, B, C):
    # 없는 기사만 받아 더한다 (D25 10/28 - 댓글 없는 기사도 지도에 놓는다. 있던 캐시에 없는 기사가 조용히 빠지지 않게)
    # 글도 함께 둔다 - 같은 기사의 임베딩 글이 바뀌면 (D26 구절 창) 다시 받는다. texts 가 없는 옛 캐시는 모두 다시
    za = np.load(f"{d}/bge_article.npz", allow_pickle=True) if os.path.exists(f"{d}/bge_article.npz") else None
    have = {u: (t, e) for u, t, e in zip(map(str, za["urls"]), map(str, za["texts"]), za["emb"])} if za is not None and "texts" in za.files else {}
    au = {a["u"] for a in A}; need = [b for b in B if b["url"] in au and have.get(b["url"], ("",))[0] != b["text"]]
    if za is None or ("urls" in za.files and need):
        k, v = embed(list(dict.fromkeys(b["text"] for b in need)), 16); t2v = dict(zip(k, v)); have.update({b["url"]: (b["text"], t2v[b["text"]]) for b in need if b["text"] in t2v})
        np.savez_compressed(f"{d}/bge_article.npz", urls=np.array(list(have), dtype=object), texts=np.array([t for t, _ in have.values()], dtype=object),
                            emb=np.array([e for _, e in have.values()], dtype=np.float32))
    if not os.path.exists(f"{d}/bge_comment.npz"):
        k, v = embed(list(dict.fromkeys(c["text"] for c in C if c["text"])), 64)
        np.savez_compressed(f"{d}/bge_comment.npz", keys=np.array(k, dtype=object), emb=v)
    za = np.load(f"{d}/bge_article.npz", allow_pickle=True); zc = np.load(f"{d}/bge_comment{'_full' if FULL else ''}.npz", allow_pickle=True)
    keys = za["urls"] if "urls" in za.files else za["keys"]; ai = {str(u): i for i, u in enumerate(keys)}
    if not any(a["u"] in ai for a in A):         # 옛 캐시는 "제목\n\n본문" 을 열쇠로 썼다
        t2i = {str(k).split("\n\n")[0]: i for k, i in ai.items()}; ai = {b["url"]: t2i[b["title"]] for b in B if b["title"] in t2i}
    ok = np.array([a["u"] in ai for a in A])
    X = np.zeros((len(A), za["emb"].shape[1]), "float32")
    X[ok] = za["emb"][[ai[a["u"]] for a, k in zip(A, ok) if k]]
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
    EC = zc["emb"].astype("float32"); EC /= np.linalg.norm(EC, axis=1, keepdims=True)
    return X, ok, EC, {str(t): i for i, t in enumerate(zc["keys"])}


def spread(V): return float(((V - V.mean(0)) ** 2).sum(1).mean())


def dirdiv(W):
    """떠난 벡터 W (행) 의 방향 다양 = 1 - 길이 무게 쌍 cos 평균. 0 = 모두 한 방향, 1 = 서로 무관 (기사 다양 · 댓글 다양 공통)"""
    S = W.sum(0); n2 = float((W * W).sum()); L = np.linalg.norm(W, axis=1); den = float(L.sum() ** 2 - (L * L).sum())
    return 1 - (float(S @ S) - n2) / den if den > 1e-12 else float("nan")


def hours(t0, s):
    try: return float((np.datetime64(s[:16]) - t0) / np.timedelta64(1, "h"))
    except Exception: return None


def gram(vecs, bins):
    """칸마다 합 벡터 -> 칸 번호, 칸별 수, 위 삼각 내적표"""
    bb = defaultdict(list)
    for j, b in enumerate(bins): bb[b].append(j)
    keys = sorted(bb); S = np.array([vecs[bb[b]].sum(0) for b in keys], dtype="float64"); G = S @ S.T
    return keys, [len(bb[b]) for b in keys], [round(float(G[i, j]), 3) for i in range(len(keys)) for j in range(i, len(keys))]


# ---------- 읽기 ----------
# 댓글 = 닿는 만큼 전부 받은 것 (pipeline/collect_full.py, 2026-10-14). 예전 인기순 표본은 POPULAR=1 일 때만.
FULL = not os.getenv("POPULAR")


def full_comments(d):
    """full_comments.jsonl -> 예전 댓글 json 과 같은 꼴. 삭제 · 빈 글 뺌, 같은 기사 줄이 여러 번이면(이어 받기) 마지막 것"""
    arts = {}
    for ln in open(f"{d}/full_comments.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if "error" not in r: arts[r["u"]] = r
    return [{"text": c["text"], "article_url": u, "date": c["date"], "likes": c.get("likes", 0), "dislikes": c.get("dislikes", 0),
             "reply_count": c.get("reply_count", 0), "comment_no": str(c["comment_no"]), "src": c.get("src", "")}
            for u, r in arts.items() for c in r["comments"] if c["text"] and not c.get("deleted", False)]


def full_replies(d):
    """full_replies.jsonl -> {(기사 url, 부모 댓글 번호): [답글...]} 삭제 · 빈 글 뺌, 이어 받기로 겹치면 마지막 것"""
    out = {}
    if not os.path.exists(f"{d}/full_replies.jsonl"): return out
    for ln in open(f"{d}/full_replies.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if "error" not in r: out[(r["u"], r["parent"])] = [x for x in r["replies"] if x["text"] and not x.get("deleted", False)]
    return out


def full_bodies(d):
    """bodies.jsonl (crawl_bodies, 본문 전문) -> {url: 본문}. 모음 기사의 키워드 꼭지를 떼는 데 쓴다 (없으면 앞부분만)"""
    p = f"{d}/bodies.jsonl"
    if not os.path.exists(p): return {}
    out = {}
    for ln in open(p, encoding="utf-8"):
        r = json.loads(ln)
        if r.get("body"): out[r["url"]] = r["body"]
    return out


def embed_cached(texts, path, bs=32):
    """글 -> bge 단위 벡터 (path.npz 캐시, 없는 글만 부른다)"""
    have = {}
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); have = {str(k): v for k, v in zip(z["keys"], z["emb"])}
    need = [t for t in dict.fromkeys(texts) if t not in have]
    if need:
        k, v = embed(need, bs); have.update(zip(k, v))
        np.savez_compressed(path, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32))
    V = np.array([have[t] for t in texts], dtype=np.float32) if texts else np.zeros((0, 1024), np.float32)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)


L = {}
for name, cfg in TOPICS.items():
    M = json.load(open(cfg["base"], encoding="utf-8")); A = M["articles"]
    B = json.load(open(cfg["bod"], encoding="utf-8"))
    C = full_comments(cfg["d"]) if FULL else json.load(open(cfg["com"], encoding="utf-8"))
    X, ok, EC, ci = load_emb(cfg["d"], A, B, C)
    t0 = np.datetime64(M["issue"]["t0"])
    # 거르기 - 키워드를 잴 수 없는 기사 (측정 구멍 · 모음 기사 · 무관) 를 뺀다 (pipeline/article_filter.py). FILTER=0 이면 건너뛴다
    fk, FST, PCS = (set(range(len(A))), None, {})
    if os.getenv("FILTER", "1") != "0":
        import article_filter
        Xu = np.where(np.asarray(ok)[:, None], X, 0); Xu = Xu / np.maximum(np.linalg.norm(Xu, axis=1, keepdims=True), 1e-12)
        FB = full_bodies(cfg["d"])
        fk, FST, PCS = article_filter.filter_articles(name, cfg["kws"], A, {b["url"]: b for b in B}, Xu, FB)
    keep = [i for i in range(len(A)) if ok[i] and i in fk]; pos = {A[i]["u"]: k for k, i in enumerate(keep)}
    XA = X[keep]
    # 모음 기사 - 지도 벡터 = 떼어 온 키워드 꼭지 (bge). 댓글은 그 기사 조각 가운데 가장 가까운 것이 키워드 조각일 때만 (나머지 꼭지 이야기는 뺀다)
    pc_ok = {}
    if PCS:
        kre_ = re.compile("|".join(map(re.escape, cfg["kws"])))
        pk = [k for k, i in enumerate(keep) if A[i]["u"] in PCS]
        XA[pk] = embed_cached([PCS[A[keep[k]]["u"]] for k in pk], f"{cfg['d']}/bge_piece.npz")
        for k in pk: A[keep[k]]["pc"] = 1
        segs = {u: article_filter.segments(FB.get(u) or "") for u in PCS}
        allseg = [s for u in PCS for s in segs[u]]; SV = dict(zip(allseg, embed_cached(allseg, f"{cfg['d']}/bge_seg.npz"))) if allseg else {}
        for u in PCS:
            if not segs[u]: continue
            S = np.array([SV[s] for s in segs[u]]); kwseg = np.array([bool(kre_.search(s)) for s in segs[u]])
            pc_ok[u] = (S, kwseg)
    n_pc_drop = 0
    cm = []                                   # (기사 번호, 댓글 임베딩 번호, 시각, 글, 댓글 번호, 네이버 답글 수, 공감)
    for c in C:
        if c["text"] in ci and c["article_url"] in pos:
            if c["article_url"] in pc_ok:
                S, kwseg = pc_ok[c["article_url"]]; e = EC[ci[c["text"]]]
                if not kwseg[int(np.argmax(S @ (e / max(np.linalg.norm(e), 1e-9))))]: n_pc_drop += 1; continue
            cm.append((pos[c["article_url"]], ci[c["text"]], hours(t0, c.get("date") or ""), c["text"], c.get("comment_no"), c.get("reply_count") or 0, c.get("likes") or 0))
    # 답글 - 키워드 -> 기사 -> 댓글 -> 답글. (기사 번호, 부모 댓글 줄 번호, 답글 임베딩 번호, 시각, 글, 공감)
    rp = []
    if FULL:
        par = {(A[keep[c[0]]]["u"], c[4]): k for k, c in enumerate(cm)}
        for (u, pno), xs in full_replies(cfg["d"]).items():
            k = par.get((u, pno))
            if k is None: continue
            for x in xs:
                if x["text"] in ci: rp.append((cm[k][0], k, ci[x["text"]], hours(t0, x.get("date") or ""), x["text"], x.get("likes") or 0))
    kre = re.compile("|".join(map(re.escape, cfg["kws"])))
    tsel = np.array([bool(kre.search(A[i]["ti"])) for i in keep])
    o = XA[tsel].mean(0); o /= np.linalg.norm(o)
    L[name] = dict(M=M, A=[A[i] for i in keep], X=XA, EC=EC, cm=cm, rp=rp, o=o, tsel=tsel, n_title=int(tsel.sum()), t0=t0, fst=FST)
    if FST is not None: FST["piece_comments_dropped"] = n_pc_drop
    print(f"{name}: 기사 {len(keep)}/{len(A)} · 댓글 {len(cm)} · 답글 {len(rp)} · 제목에 키워드 {int(tsel.sum())}"
          + (f" · 꼭지만 쓴 모음 {len(PCS)} (다른 꼭지 댓글 {n_pc_drop} 뺌)" if PCS else ""), flush=True)

PA = np.concatenate([v["X"] for v in L.values()])
NPC = sum(len(v["cm"]) for v in L.values())
R0I = np.random.default_rng(1).integers(0, NPC, 600)          # 반응 멀리의 분모 - 바구니 아무 댓글 (렌즈마다 같은 번호)
OFF = np.cumsum([0] + [len(v["cm"]) for v in L.values()])
NPR = sum(len(v["rp"]) for v in L.values())
R0RI = np.random.default_rng(4).integers(0, max(NPR, 1), 600)  # 답글 멀리의 분모 - 바구니 아무 답글 (렌즈마다 같은 번호)
ROFF = np.cumsum([0] + [len(v["rp"]) for v in L.values()])


def pick_rows(V, idx, col=1, off=OFF):
    """주제마다 댓글 벡터(V[n][1], 답글은 col=2)를 이어 붙인 것의 idx 번째 줄들 - 다 이어 붙이지 않고"""
    out = []
    for i in idx:
        t = int(np.searchsorted(off, i, side="right") - 1); out.append(V[list(L)[t]][col][i - off[t]])
    return np.array(out)


SA = spread(PA); SC = spread(pick_rows({n: (None, v["EC"][[c[1] for c in v["cm"]]]) for n, v in L.items()},
                                      np.random.default_rng(3).integers(0, NPC, 20000)))  # 흩어짐은 표본 2만으로
REF_V = {}
for _lk, _r in REFS.items():
    _z = np.load(_r["files"]["vectors"]); REF_V[_lk] = (_z["articles"].astype(np.float32), _z["R0"], _z["R0R"])
if "bge" in REFS: SA, SC = REFS["bge"]["SA"], REFS["bge"]["SC"]

# ---------- 렌즈 - 글을 벡터로 바꾸는 방법만 다르고 식 · 바구니는 같다 (pipeline/lenses.py) ----------
# 관점(무엇을 보나) 둘: 소재 = 임베딩 전체, 감정 = 임베딩을 V · A · D 로 비춘 부분공간 (감정 사전 회귀, 선형).
# 재는 방법(렌즈)은 관점마다: 소재 bge · qwen · 명사, 감정 bge · qwen. 두 식(멀리 · 다양)은 어디서나 같다.
from lenses import LENSES, lens_noun, lens_qwen, lens_full, vad_models, stance_dirs, STANCE_TARGETS
VEC = {"bge": {n: (v["X"], v["EC"][[c[1] for c in v["cm"]]], v["EC"][[r[2] for r in v["rp"]]].reshape(len(v["rp"]), -1)) for n, v in L.items()}}
for v in L.values(): v.pop("EC")                              # 댓글 · 답글 전체 임베딩은 여기서 놓는다 (메모리)
VEC["qwen"] = lens_qwen(L, TOPICS); print("렌즈 qwen", flush=True)
SKIP = set(t for t in os.getenv("SKIP_LENS", "").split(",") if t)              # 메모리 모자랄 때 버블 화면이 안 쓰는 렌즈를 뺌 (11/05 지방선거 12만 댓글: SKIP_LENS=noun,bge_full,qwen_full)
if "noun" not in SKIP: VEC["noun"] = lens_noun(L, TOPICS, nouns); print("렌즈 noun", flush=True)
for src_k in ("bge", "qwen"):
    if src_k + "_full" not in SKIP: VEC[src_k + "_full"] = lens_full(L, TOPICS, src_k, VEC); print(f"렌즈 {src_k} 전문", flush=True)
# NRC VAD 사전 (cache/lexicon/vad1.zip) 은 비상업 라이선스라 저장소 밖 - 없으면 감정 렌즈 (emo_*) 와 기사 · 댓글 감정 차이만 빼고 계속
VAD_ZIP = "cache/lexicon/vad1.zip"
VAD = vad_models(embed, VAD_ZIP) if os.path.exists(VAD_ZIP) else {}
print("VAD 회귀" if VAD else f"VAD 사전 없음 ({VAD_ZIP}) - 감정 렌즈 뺌", flush=True)
for src_k in (("bge", "qwen") if VAD else ()):
    # 감정 공간 = 바구니(세 주제 기사 + 댓글)로 V · A · D 를 표준화한 3차원. 거리는 아래 d 그대로 (단위 벡터가 아니라 유클리드)
    pr = lambda M: VAD[src_k].predict(np.nan_to_num(M)) if len(M) else np.zeros((0, 3))
    P = {n: tuple(pr(x) for x in VEC[src_k][n]) for n in L}
    allp = np.concatenate([np.concatenate(P[n][:2]) for n in L]); mu, sd = allp.mean(0), allp.std(0)
    VEC["emo_" + src_k] = {n: tuple((x - mu) / sd for x in P[n]) for n in L}       # 답글도 같은 표준화 (바구니는 기사 + 댓글)
# 입장 공간 = 주제마다 그 주제 대상 K 개의 입장 방향으로 비춘 K 차원. 바구니(세 주제 기사 · 댓글)도 같은 방향으로 비춰 표준화하고 분모에 쓴다
BASKET = {}
for src_k in [k[7:] for k in LENSES if k.startswith("stance_")]:        # 입장 렌즈는 지금 꺼져 있다 (lenses.py)
    lk = "stance_" + src_k; VEC[lk] = {}; BASKET[lk] = {}
    allA = np.concatenate([VEC[src_k][n][0] for n in L]); allC = np.concatenate([VEC[src_k][n][1] for n in L])
    for n in L:
        Dm = stance_dirs(src_k, embed, STANCE_TARGETS[n]).T
        pa, pc = np.nan_to_num(allA) @ Dm, np.nan_to_num(allC) @ Dm
        both = np.concatenate([pa, pc]); mu, sd = both.mean(0), both.std(0)
        z = lambda M: (np.nan_to_num(M) @ Dm - mu) / sd
        VEC[lk][n] = (z(VEC[src_k][n][0]), z(VEC[src_k][n][1])); BASKET[lk][n] = ((pa - mu) / sd, (pc - mu) / sd)
    print(f"입장 {src_k}", flush=True)
r3 = lambda x, k=3: None if x is None or not np.isfinite(x) else round(float(x), k)

# 쟁점 - 지도 각도를 이름 있는 범주로 (pipeline/issues.py). bge 떠난 방향을 묶고 qwen 으로 같은 묶음인지 잰다. 이름은 LLM (주제당 1회, 캐시)
from issues import issues as issue_groups, toward
ISS, TOW = {}, {}
for name, v in L.items():
    kw = {k.lower() for k in TOPICS[name]["kws"]} | {k.replace(" ", "").lower() for k in TOPICS[name]["kws"]} | {name.lower()}
    ISS[name] = issue_groups(name, TOPICS[name]["kws"][0], v["A"], VEC["bge"][name][0], VEC["qwen"][name][0], v["tsel"], nouns, kw)
    print(f"쟁점 {name}: k={ISS[name][1]['k']} · bge↔qwen ARI {ISS[name][1]['ari_qwen']} · " + " · ".join(ISS[name][1]["names"]), flush=True)
    # 댓글 · 답글 판 각도 - 글이 지도의 어느 쟁점 이야기인가 (bge, 렌즈와 상관없이 같은 자리). 답글은 댓글 기준으로 표준화
    g_, k_ = ISS[name][0], ISS[name][1]["k"]
    tc = toward(VEC["bge"][name][0], VEC["bge"][name][1], g_, k_, v["tsel"])
    tr_ = toward(VEC["bge"][name][0], VEC["bge"][name][2], g_, k_, v["tsel"], tc[3]) if len(v["rp"]) else None
    TOW[name] = (tc, tr_)
    # 기사 의제 vs 댓글 의제 (11/03, docs/topic_analysis_research.md T2) - 쟁점마다 세 몫. 기사 = 그 쟁점 기사 수, 달림 = 그 쟁점 기사에 달린 댓글 수
    #   (반응량 - Koltsova & Nagornyy 2019 의 현저성), 이야기 = 내용으로 그 쟁점 이야기인 댓글 (toward 확신 0.3+, D14 - Papadouka 2016 의 같은 토픽 공간).
    #   엇갈림 = 기사 몫과의 총변동거리 ½Σ|p − q| (0 = 같은 의제, 1 = 겹침 없음). 무료
    ca_ = np.array([c[0] for c in v["cm"]], int); cg_ = g_[ca_] if len(ca_) else np.zeros(0, int); ok_ = (tc[0] >= 0) & (tc[1] >= 0.3)
    sh_ = lambda x: (np.bincount(x, minlength=k_)[:k_] / max(len(x), 1))
    pa_, pt_, pk_ = sh_(g_), sh_(cg_), sh_(tc[0][ok_])
    ISS[name][1]["agenda"] = {"art": [round(float(x), 3) for x in pa_], "att": [round(float(x), 3) for x in pt_], "talk": [round(float(x), 3) for x in pk_],
                              "tv_att": round(float(0.5 * np.abs(pa_ - pt_).sum()), 3), "tv_talk": round(float(0.5 * np.abs(pa_ - pk_).sum()), 3),
                              "n_art": int(len(g_)), "n_cm": int(len(ca_)), "n_talk": int(ok_.sum())}
    print(f"  의제: 기사 vs 댓글 달림 {ISS[name][1]['agenda']['tv_att']} · 기사 vs 댓글 이야기 {ISS[name][1]['agenda']['tv_talk']}", flush=True)
    print(f"  댓글 쟁점: 자기 기사 쟁점 {np.mean(tc[0] == g_[[c[0] for c in v['cm']]]):.2f} · 확신 0.3 넘음 {np.mean(tc[1] >= 0.3):.2f}", flush=True)

# 프레임 - 기사 · 댓글이 "어떤 틀로" 말하나 (docs/history/frame_axis_design.md, experiments/frames/frames.py).
# LLM 이 표본(댓글 3,190 · 기사 626)에 붙인 프레임으로 "bge 임베딩 -> 프레임" 로지스틱 회귀를 배워 전부에 적용. 글 하나의 프레임은 흔들리므로
# (LLM 스스로도 다시 물으면 0.68, 분류기 vs LLM 댓글 0.60 · 기사 0.76) 화면은 **몫**(확률 평균)만 쓴다 - 주제 몫이 LLM 과 2 ~ 3.5%p, 50개 묶음 2 ~ 4%p.
FR = None
if os.path.exists("cache/frames/clf.pkl"):
    import pickle
    FR = pickle.load(open("cache/frames/clf.pkl", "rb"))
    # 화면은 MFC (Card 외 2015) 범주로 되묶는다 - 라벨 · 분류기는 11 (MFC 의 하위 구분) 그대로, 확률을 더할 뿐.
    # 진영 공격 · 판세 · 불신(MFC 에 없음)은 Political. 되묶어도 '기사 -> 댓글' 결론은 같다 (experiments/frames/mfc_collapse.log). FRAMES=ours 면 11 그대로.
    MFC = [("기타 · 틀 없음", "MFC Other — 특정 관점 없이 조롱 · 감탄 · 잡담", [0]),
           ("경제", "MFC Economic + Capacity — 돈 · 세금 · 비용", [1]),
           ("법 · 범죄", "MFC Legality + Crime — 법 위반 · 재판 · 수사 · 형량 · 절차", [2]),
           ("정치", "MFC Political — 진영 공격 · 응원, 판세 · 전략, 조작 의심", [3, 10, 9]),
           ("도덕 · 공정", "MFC Morality + Fairness — 옳고 그름 · 정의 · 위선", [4]),
           ("건강 · 안전", "MFC Health & safety + Quality of life — 생명 · 안전 · 복지", [5]),
           ("문화 정체성", "MFC Cultural identity — 지역 · 세대 · 집단 규정", [6]),
           ("여론", "MFC Public opinion — 민심 · 투표율 · 사람들 반응", [7]),
           ("정책 처방", "MFC Policy prescription — 해법 · 제도 제안", [8])]
    FMFC = os.getenv("FRAMES", "mfc") != "ours"
    FG = np.zeros((len(FR["frames"]), len(MFC)))
    for j, (_, _, src) in enumerate(MFC): FG[src, j] = 1
    FNAMES = [m[0] for m in MFC] if FMFC else [f[1] for f in FR["frames"]]
    FDESC = [m[1] for m in MFC] if FMFC else [f[2] for f in FR["frames"]]
    def fr_proba(m, X):
        P = np.zeros((len(X), len(FR["frames"]))); P[:, m.classes_] = m.predict_proba(np.nan_to_num(X)); return P @ FG if FMFC else P

# 주제마다 렌즈와 상관없는 것 - 댓글 묶음 · 펼칠 댓글 고르기 · 댓글 줄
for name, v in L.items():
    cm = v["cm"]; by = defaultdict(list)
    for k, c in enumerate(cm): by[c[0]].append(k)
    v["by"] = by
    # 답글 - 부모 댓글마다 (이른 순). 답글 판 = 기사마다 답글이 가장 많은 댓글 NT 개, 펼칠 댓글에 늘 넣는다 (나머지는 무작위)
    rby = defaultdict(list)
    for j, r in enumerate(v["rp"]): rby[r[1]].append(j)
    for k in rby: rby[k].sort(key=lambda j: (v["rp"][j][3] is None, v["rp"][j][3] or 0))
    v["thr"] = {}; v["pick"] = {}; v["rby"] = rby
    rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")))      # 주제마다 씨앗 - 함께 굽든 하나만 굽든 같은 댓글을 펼친다
    for i in range(len(v["A"])):
        if not by.get(i): continue
        top = sorted((k for k in by[i] if k in rby), key=lambda k: -len(rby[k]))[:NT]
        v["thr"][i] = [(k, rby[k][:NTR]) for k in top]
        first = [by[i].index(k) for k in top]; rest = [j for j in range(len(by[i])) if j not in set(first)]
        v["pick"][i] = np.array(first + list(rng.choice(rest, min(NC - len(first), len(rest)), replace=False)), int) if rest else np.array(first, int)
    v["rows"] = sorted((c[2], k) for k, c in enumerate(cm) if c[2] is not None and c[2] >= 0)
    v["rrows"] = sorted((r[3], j) for j, r in enumerate(v["rp"]) if r[3] is not None and r[3] >= 0)
    if FR is not None:     # 기사마다 프레임 확률, 댓글 줄(시각 순)마다 프레임 확률 (0 ~ 255, base64)
        v["fa"] = fr_proba(FR["models"]["a_bge"], VEC["bge"][name][0])
        PC = fr_proba(FR["models"]["c_bge"], VEC["bge"][name][1][[k for _, k in v["rows"]]])
        v["fc"] = base64.b64encode(np.clip(np.round(PC * 255), 0, 255).astype(np.uint8).tobytes()).decode()


def gram_w(W, bins):
    """떠난 벡터 W 의 칸마다 합 -> 칸 번호, 칸별 수, 위 삼각 내적표, 칸별 Σ|w|², Σ|w| (아무 창의 방향 다양을 정확히)"""
    keys, cnt, g = gram(W, bins)
    sq, sl = defaultdict(float), defaultdict(float)
    for b, w in zip(bins, W): x = float(w @ w); sq[b] += x; sl[b] += x ** 0.5
    return keys, cnt, g, [round(sq[b], 4) for b in keys], [round(sl[b], 4) for b in keys]


def measure(v, X, CE, PA, R0, vad=None, emo=False, axes="pca", RP=None, R0R=None):
    """한 렌즈 · 한 주제 - 기사마다 값, 기사 칸 표, 댓글 줄 순 반응 멀리 · 감정 차이. 렌즈가 못 본 글(NaN)은 빼고 잰다
    거리 d(a, b) = |a - b|² / 2 - 단위 벡터면 1 - cos 와 같고, 감정 공간(표준화 V · A · D)에서는 유클리드 제곱의 절반.
    각도: axes="va" 감정 = 떠난 방향의 (V, A) - 정서가 오른쪽 · 각성 위 (러셀의 원형 모형), "pca" = 떠난 방향 PCA 앞 두 축 (소재 · 입장).
    입장 공간은 댓글 판 각도도 지도와 같은 두 축이다 (그 축의 이름 = 대상 지지 · 반대).
    감정 차이 = 댓글 VAD - 자기 기사 본문 VAD (V · A · D).
    답글 (RP = 답글 벡터, R0R = 바구니 아무 답글 600개) - 한 단계 더, 같은 식:
      답글 멀리 rr = d(답글, 부모 댓글) / 아무 답글이 그 부모에서 떨어진 거리의 중앙값
      기사 귀환 rd = 반응 멀리(답글) - 반응 멀리(부모) = (d(답글, 기사) - d(부모, 기사)) / 아무 댓글이 그 기사에서 떨어진 거리
                     음수 = 답글이 대화를 기사 쪽으로 되돌림, 양수 = 더 멀리 끌고 감
      답글 판 = 부모 댓글을 가운데 둔 판. 거리 = rr, 기사는 늘 왼쪽 (gr = 기사가 부모에서 떨어진 거리, 같은 눈금).
                각도 = 왼쪽에서 벌어진 각이 "이 답글보다 더 기사 쪽으로 기운 아무 답글의 몫" - 왼쪽 = 아무 답글보다 기사 쪽, 오른쪽 = 반대 (thread)"""
    A, cm, by = v["A"], v["cm"], v["by"]; n = len(A)
    okA = np.isfinite(X[:, 0]); okC = np.isfinite(CE[:, 0]); Xz = np.nan_to_num(X)
    d = (lambda P, q: 0.5 * ((P - q) ** 2).sum(-1)) if emo else (lambda P, q: 1 - P @ q)
    # 키워드 -> 기사: 반지름(R)과 각도(th)
    o = X[v["tsel"] & okA].mean(0)
    if not emo: o /= np.linalg.norm(o)
    R = d(X, o) / float(np.median(d(PA[np.isfinite(PA[:, 0])], o)))
    U = X[okA] - o; P = np.full((n, 2), np.nan)
    if axes == "va": P[okA] = U[:, :2]
    else:
        _, _, Vt = np.linalg.svd(U - U.mean(0), full_matrices=False); P[okA] = U @ Vt[:2].T
    th = np.arctan2(P[:, 1], P[:, 0])
    # 기사 -> 댓글: 댓글마다 반응 멀리 r = d(댓글, 자기 기사) / 바구니 아무 댓글 600개가 그 기사에서 떨어진 거리의 중앙값
    own = np.array([c[0] for c in cm]); R0 = R0[np.isfinite(R0[:, 0])]     # 렌즈가 못 본 댓글은 분모에서도 뺀다
    base = np.array([np.median(d(R0, Xz[i])) for i in range(n)]) if emo else np.median(1 - R0 @ Xz.T, axis=0)
    f = (0.5 * ((CE - X[own]) ** 2).sum(1) if emo else 1 - (CE * X[own]).sum(1)) / base[own]
    # 기사 칸 빼기 (D23) - 댓글을 키워드에 바로: Rc = d(댓글, 키워드 중심) / 기준 댓글들이 같은 중심에서 떨어진 거리의 중앙값. 1 = 아무 댓글 (기사 R 과 같은 짜임)
    RK = d(np.nan_to_num(CE), o) / float(np.median(d(R0, o)))
    arts = []
    for i in range(n):
        ks = [k for k in by.get(i, []) if okC[k]] if okA[i] else []
        rec = {"R": r3(R[i]), "th": r3(th[i])}
        if ks:
            if len(ks) >= MIN_RM: rec["rm"] = r3(f[ks].mean()); rec["rk"] = r3(float(np.median(RK[ks])))     # rk = 그 기사 댓글이 키워드에서 떨어진 거리 중앙값 (D23 Rc, 별자리 지도의 댓글 ○)
            if len(ks) >= MIN_PER: rec["rv"] = r3(dirdiv(CE[ks] - X[i]))
            hh = [cm[k][2] for k in ks]
            j_ok = [j for j, x in enumerate(hh) if x is not None and x >= 0]
            if j_ok:
                kk = [ks[j] for j in j_ok]; bins = [int(hh[j] // BIN) for j in j_ok]
                keys, cnt, g, sq, sl = gram_w(CE[kk] - X[i], bins)       # 칸마다 [칸, 수, Σ|w|², Σ|w|], w = e - x_a
                rec["cb"] = [[b, m, q, l] for b, m, q, l in zip(keys, cnt, sq, sl)]; rec["cg"] = g
        # 펼칠 댓글 - 기사 하나를 가운데 둔 판. 거리 = r. 각도: 소재 = 그 기사 댓글끼리 PCA (평균 방향 = 0), 감정 = (V, A). 고르는 댓글은 렌즈마다 같다
        if i in v["pick"]:
            allk = by[i]; ang = np.full(len(allk), np.nan)
            ok = [j for j, k in enumerate(allk) if okC[k]] if okA[i] else []
            if emo and ok:
                Uc = CE[[allk[j] for j in ok]] - X[i]; Q = Uc[:, :2] if axes == "va" else Uc @ Vt[:2].T; ang[ok] = np.arctan2(Q[:, 1], Q[:, 0])
            elif len(ok) >= 3:
                Uc = CE[[allk[j] for j in ok]] - X[i]
                # 댓글끼리의 차이로 - 그 기사 댓글 평균에서 벗어난 쪽 (PCA 앞 두 축). 평균을 빼지 않으면 모든 댓글이 공통 방향(댓글다움) 한쪽에 몰린다 (17차)
                Uc = Uc - Uc.mean(0); _, _, W = np.linalg.svd(Uc, full_matrices=False); Q = Uc @ W[:2].T
                ang[ok] = np.arctan2(Q[:, 1], Q[:, 0])
            elif ok: ang[ok] = np.linspace(0, 2 * np.pi, len(ok), endpoint=False)
            rec["cr"] = [r3(f[allk[j]]) for j in v["pick"][i]]
            rec["ca"] = [r3((ang[j] + np.pi) % (2 * np.pi) - np.pi, 2) for j in v["pick"][i]]
            rec["ck"] = [r3(RK[allk[j]]) if okC[allk[j]] else None for j in v["pick"][i]]
            # 판 색 = 한 단계 아래 - 그 댓글의 답글들이 댓글에서 떨어진 거리(답글 거리) 평균, 답글이 없으면 None (지도의 색 = 그 기사 댓글 거리와 같은 규칙)
            if RP is not None:
                R0f = R0R[np.isfinite(R0R[:, 0])]; cq = []
                for j in v["pick"][i]:
                    k = allk[j]; js = v["rby"].get(k, [])
                    e = CE[k]; rv = RP[js] if js else np.zeros((0, CE.shape[1]))
                    rv = rv[np.isfinite(rv[:, 0])] if len(rv) else rv
                    if not len(rv) or not np.isfinite(e[0]): cq.append(None); continue
                    cq.append(r3(float(np.mean(d(rv, e))) / float(np.median(d(R0f, e)))))
                rec["cq"] = cq
        if RP is not None and i in v["thr"]:
            rec["tr"] = [thread(X[i], CE[k], RP[js], R0R, d, base[i], emo) for k, js in v["thr"][i]]
        arts.append(rec)
    # 기사 칸 표 (아무 창의 기사 다양) - 떠난 벡터 w = x - o 의 칸 합 내적표 · Σ|w|² · Σ|w|
    span = float(v["M"]["issue"]["span_h"]); NB = int(span // BIN) + 1
    ia = [i for i in range(n) if okA[i]]; bins = [min(NB - 1, int(A[i]["h"] // BIN)) for i in ia]
    keys, cnt_k, g_k, sq_k, sl_k = gram_w(X[ia] - o, bins)
    pos = {b: j for j, b in enumerate(keys)}; Gm = np.zeros((NB, NB)); cnt = np.zeros(NB, int); sq = np.zeros(NB); sw = np.zeros(NB)
    t = 0
    for p_ in range(len(keys)):
        for q_ in range(p_, len(keys)): Gm[keys[p_], keys[q_]] = g_k[t]; t += 1
    for b, j in pos.items(): cnt[b] = cnt_k[j]; sq[b] = sq_k[j]; sw[b] = sl_k[j]
    # 다시 뽑기 재료 - 소재: 기사 쌍 떠난 방향 cos (위 삼각, 대각 뺌, int8 ×127) · 떠난 길이, 감정: 떠난 벡터 3개를 그대로 (화면이 cos 를 잰다)
    Wd = np.where(okA[:, None], Xz - o, 0); wl = np.linalg.norm(Wd, axis=1)
    ag = {"cnt": cnt.tolist(), "g": [round(float(Gm[i, j]), 3) for i in range(NB) for j in range(i, NB)],
          "sq": [round(float(x), 4) for x in sq], "sw": [round(float(x), 4) for x in sw], "wl": [round(float(x), 4) for x in wl]}
    if emo:
        ag["wd"] = [r3(x) for x in Wd.ravel()]; ag["dim"] = int(X.shape[1])
        if axes == "pca": ag["ax"] = [[r3(x) for x in Vt[0]], [r3(x) for x in Vt[1]]]       # 지도 두 축 = 대상 방향의 무게
    else:
        Ud = Wd / np.maximum(wl, 1e-9)[:, None]
        ag["uu"] = base64.b64encode(np.clip(np.round((Ud @ Ud.T)[np.triu_indices(n, 1)] * 127), -127, 127).astype(np.int8).tobytes()).decode()
    dv = None
    if vad is not None:
        Pa = vad.predict(Xz); Pc = vad.predict(np.nan_to_num(CE)); D3 = Pc - Pa[own]
        dv = [None if not (okC[k] and okA[own[k]]) else [r3(x) for x in D3[k]] for _, k in v["rows"]]
    rr = None
    if RP is not None and len(v["rp"]):
        rp = v["rp"]; par = np.array([r[1] for r in rp]); ra = np.array([r[0] for r in rp])
        okR = np.isfinite(RP[:, 0]) & okC[par] & okA[ra]; R0R = R0R[np.isfinite(R0R[:, 0])]
        P_ = np.nan_to_num(CE[par]); bp = np.array([np.median(d(R0R, e)) for e in P_]) if emo else np.median(1 - R0R @ P_.T, axis=0)
        Rz = np.nan_to_num(RP)
        rrep = (0.5 * ((Rz - P_) ** 2).sum(1) if emo else 1 - (Rz * P_).sum(1)) / bp
        xa = Xz[ra]; dpa = 0.5 * ((P_ - xa) ** 2).sum(1) if emo else 1 - (P_ * xa).sum(1); dra = 0.5 * ((Rz - xa) ** 2).sum(1) if emo else 1 - (Rz * xa).sum(1)
        rdel = (dra - dpa) / base[ra]
        rr = [[r3(rrep[j]), r3(rdel[j])] if okR[j] else [None, None] for _, j in v["rrows"]]
    return arts, ag, [r3(f[k]) for _, k in v["rows"]], R, f, dv, rr


def thread(x, e, RV, R0R, d, base_a, emo):
    """답글 판 하나 - [답글 멀리들, 각도들, 기사 귀환들, 기사 거리 gr]. 렌즈가 못 본 답글은 None"""
    ok = np.isfinite(RV[:, 0]) & np.isfinite(e[0]) & np.isfinite(x[0]); n = len(RV)
    if not ok.any(): return [[None] * n, [None] * n, [None] * n, None]
    R0R = R0R[np.isfinite(R0R[:, 0])]; bp = float(np.median(d(R0R, e)))
    rv = RV[ok]; rrep = d(rv, e) / bp; rdel = (d(rv, x) - d(e[None], x)[0]) / base_a
    # 각도 - 높은 차원에서는 부모를 떠난 아무 글이나 기사 쪽으로 60도쯤 기운다. 그래서 아무 답글과 견준다:
    # 왼쪽에서 벌어진 각 = π × (이 답글보다 더 기사 쪽으로 기운 아무 답글의 몫). 왼쪽 = 아무 답글보다 기사 쪽, 위 · 아래 = 아무 답글만큼, 오른쪽 = 기사 반대쪽
    # 위 · 아래 = 기사 방향에 직교하는 답글들의 가장 큰 갈림 방향의 부호
    U = rv - e; a1 = x - e; a1 = a1 / max(np.linalg.norm(a1), 1e-12)
    cosr = lambda M: (M @ a1) / np.maximum(np.linalg.norm(M, axis=1), 1e-12)
    cb = np.sort(cosr(R0R - e)); F = np.searchsorted(cb, cosr(U)) / len(cb)
    q1 = U @ a1; Uo = U - q1[:, None] * a1[None]
    if len(Uo) >= 2:
        _, _, W = np.linalg.svd(Uo - Uo.mean(0), full_matrices=False); a2 = W[0]
    else: a2 = Uo[0] / max(np.linalg.norm(Uo[0]), 1e-12)
    sg = np.where(Uo @ a2 >= 0, 1, -1)
    ang = np.pi - sg * np.pi * (1 - F)
    out = [[None] * n for _ in range(3)]; idx = np.where(ok)[0]
    for t, j in enumerate(idx): out[0][j] = r3(rrep[t]); out[1][j] = r3(ang[t], 2); out[2][j] = r3(rdel[t])
    return out + [r3(float(d(x[None], e)[0]) / bp)]


# ---------- 렌즈마다 · 주제마다 ----------
lens_out = {k: {} for k in LENSES if k in VEC}
for lk in lens_out:
    V = VEC[lk]; PAk = R0k = None
    if lk not in BASKET: PAk = np.concatenate([V[n][0] for n in L]); R0k = pick_rows(V, R0I)
    R0Rk = pick_rows(V, R0RI, 2, ROFF) if NPR and all(len(V[n]) > 2 for n in L) else None
    if lk in REF_V: PAk, R0k, R0Rk = REF_V[lk][0], REF_V[lk][1], (REF_V[lk][2] if R0Rk is not None else None)      # 기준 말뭉치
    emo = lk.startswith(("emo_", "stance_")); vk = lk
    for name, v in L.items():
        # 감정 · 입장 관점의 줄 감정 차이는 원문 렌즈와 같아 다시 싣지 않는다 (화면이 이어 쓴다). 입장의 바구니는 주제 대상 방향으로 비춘 것
        PAn, R0n = (BASKET[lk][name][0], BASKET[lk][name][1][R0I]) if lk in BASKET else (PAk, R0k)
        lens_out[lk][name] = measure(v, V[name][0], V[name][1], PAn, R0n, None if emo else VAD.get(vk), emo,
                                     "va" if lk.startswith("emo_") else "pca",
                                     V[name][2] if R0Rk is not None else None, R0Rk)
    print(f"렌즈 {lk} 값", flush=True)

FCODE = {"same": "s", "sync": "c", "near": "n", "spammer": "p", "ad": "a", "ad?": "q"}      # 광고 · 반복 댓글 표시 (pipeline/comment_flags.py) - 지우지 않고 표시만
for name, v in L.items():
    A, cm, by = v["A"], v["cm"], v["by"]
    arts0, ag0, r0, R, f, dv0, rr0 = lens_out["bge"][name]
    _fp = f"cache/flags/{name}.json"
    FLG = {k: "".join(FCODE[x] for x in fs) for k, fs in json.load(open(_fp, encoding="utf-8"))["flags"].items()} if os.path.exists(_fp) else None
    fl_iss = defaultdict(lambda: [0, 0])                                          # 쟁점마다 [표시된 댓글, 댓글]
    # 광고 · 반복 처리 통계 (10/29 피드백 "처리 통계를 화면에서") - 이 지도에 실린 댓글 기준, 종류마다 수 · 예
    fstat = None
    if FLG is not None:
        fk = Counter(); fex = defaultdict(list)
        for k_, c_ in enumerate(cm):
            code = FLG.get(str(c_[4]))
            if not code: continue
            for ch in set(code): fk[ch] += 1; fex[ch].append((c_[6], c_[3]))
        fstat = {"n": len(cm), "flagged": sum(1 for c_ in cm if FLG.get(str(c_[4]))), "by": dict(fk),
                 "ex": {ch: [" ".join(t.split())[:120] for _, t in sorted(xs, key=lambda x: -x[0])[:3]] for ch, xs in fex.items()},
                 "src": json.load(open(_fp, encoding="utf-8")).get("stats")}
    arts = []
    for i, a in enumerate(A):
        ks = by.get(i, []); hh = [cm[k][2] for k in ks]
        rec = {"h": a["h"], "R": arts0[i]["R"], "th": arts0[i]["th"], "ti": a["ti"], "s": a.get("s"), "u": a["u"],
               "rc": a.get("r"), "nc": len(ks), "tn": list(dict.fromkeys(nouns(a["ti"]))),
               "g": int(ISS[name][0][i]), "gl": r3(ISS[name][2][i]),                     # 쟁점 번호 (둘레 차례) · 부채꼴 안 기울기 순위 0 ~ 1
               "gt": int(ISS[name][1]["leaf_of"][i]) if "leaf_of" in ISS[name][1] else None,       # 쟁점 트리의 잎 노드 번호 (issues.tree.nodes)
               "gs": ISS[name][1]["sim_of"][i] if "sim_of" in ISS[name][1] else None,               # 쟁점 가운데마다 cos (별자리 지도 각도, D32)
               "rk": arts0[i].get("rk"),                                                          # 댓글이 키워드에서 떨어진 거리 중앙값 (D23)
               "ev": int(ISS[name][1]["unit_of"][i]) if "unit_of" in ISS[name][1] else None,       # 사건 번호 (issue_tree.event_units)
               "va": [r3(x, 2) for x in VEC["emo_bge"][name][0][i][:2]] if "emo_bge" in VEC else None}                  # 기사 본문 정서가 · 각성 (bge 회귀, 바구니 표준화)
        if FR is not None: rec["fa"] = [round(float(x), 2) for x in v["fa"][i]]           # 기사 프레임 확률
        if a.get("pc"): rec["pc"] = 1                                                     # 모음 기사 - 키워드 꼭지만 잰 것 (article_filter)
        # 댓글이 기사 쟁점에 머물렀나 - 확신 있는 댓글(1위 - 2위 쟁점 점수 0.3 이상)만 [같은 쟁점, 둘레 이웃 쟁점, 먼 쟁점] 수
        # (기사 프레임 유지 · 일부 바꿈 · 완전히 바꿈 - Guida 외 2025 "Retain or Reframe?" 의 셋을 쟁점으로 옮김)
        tcg, tcm = TOW[name][0][0], TOW[name][0][1]; kq = ISS[name][1]["k"]
        cg = [int(tcg[k]) for k in ks if tcg[k] >= 0 and tcm[k] >= 0.3]
        if cg:
            dd = [min((c - rec["g"]) % kq, (rec["g"] - c) % kq) for c in cg]
            rec["cs"] = [sum(x == 0 for x in dd), sum(x == 1 for x in dd), sum(x >= 2 for x in dd)]
        if len(ks) >= MIN_RM and "emo_bge" in VEC:                                        # 댓글 정서가 · 각성 평균 (같은 표준화 - 기사 값과 같은 눈금)
            rec["cva"] = [r3(x, 2) for x in VEC["emo_bge"][name][1][ks].mean(0)[:2]]
        for key in ("rm", "rv", "cb", "cg", "cq"):
            if key in arts0[i]: rec[key] = arts0[i][key]
        if i in v["pick"]:
            # [r, 각도, 시각, 글, 네이버 답글 수, 답글 판 번호 (없으면 -1), 쟁점, 기울기, 확신, 표시 (s 같은 글 · n 거의 같은 글 · p 도배 작성자 · a 광고 · q 광고 의심)]
            tk = {k: q for q, (k, _) in enumerate(v["thr"].get(i, []))}; tc = TOW[name][0]
            rec["ck"] = arts0[i].get("ck")                                                # 판 댓글마다 Rc (기사 칸 빼기)
            rec["c"] = [[arts0[i]["cr"][t], arts0[i]["ca"][t], None if hh[j] is None else round(hh[j], 1), " ".join(cm[ks[j]][3].split())[:TXT],
                         cm[ks[j]][5], tk.get(ks[j], -1), int(tc[0][ks[j]]), r3(tc[2][ks[j]], 2), r3(tc[1][ks[j]], 2), (FLG or {}).get(str(cm[ks[j]][4]), "")]
                        for t, j in enumerate(v["pick"][i])]
        if FLG is not None and ks:
            nf = sum(1 for k in ks if FLG.get(str(cm[k][4]))); fl_iss[rec["g"]][0] += nf; fl_iss[rec["g"]][1] += len(ks)
            if nf: rec["fl"] = nf                                                     # 이 기사 댓글 가운데 표시된 수
        if v["thr"].get(i):
            # 답글 판 - 답글마다 [시각, 글, 공감, 쟁점, 기울기, 확신], 값(tr)은 렌즈마다
            tq = TOW[name][1]
            rec["t"] = [[[None if v["rp"][j][3] is None else round(v["rp"][j][3], 1), " ".join(v["rp"][j][4].split())[:TXT], v["rp"][j][5],
                          int(tq[0][j]), r3(tq[2][j], 2), r3(tq[1][j], 2)] for j in js] for _, js in v["thr"][i]]
            rec["tr"] = arts0[i].get("tr")
        arts.append(rec)
    span = float(v["M"]["issue"]["span_h"]); NB = int(span // BIN) + 1
    # 댓글 줄 - 시각 순 [시각, r, 기사 번호, 말 번호...] (창의 반응 멀리, 떠오른 댓글 말)
    rows = v["rows"]
    toks = {k: sorted(set(nouns(cm[k][3]))) for _, k in rows}
    cnt_w = Counter(w for t in toks.values() for w in t); vocab = sorted(w for w, m in cnt_w.items() if m >= 3); vi = {w: j for j, w in enumerate(vocab)}
    # 다른 렌즈 - 기사마다 [R, th, rm, rv, cb, cg, cr, ca], 기사 칸 표, 댓글 줄 순 r (· 감정 차이)
    lens = {}
    for lk in lens_out:
        if lk == "bge": continue
        la, lag, lr, _, _, ldv, lrr = lens_out[lk][name]
        lens[lk] = {"a": [[x.get("R"), x.get("th"), x.get("rm"), x.get("rv"), x.get("cb"), x.get("cg"), x.get("cr"), x.get("ca"), x.get("tr"), x.get("cq"), x.get("ck")] for x in la],
                    "ag": lag, "r": lr, "vad": ldv, "rp": lrr}
        if lk.startswith("stance_"): lens[lk]["targets"] = STANCE_TARGETS[name]
    # 쟁점마다 대표 댓글 (10/26) - 가운데(c) = 그 쟁점 댓글 임베딩 평균에 가장 가까운 3 · 공감(l) = 공감 가장 많은 1 · 멀리(f) = 자기 기사에서 가장 멀리 간 (r 최대) 1.
    #   광고 · 반복 표시 댓글과 15자 밑은 뺀다. 같은 글은 한 번. [종류, 글, 공감, r, 기사 번호]
    rk = {k: r for (_, k), r in zip(v["rows"], r0)}
    gi = np.array([int(ISS[name][0][c[0]]) for c in cm]); EU = np.nan_to_num(VEC["bge"][name][1]); EU = EU / np.maximum(np.linalg.norm(EU, axis=1, keepdims=True), 1e-9)
    def fight(S, U, top=4):
        a_ = Counter(w for k in U for w in set(toks.get(k, ()))); s_ = Counter(w for k in S for w in set(toks.get(k, ()))); A_ = sum(a_.values()) or 1
        n1 = sum(s_.values()) or 1; r_ = Counter(); n2 = 0
        for w, m in a_.items(): r_[w] = m - s_.get(w, 0); n2 += r_[w]
        n2 = n2 or 1; a0 = A_; out = []          # 정보 사전 = 쟁점 전체 세기 그대로 (Monroe 2008 의 informative Dirichlet prior - 손 값 없음)
        for w, m in s_.items():
            if m < 3 or w in KWN: continue
            aw = a_[w]; o = r_[w]
            d = np.log((m + aw) / (n1 + a0 - m - aw)) - np.log((o + aw) / (n2 + a0 - o - aw)); var = 1 / (m + aw) + 1 / (o + aw)
            out.append((d / np.sqrt(var), w))
        return [w for z, w in sorted(out, reverse=True)[:top] if z > 1.96]
    KWN = {w.lower() for kw in v["M"]["issue"]["keyword"].split() for w in nouns(kw)} | {v["M"]["issue"]["keyword"].lower()}
    rep, axis = [], []
    # 가지 단위 (10/29 2차) - 잎 쟁점 다음에 트리의 가운데 노드(뿌리 · 잎 아님)마다 같은 것을: 그 아래 잎 쟁점 댓글을 모아서
    TR = ISS[name][1].get("tree"); groups = [[c_] for c_ in range(ISS[name][1]["k"])]; gnodes = []
    if TR:
        N_ = TR["nodes"]; leaf_ix = {nid: i for i, nid in enumerate(TR["top"])}
        def under(nid): return [leaf_ix[nid]] if nid in leaf_ix else [c for kk in (N_[nid].get("kids") or []) for c in under(kk)]
        for nd in N_:
            if nd["parent"] is not None and nd.get("kids"): gnodes.append(nd["id"]); groups.append(under(nd["id"]))
    rowi = {k: i for i, (_, k) in enumerate(v["rows"])}; rrowi = {j: i for i, (_, j) in enumerate(v["rrows"])}
    ER = np.nan_to_num(VEC["bge"][name][2]); ER = ER / np.maximum(np.linalg.norm(ER, axis=1, keepdims=True), 1e-9) if len(ER) else ER
    gr_ = np.array([int(ISS[name][0][r_[0]]) for r_ in v["rp"]]) if len(v["rp"]) else np.zeros(0, int)
    for c_, grp in enumerate(groups):
        gmask = np.isin(gi, grp)
        ks = [int(k) for k in np.where(gmask)[0] if len(cm[k][3]) >= 15 and not (FLG or {}).get(str(cm[k][4]))]
        got, seen, gk = [], set(), []
        def add(k, why):
            if cm[k][3] in seen: return False
            seen.add(cm[k][3]); got.append([why, cm[k][3][:300], int(cm[k][6]), r3(rk.get(k), 2), int(cm[k][0])]); gk.append(k); return True
        ax = None
        if ks:
            ctr = EU[ks].mean(0); ctr /= max(np.linalg.norm(ctr), 1e-9)
            for k in sorted(ks, key=lambda k: -float(EU[k] @ ctr)):
                if sum(x[0] == "c" for x in got) >= 3: break
                add(k, "c")
            next((k for k in sorted(ks, key=lambda k: -cm[k][6]) if add(k, "l")), None)
            next((k for k in sorted([k for k in ks if rk.get(k) is not None], key=lambda k: -rk[k]) if add(k, "f")), None)
            # 양 끝 (10/29) - 이 쟁점 댓글이 가장 크게 갈리는 축(첫 주성분)의 두 끝 p · n. 모든 쌍 중 가장 먼 짝은 짧은 말 · 엉뚱한 글에 끌려 축을 쓴다
            if len(ks) >= 20:
                mu = EU[ks].mean(0); Ec = EU[ks] - mu; pc1 = np.linalg.svd(Ec, full_matrices=False)[2][0]; sc_ = Ec @ pc1; o_ = np.argsort(sc_)
                # 맨 끝 하나는 동떨어진 글 ("ㅋㅋㅋ ...") 이 잡혀 (10/29 특검 화면), 끝 5% 안에서 공감 가장 많은 것 - 그쪽 끝 이야기이면서 사람들이 실제로 많이 공감한 글
                tail = max(3, len(ks) // 20)
                next((ks[j] for j in sorted(o_[::-1][:tail], key=lambda j: -cm[ks[j]][6]) if add(ks[j], "p")), None)
                next((ks[j] for j in sorted(o_[:tail], key=lambda j: -cm[ks[j]][6]) if add(ks[j], "n")), None)
                # 댓글 한눈에 (10/29) - 같은 축 위 분포: 칸 36 개 (1 ~ 99% 사이), 표시 댓글(광고 · 반복)은 따로, 칸마다 공감 가장 많은 예시 하나. 대표 댓글은 축 위 자리를 6 번째 값으로
                allk = [int(k) for k in np.where(gmask)[0] if cm[k][3]]; s_all = (EU[allk] - mu) @ pc1
                lo, hi = (float(x) for x in np.quantile(sc_, [0.01, 0.99])); NBX = 36
                bi = lambda v: int(np.clip((v - lo) / max(hi - lo, 1e-9) * NBX, 0, NBX - 1))
                bins, fbins, ex = [0] * NBX, [0] * NBX, {}
                ci, cb = [], []
                for k, sv in zip(allk, s_all):          # v 는 바깥의 주제 자료 - 덮지 않게
                    j = bi(sv)
                    if k in rowi: ci.append(rowi[k]); cb.append(j)
                    if (FLG or {}).get(str(cm[k][4])): fbins[j] += 1
                    else:
                        bins[j] += 1
                        if len(cm[k][3]) >= 15 and (j not in ex or cm[k][6] > ex[j][1]): ex[j] = (cm[k][3][:120], int(cm[k][6]))
                ax = {"lo": round(lo, 4), "hi": round(hi, 4), "bins": bins, "fbins": fbins, "ex": [[j, t, l] for j, (t, l) in sorted(ex.items())]}
                # 표시 종류마다 수 (이 쟁점 · 가지)
                ax["ft"] = dict(Counter(ch for k in allk for ch in set((FLG or {}).get(str(cm[k][4]), ""))))
                o_ci = np.argsort(ci); ax["ci"] = [ci[x] for x in o_ci]; ax["cb"] = [cb[x] for x in o_ci]      # 댓글 줄 번호 차례 (시각 순)
                # 답글 - 같은 축 · 같은 칸 (댓글 축에 비춤)
                rsel = np.where(np.isin(gr_, grp))[0] if len(gr_) else []
                if len(rsel):
                    rb = [0] * NBX; ri = []
                    for jj, sv in zip(rsel, (ER[rsel] - mu) @ pc1):
                        rb[bi(sv)] += 1
                        if int(jj) in rrowi: ri.append((rrowi[int(jj)], bi(sv)))
                    ax["rbins"] = rb; ri.sort(); ax["ri"] = [x for x, _ in ri]; ax["rb"] = [y for _, y in ri]
                # 양 끝의 말 (10/29 2차) - 끝 5% 댓글(카드와 같은 끝)에 이 쟁점 나머지보다 유난히 많은 명사 - 가중 로그 오즈 + 쟁점 전체를 사전으로 둔 디리클레
                #   (Monroe, Colaresi & Quinn 2008 "Fightin' Words" - 두 글 묶음의 특징 말을 고르는 정치 텍스트 분석 관행. 빈도 비 · χ² 는 드문 말에 끌리고, tf-idf 는 비교가 아님)
                ax["wn"], ax["wp"] = fight([ks[j] for j in o_[:tail]], ks), fight([ks[j] for j in o_[::-1][:tail]], ks)
                for x, k in zip(got, gk): x.append(round(float((EU[k] - mu) @ pc1), 4))
        rep.append(got); axis.append(ax)
    nk_ = ISS[name][1]["k"]; brep = {str(nid): r_ for nid, r_ in zip(gnodes, rep[nk_:])}; baxis = {str(nid): a_ for nid, a_ in zip(gnodes, axis[nk_:])}; rep, axis = rep[:nk_], axis[:nk_]
    v["out"] = {
        "issue": {"name": name, "keyword": v["M"]["issue"]["keyword"], "t0": v["M"]["issue"]["t0"], "span_h": span,
                  "n_title": v["n_title"], "n_articles": len(A), "filter": v.get("fst"), "n_comments": len(cm), "n_replies": len(v["rp"]), "n_reaction": v["M"]["issue"].get("n_reaction")},
        "ag": dict({"bin": BIN, "n": NB}, **ag0),
        "issues": dict({k_: v_ for k_, v_ in ISS[name][1].items() if k_ not in ("leaf_of", "unit_of", "sim_of")}, flags=[fl_iss[c] for c in range(ISS[name][1]["k"])] if FLG is not None else None, rep=rep, axis=axis, brep=brep, baxis=baxis, fstat=fstat),      # 쟁점마다 [표시된 댓글, 댓글]
        "frames": {"names": FNAMES, "desc": FDESC, "set": "mfc" if FMFC else "ours", "cm": v["fc"]} if FR is not None else None,
        "articles": arts,
        "cm": {"vocab": vocab, "items": [[round(h, 1), r, cm[k][0]] + [vi[w] for w in toks[k] if w in vi] for (h, k), r in zip(rows, r0)], "vad": dv0,
               "fl": [(FLG or {}).get(str(cm[k][4]), "") for _, k in rows] if FLG is not None else None},
        # 답글 줄 - 시각 순 [시각, 답글 멀리, 기사 귀환, 기사 번호]
        "rp": {"items": [[round(h, 1), x[0], x[1], v["rp"][j][0]] for (h, j), x in zip(v["rrows"], rr0)]} if rr0 is not None else None,
        "lens": lens,
    }
    print(f"{name}: R {np.round(np.quantile(R, [.1, .5, .9]), 2)} · 반응 멀리 댓글 평균 {f.mean():.3f}"
          f" · 반응 다양 기사 {sum('rv' in a for a in arts)} · 어휘 {len(vocab)}"
          + (f" · 답글 멀리 중앙 {np.median([x[0] for x in rr0 if x[0] is not None]):.3f} · 기사 귀환 중앙 {np.median([x[1] for x in rr0 if x[1] is not None]):+.3f}" if rr0 else ""), flush=True)


# 눈금 - 렌즈마다 세 주제 기사들(댓글 10개 이상)의 5 · 50 · 95% - 색(반응 멀리) · 크기(반응 다양)를 주제끼리 같은 눈금으로
def qs(lk, key):
    vals = [x[key] for n in L for x, a in zip(lens_out[lk][n][0], L[n]["out"]["articles"]) if a["nc"] >= MIN_PER and x.get(key) is not None]
    return [round(float(x), 3) for x in np.quantile(vals, [.05, .5, .95])]


scales = {lk: {"rm": qs(lk, "rm"), "rv": qs(lk, "rv")} for lk in lens_out}
for _lk, _r in REFS.items(): scales[_lk] = {"rm": _r["rm"], "rv": _r["rv"]}      # 기준 말뭉치 기사들의 5 · 50 · 95%
out = {"order": list(TOPICS), "scale": scales["bge"],
       "lenses": [dict(LENSES[k], key=k, scale=scales[k], ref=k in REFS) for k in lens_out],
       "SA": round(SA, 5), "SC": round(SC, 5), "model": "baai/bge-m3",
       "pool": {"articles": int(len(PA)), "comments": int(NPC), "replies": int(NPR)}, "full": FULL, "topics": {k: v["out"] for k, v in L.items()}}
if REF: out["ref"] = {"version": REF["ref"], "n": REF["n"], "plate": {"r": REF["r"], "rr": REF.get("rr")}, "plates": {k: {"r": r["r"], "rr": r.get("rr")} for k, r in REFS.items()}}      # 판 눈금 (바닥 2% · 가운데 · 끝 98%)
# 서버(pipeline/serve.py)용 - 나눠 쓴다: meta.json (주제 · 렌즈 · 눈금), 주제마다 base.json (기사 · 댓글 줄 · bge 값) + 렌즈마다 {렌즈}.json
SPLIT = os.getenv("SPLIT_DIR", "cache/spread")
os.makedirs(SPLIT, exist_ok=True)
dump = lambda o, p: json.dump(o, open(p, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
meta = dict({k: v for k, v in out.items() if k != "topics"}, topics={})
if ONLY and os.path.exists(f"{SPLIT}/meta.json"):
    # 주제 하나 - 있던 meta 에 더한다. 기준 말뭉치 렌즈의 눈금은 주제와 상관없이 같고, 바구니 렌즈의 눈금은 있던 것을 둔다
    old = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))
    if old.get("ref", {}).get("version") != (REF or {}).get("ref"): print("주의: 있던 meta 와 기준 말뭉치가 다르다 - 주제끼리 견줄 수 없다", flush=True)
    meta = dict(old, order=old["order"] + [t for t in ONLY if t not in old["order"]])
dump(meta, f"{SPLIT}/meta.json")
for name, t in out["topics"].items():
    os.makedirs(f"{SPLIT}/{name}", exist_ok=True)
    dump({k: v for k, v in t.items() if k != "lens"}, f"{SPLIT}/{name}/base.json")
    for lk, lv in t["lens"].items(): dump(lv, f"{SPLIT}/{name}/{lk}.json")
print(f"눈금 {scales} · {SPLIT}/ " + " · ".join(f"{n} {sum(os.path.getsize(os.path.join(SPLIT, n, f)) for f in os.listdir(os.path.join(SPLIT, n))) / 1e6:.1f} MB" for n in out["topics"]))
if os.getenv("STATIC"):                       # 한 파일 화면(build_demo)용 - STATIC=1 일 때만
    dump(out, OUT); print(f"{OUT} {os.path.getsize(OUT) / 1e6:.1f} MB")
