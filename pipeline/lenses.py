# -*- coding: utf-8 -*-
"""
렌즈 = 글을 벡터로 바꾸는 방법(φ). 두 식(멀리 · 다양)과 바구니 분모는 렌즈와 상관없이 같다.
관점 = 무엇을 보나. 소재 = 임베딩 전체, 감정 = 임베딩을 V · A · D 로 비춘 3차원 (vad_models, 선형),
입장 = 주제의 대상 K 개 "잘한다 - 못한다" 방향으로 비춘 K 차원 (stance_dirs, 선형). 관점마다 재는 방법이 여럿이다.
렌즈는 "다른 관점"이 아니라 같은 질문(소재가 얼마나 멀어졌나)을 재는 다른 방법이다 - 결론이 재는 방법에 기대는지 본다.

    bge   원문 · baai/bge-m3            (지금 화면)
    qwen  원문 · qwen/qwen3-embedding-8b (다른 모델, 같은 글)
    noun  명사 가방 · kiwi 명사 TF-IDF -> 세 주제 바구니로 SVD 256 (세 주제 키워드 낱말은 뺀다 - 키워드가 들었다는 것만으로 가까워지지 않게)

규칙: 한 단계 안에서 부모 · 자식은 같은 φ. 명사가 없는 글은 NaN (그 렌즈가 못 본다).
점검: experiments/lens/lens_check.py (잡음 축 빼기 L1 은 축 수에 따라 결론이 흔들려 렌즈에서 뺐다)

입력 L[주제] = {A, cm, ...} (map_spread_data 읽기 결과), TOPICS (d · bod · kws).
출력 {주제: (기사 벡터 n×d, 댓글 벡터 cm 순)} - L2 정규화, 못 본 글은 NaN 행.
"""
import concurrent.futures as cf
import json, os, random, time

import numpy as np
try: import orcost
except ImportError: from pipeline import orcost

# view = 관점 (무엇을 보나), short = 재는 방법 탭 이름, src = 감정 공간을 만든 원문 렌즈
LENSES = {"bge": {"name": "원문 · bge-m3", "view": "소재", "short": "bge"},
          "qwen": {"name": "원문 · qwen3-embedding-8b", "view": "소재", "short": "qwen"},
          "noun": {"name": "명사 가방 · TF-IDF", "view": "소재", "short": "명사"},
          "bge_full": {"name": "전문 · bge-m3 (본문 자르지 않음)", "view": "소재", "short": "bge 전문"},
          "qwen_full": {"name": "전문 · qwen3-embedding-8b (본문 자르지 않음)", "view": "소재", "short": "qwen 전문"},
          "emo_bge": {"name": "감정 · bge-m3 → VAD", "view": "감정", "short": "bge", "src": "bge"},
          "emo_qwen": {"name": "감정 · qwen3-embedding-8b → VAD", "view": "감정", "short": "qwen", "src": "qwen"}}
# 입장 관점(stance_bge · stance_qwen)은 화면에서 뺐다 - 댓글 전체 임베딩을 대상 방향으로 비추면 정서가와 같아진다
# (대상 평균 점수와 정서가 상관 +0.81, 한 댓글 안 지지 · 반대 두 대상 순서 0.48 = 동전). experiments/stance/stance_space.py
# 대상이 든 문장만 비추면 두 대상을 0.73 으로 가른다 (absa_check.py) - 다음은 그 길 또는 LLM.
STANCE_LENSES = {"stance_bge": {"name": "입장 · bge-m3 → 대상 기준문", "view": "입장", "short": "bge", "src": "bge"},
                 "stance_qwen": {"name": "입장 · qwen3-embedding-8b → 대상 기준문", "view": "입장", "short": "qwen", "src": "qwen"}}
unit = lambda V: V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def bodies(TOPICS, n):
    return {b["url"]: b for b in json.load(open(TOPICS[n]["bod"], encoding="utf-8"))}


def lens_noun(L, TOPICS, nouns, dim=256, cache="cache/lens_nouns.json"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    names = list(L); kw = set()
    for n in names:
        for k in TOPICS[n]["kws"] + [n]: kw |= {k.lower(), k.replace(" ", "").lower()}
    tok = json.load(open(cache, encoding="utf-8")) if os.path.exists(cache) else {}
    docs = {}
    for n in names:
        B = bodies(TOPICS, n)
        docs[n] = ([B[a["u"]]["text"] if a["u"] in B else a["ti"] for a in L[n]["A"]], [c[3] for c in L[n]["cm"]], [r[4] for r in L[n].get("rp", [])])
    todo = list({t for a, c, r in docs.values() for t in a + c + r if t not in tok})
    for t in todo: tok[t] = nouns(t)
    if todo: json.dump(tok, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
    seqs = [[w for w in tok[t] if w not in kw] for n in names for t in docs[n][0] + docs[n][1]]
    tf = TfidfVectorizer(analyzer=lambda x: x, min_df=3, sublinear_tf=True); M = tf.fit_transform(seqs)
    svd = TruncatedSVD(max(1, min(dim, M.shape[1] - 1)), random_state=0); Z = unit(svd.fit_transform(M))
    Z[np.asarray(M.sum(1)).ravel() == 0] = np.nan
    out, p = {}, 0
    for n in names:
        a, c = len(docs[n][0]), len(docs[n][1])
        # 답글은 기사 + 댓글로 배운 낱말 · 축에 비추기만 한다 (답글을 넣어 배우면 기사 · 댓글 값이 바뀐다)
        R = docs[n][2]; ZR = np.zeros((0, dim), "float32")
        if R:
            MR = tf.transform([[w for w in tok[t] if w not in kw] for t in R]); ZR = unit(svd.transform(MR)); ZR[np.asarray(MR.sum(1)).ravel() == 0] = np.nan
        out[n] = (Z[p:p + a], Z[p + a:p + a + c], ZR); p += a + c
    return out


# qwen3-embedding-8b 는 앞 1,024 차원만 쓴다 (MRL - 모델이 차원을 줄여 쓰도록 학습됐다). 4,096 차원은 댓글 7만 개에
# 1.1 GB 라 메모리가 모자랐다 (10/14). 자르고 다시 단위 길이로. 기사 · 댓글 · 감정 사전 낱말 · 기준문 모두 같은 1,024.
QDIM = 1024
mrl = lambda V: unit(np.asarray(V, dtype=np.float32)[..., :QDIM]) if np.ndim(V) == 2 else unit(np.asarray(V, dtype=np.float32)[None, :QDIM])[0]


def load_npz(path, qwen=False):
    """캐시 npz -> {글: 벡터}. qwen 이면 1,024 차원으로 자른다"""
    z = np.load(path, allow_pickle=True); E = z["emb"]
    if qwen and E.shape[1] > QDIM: E = mrl(E)
    return {str(k): v for k, v in zip(z["keys"], E)}


def qwen_embed(texts, path, bs, fill=False):
    """qwen3-embedding-8b (앞 1,024 차원) - 캐시(npz, keys = 글)가 있으면 읽기만. fill = 캐시에 없는 글만 더 받아 합친다"""
    have = {}
    if os.path.exists(path):
        have = load_npz(path, qwen=True)
        if not fill: return have
        texts = [t for t in texts if t not in have]
        if not texts: return have
    if os.getenv("EMBED_LOCAL") == "hash":           # 연기 시험 (local_embed.py): 모델 없이 해시 벡터
        import local_embed; T = list(dict.fromkeys(texts)); have.update(zip(T, local_embed.hashing(T)))
        np.savez_compressed(path, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32)); return have
    import requests
    from dotenv import load_dotenv
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")

    def one(batch):
        for k in range(6):
            try:
                r = requests.post("https://openrouter.ai/api/v1/embeddings", headers={"Authorization": f"Bearer {key}"},
                                  json={"model": "qwen/qwen3-embedding-8b", "input": batch}, timeout=180)
                if r.status_code == 200:
                    j = r.json(); orcost.log(j, "qwen/qwen3-embedding-8b"); d = sorted(j["data"], key=lambda x: x["index"])
                    if len(d) == len(batch): return [x["embedding"] for x in d]
            except Exception: pass
            time.sleep(min(30, 2 ** k) + random.random())
        return None
    texts = list(dict.fromkeys(texts)); batches = [texts[i:i + bs] for i in range(0, len(texts), bs)]
    with cf.ThreadPoolExecutor(8) as ex: res = list(ex.map(one, batches))
    keys, vecs = [], []
    for b, v in zip(batches, res):
        if v: keys += b; vecs += v
    if vecs: have.update(zip(keys, mrl(np.array(vecs, dtype=np.float32))))
    np.savez_compressed(path, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32))
    return have


def lens_qwen(L, TOPICS):
    """e2e 주제는 article.npz · raw.npz (같은 모델)를 그대로, 없으면 qwen_article · qwen_comment 로 받는다"""
    out = {}
    for n in L:
        d = TOPICS[n]["d"]; B = bodies(TOPICS, n)
        ta = [B[a["u"]]["text"] for a in L[n]["A"]]; tc = [c[3] for c in L[n]["cm"]]; tr = [r[4] for r in L[n].get("rp", [])]
        pa, pc = (f"{d}/article.npz", f"{d}/raw.npz") if os.path.exists(f"{d}/article.npz") else (f"{d}/qwen_article.npz", f"{d}/qwen_comment.npz")
        if os.path.exists(f"{d}/qwen_comment_full.npz") and not os.getenv("POPULAR"): pc = f"{d}/qwen_comment_full.npz"     # 전체 수집 댓글
        ea, ec = qwen_embed(ta, pa, 16, fill=True), qwen_embed(tc, pc, 64)      # 기사는 없는 글만 더 받는다 (D25 - 댓글 없는 기사)
        nanv = np.full(len(next(iter(ea.values()))), np.nan, "float32")
        V = lambda E, ts: unit(np.array([E.get(t, nanv) for t in ts], "float32").reshape(len(ts), -1))
        out[n] = (V(ea, ta), V(ec, tc), V(ec, tr))
    return out


# ---------- VAD - 감정 사전 낱말로 "임베딩 -> V · A · D" 회귀를 렌즈마다 배운다 (LLM 없음) ----------
# 사전: NRC VAD Lexicon v1 한국어 자동 번역 (cache/lexicon/vad1.zip). 비상업 연구 · 교육 목적만 무료 - 상용이면 따로 라이선스.
# 같은 한국어 낱말의 여러 영어 원어는 평균, 네 어절 넘는 번역은 뺀다. 점검: experiments/emotion/vad_check.py
#   낱말 교차 검증 R² V 0.48 · A 0.35~0.39 · D 0.44, 지방선거 Sonnet stance 지지만 vs 반대만 정서가 AUC 0.85.
# 명사 렌즈는 사전 낱말(동사 · 형용사가 많다)을 명사로 못 옮겨 VAD 가 없다.
def vad_models(embed_bge, lex="cache/lexicon/vad1.zip"):
    import zipfile
    from collections import defaultdict
    from sklearn.linear_model import RidgeCV
    t = zipfile.ZipFile(lex).read("NRC-VAD-Lexicon/NRC-VAD-Lexicon-ForVariousLanguages.txt").decode("utf-8").splitlines()
    ki = t[0].split("\t").index("Korean"); acc = defaultdict(list)
    for r in t[1:]:
        r = r.split("\t"); ko = r[ki].strip()
        if ko and len(ko.split()) <= 4: acc[ko].append([float(r[1]), float(r[2]), float(r[3])])
    words = sorted(acc)
    pb = "cache/lexicon/ko_words_bge.npz"
    if not os.path.exists(pb):
        k, v = embed_bge(words, 64); np.savez_compressed(pb, keys=np.array(k, dtype=object), emb=v)
    zb = np.load(pb, allow_pickle=True); eb = dict(zip(map(str, zb["keys"]), zb["emb"]))
    eq = qwen_embed(words, "cache/lexicon/ko_words_qwen.npz", 64)
    words = [w for w in words if w in eb and w in eq]; Y = np.array([np.mean(acc[w], 0) for w in words])
    fit = lambda E: RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(unit(np.array([E[w] for w in words], "float32")), Y)
    return {"bge": fit(eb), "qwen": fit(eq)}


# ---------- 입장 - 대상 t 마다 기준문 방향 d_t = 평균 e("{t} 잘한다 · 좋다 · 응원한다") - 평균 e("{t} 못한다 · 나쁘다 · 심판해야 한다") ----------
# 입장 공간 = 주제의 대상 K 개 방향으로 비춘 K 차원 (선형, LLM 없음). 언급하지 않은 댓글에도 매긴다.
# 점검 (experiments/stance/stance_space.py, 지방선거 Sonnet stance 1.3만 쌍): AUC 0.77 - 대상 글자가 든 댓글 0.78, 안 든 댓글 0.755.
#   그러나 대부분 정서가다 - 정서가만으로 0.81, 한 댓글 안 두 대상 순서는 0.48 (동전). 그래서 화면 렌즈(LENSES)에서 뺐다.
#   배운 분류기 방향은 처음 보는 대상에 0.70 이라 쓰지 않는다.
STANCE_TARGETS = {
    "지방선거": ["민주당", "국민의힘", "이재명", "윤석열", "한동훈", "오세훈", "정원오", "장동혁", "선관위", "사전투표", "전라도", "대구"],
    "특검": ["특검", "이재명", "민주당", "국민의힘", "윤석열", "한동훈", "조희대", "추경호", "김현지", "김민석"],
    "부캉이": ["부캉이", "여수", "부산시", "전재수", "전라도", "민주당", "이재명"],
}
P_POS = ["{t} 잘한다", "{t} 좋다", "{t} 응원한다"]
P_NEG = ["{t} 못한다", "{t} 나쁘다", "{t} 심판해야 한다"]


def stance_dirs(lk, embed_bge, targets):
    """렌즈(bge · qwen)로 기준문을 임베딩해 대상마다 입장 방향 (K × 차원)"""
    texts = [p.format(t=t) for t in targets for p in P_POS + P_NEG]
    if lk == "qwen": E = qwen_embed(texts, "cache/lexicon/stance_qwen.npz", 64, fill=True)
    else:
        path = "cache/lexicon/stance_dirs_bge.npz"; have = {}
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True); have = dict(zip(map(str, z["keys"]), z["emb"]))
        todo = [t for t in texts if t not in have]
        if todo:
            k, e = embed_bge(todo, 64); have.update(zip(k, e))
            np.savez_compressed(path, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32))
        E = have
    one = lambda ps, t: unit(np.array([E[p.format(t=t)] for p in ps], "float32")).mean(0)
    return np.array([one(P_POS, t) - one(P_NEG, t) for t in targets])


# ---------- 전문 - 기사 본문을 자르지 않고 (제목 + 본문 전체). 댓글은 같은 모델의 원문 그대로 ----------
# 앞 1,000자(지금) 와 견주는 재는 방법. 예전(9/16, WeMM)에는 3,000자로 늘리자 관점 응집이 떨어졌다 (cb196ce) -
# 기사 뒤쪽은 인용 · 배경으로 흐른다. 대신 키워드가 1,000자 뒤에 있는 기사(특검 18%)를 제대로 본다.
def or_embed(model, texts, path, bs):
    """OpenRouter 임베딩 - 캐시(npz, keys = 글)에 없는 글만 받아 합친다"""
    import requests
    from dotenv import load_dotenv
    have = {}; q = model.startswith("qwen"); shrink = False
    if os.path.exists(path):
        if q: shrink = np.load(path, allow_pickle=True, mmap_mode=None)["emb"].shape[1] > QDIM
        have = load_npz(path, qwen=q)
    todo = [t for t in dict.fromkeys(texts) if t not in have]
    if os.getenv("EMBED_LOCAL"):                     # 서버 없이: bge-m3 만 내 컴퓨터에서, 그 밖의 모델은 건너뛴다 (local_embed.py)
        if todo and (model == "baai/bge-m3" or os.getenv("EMBED_LOCAL") == "hash"):     # hash = 연기 시험, 모델마다 같은 해시 벡터
            import local_embed; have.update(zip(todo, local_embed.embed(todo, 16)))
            np.savez_compressed(path, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32))
        elif todo: print(f"EMBED_LOCAL: {model} 은 건너뜀 ({len(todo)} 글)", flush=True)
        return have
    if todo or shrink:
        load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")

        def one(batch):
            for k in range(6):
                try:
                    r = requests.post("https://openrouter.ai/api/v1/embeddings", headers={"Authorization": f"Bearer {key}"},
                                      json={"model": model, "input": batch}, timeout=300)
                    if r.status_code == 200:
                        j = r.json(); orcost.log(j, model); d = sorted(j["data"], key=lambda x: x["index"])
                        if len(d) == len(batch):      # 받자마자 float32 로 (qwen 은 1,024 로 자름) - 4,096 차원 파이썬 목록을 다 쌓으면 4.9만 글에 6GB 가 넘는다 (11/03 북한)
                            V = np.array([x["embedding"] for x in d], dtype=np.float32); return mrl(V) if q else V
                except Exception: pass
                time.sleep(min(30, 2 ** k) + random.random())
            return None
        batches = [todo[i:i + bs] for i in range(0, len(todo), bs)]
        with cf.ThreadPoolExecutor(6) as ex: res = list(ex.map(one, batches)) if batches else []
        for b, v in zip(batches, res):
            if v is not None: have.update(zip(b, v))
        np.savez_compressed(path, keys=np.array(list(have), dtype=object), emb=np.array(list(have.values()), dtype=np.float32))
    return have


def full_bodies(TOPICS, n):
    """주제의 기사 전문 {url: "제목\n\n본문 전체"} - 주제 폴더의 bodies.jsonl 의 body (예전 지방선거 폴더에는 없어서 export 의 _full)"""
    if not os.path.exists(f"{TOPICS[n]['d']}/bodies.jsonl"):       # 본문 파일이 없으면 (D149) 임베딩 글 (= 제목) 그대로
        return {b["url"]: b["text"] for b in bodies(TOPICS, n).values()}
    B = bodies(TOPICS, n); out = {}
    for ln in open(f"{TOPICS[n]['d']}/bodies.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        if r.get("body") and r["url"] in B: out[r["url"]] = B[r["url"]]["title"] + "\n\n" + r["body"]
    return out


def lens_full(L, TOPICS, src, VEC):
    """전문 렌즈 - 기사 = 전문 임베딩, 댓글 = 같은 모델(src)의 원문 렌즈 그대로"""
    model = {"bge": "baai/bge-m3", "qwen": "qwen/qwen3-embedding-8b"}[src]; out = {}
    for n in L:
        FB = full_bodies(TOPICS, n); ta = [FB.get(a["u"]) for a in L[n]["A"]]
        E = or_embed(model, [t for t in ta if t], f"{TOPICS[n]['d']}/{src}_article_full.npz", 8)
        nanv = np.full(VEC[src][n][0].shape[1], np.nan, "float32")
        out[n] = (unit(np.array([E.get(t, nanv) if t else nanv for t in ta], "float32")), VEC[src][n][1], VEC[src][n][2])
    return out
