"""서버 없이 임베딩. EMBED_LOCAL=1 (bge-m3, 내 컴퓨터) 또는 EMBED_LOCAL=hash (모델 없이 글자 조각 해시, 구조 확인용 - 값은 뜻이 없다). 켜면 map_spread_data.embed · lenses.or_embed 가 이것을 쓴다.
OpenRouter 크레딧이 없어도 도는 길이다. qwen3-embedding (8B) 렌즈는 지원하지 않는다 - 그 렌즈는 건너뛴다.
첫 실행에 모델 (약 2 GB) 을 내려받는다. 사용: pip install sentence-transformers"""
import numpy as np

_M = None


def bge(texts, bs=16):
    """글 목록 -> (n, 1024) float32, 길이 1 로 맞춤. 앞 512 토큰만 본다 (API 판과 같은 자름)"""
    global _M
    if _M is None:
        from sentence_transformers import SentenceTransformer
        _M = SentenceTransformer("BAAI/bge-m3"); _M.max_seq_length = 512
    if not len(texts): return np.zeros((0, 1024), np.float32)
    return np.asarray(_M.encode(list(texts), batch_size=bs, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)


def hashing(texts, dim=1024):
    """모델 없이 글자 2 ~ 3 조각을 해시해 세는 벡터 (길이 1). 같은 글 = 같은 벡터, 글자가 겹치면 가깝다.
    파이프라인이 끝까지 도는지 확인하는 연기 시험용이다 - 이 값으로 낸 지수는 해석하지 않는다."""
    import zlib
    V = np.zeros((len(texts), dim), np.float32)
    for i, t in enumerate(texts):
        t = "".join(str(t).split())
        for n in (2, 3):
            for j in range(len(t) - n + 1): V[i, zlib.crc32(t[j:j + n].encode("utf-8")) % dim] += 1
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)


def embed(texts, bs=16):
    import os
    return hashing(texts) if os.getenv("EMBED_LOCAL") == "hash" else bge(texts, bs)
