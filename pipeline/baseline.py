"""'보통 뉴스' 눈금 - 기준 말뭉치 (cache/ref/v2) 가 있으면 그것, 없으면 지금 분석하는 주제들 자신을 눈금으로 쓴다.
공개판은 기준 말뭉치 (뉴스 원문) 를 싣지 않는다. 눈금이 자기 자료일 때는 값이 '이 자료 안에서 상대적'이라 다른 자료와 견줄 수 없고,
주제가 하나뿐이면 몫 · 비율의 비교군이 자기 자신이라 1 에 가깝게 나온다. basis() 로 어느 쪽인지 결과에 적는다."""
import json, os
import numpy as np

REF = os.getenv("REF_DIR", "cache/ref/v2")
MAXN = 3000                                   # 자기 자료 눈금의 기사 수 상한 (쌍 거리표가 커지지 않게, 고정 표본)


def has_ref(): return os.path.exists(f"{REF}/bge_article.npz") and os.path.exists(f"{REF}/comments.jsonl")


def basis(): return "기준 말뭉치" if has_ref() else "자기 자료"


def article_matrix(split):
    """(n, 1024) 단위 벡터. 기준 말뭉치 기사 또는 이 SPLIT 의 모든 주제 기사"""
    if has_ref(): Z = np.load(f"{REF}/bge_article.npz", allow_pickle=True)["emb"].astype("float32")
    else:
        import topics
        from ref_sections import topic_emb
        order = json.load(open(f"{split}/meta.json", encoding="utf-8"))["order"]
        Z = np.array([v for T in order for v in topic_emb(T).values()], dtype="float32")
        if len(Z) > MAXN: Z = Z[np.random.default_rng(0).choice(len(Z), MAXN, replace=False)]
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
