# -*- coding: utf-8 -*-
"""댓글을 임베딩만으로 가른다.

지금까지 관점은 LLM 입장카드의 `target` 을 `CANON` 으로 합쳐 만들었다. 그
방식의 약점은 둘이다.

    범주를 사람이 정했다. CANON 에 없는 결은 애초에 나올 수 없다.
    커버리지가 낮다. 검증된 입장이 5건 넘게 붙은 기사만 라벨이 생겨 344건뿐이다.

여기서는 댓글 23,118건의 서버 임베딩(2048차원)을 그대로 군집화한다. 범주를
데이터가 정하고, 댓글 5건만 있으면 기사에 라벨이 붙는다.

    라벨 붙은 기사   344 -> 1,055건
    기사 지형에서의 응집  2.61 -> 2.92배

그리고 손으로 만든 목록에 없던 결이 나왔다 - 지역 구도(대구·전라도·경북),
내란 심판, 체제 불안(환율·공산주의·독재), 그리고 내용이 거의 없는
조롱 한마디. 마지막 것은 18.7% 로 가장 큰데 응집이 1.33 으로 가장 낮다.
어느 기사에서나 비슷하게 나온다는 뜻이라 그 자체가 정보다.

K 는 데이터가 정해 주지 않는다. 실루엣이 K=6~26 에서 0.042~0.045 로 평평하다.
8 을 쓰는 것은 화면에서 색으로 구분할 수 있는 한계가 여덟이기 때문이고,
그 사실을 화면에도 적는다. 12로 나누면 사법·전과, 투표 독려가 따로 떨어진다.

이름은 손으로 붙였다. 다만 CANON 과 달리 **범주를 정한 것이 아니라 이미
갈라진 것에 이름만 단 것**이고, 근거가 된 어휘를 함께 저장해 되짚을 수 있다.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict

RAW = "export/C1_지방선거_raw.npz"
COMMENTS = "export/C1_지방선거_comments.json"
OUT = "cache/comment_clusters.json"

K = 8
SEED = 42
MIN_COMMENTS = 5        # 기사에 라벨을 붙이는 최소 표본
MIN_DF = 25             # 이름을 뽑을 때 이보다 드문 말은 버린다

# 대표 어휘 -> 사람이 읽을 이름. 군집 번호는 seed 에 따라 바뀌므로 어휘로 건다.
NAMES = {
    "니가": "조롱 한마디",
    "사전투표": "사전투표와 본투표",
    "선관위": "체제 불안·선관위",
    "부정선거": "부정선거론",
    "이재명": "인물 대결",
    "민주당": "민주당",
    "대구": "지역 구도",
    "내란당": "내란 심판",
    "투표": "투표 독려",
    "범죄자": "사법·전과",
    "환율": "체제 불안",
    "한동훈": "국민의힘 인물",
}

WORD = re.compile(r"[가-힣]{2,}")


def fit(k=K, seed=SEED, raw_path=RAW, comments_path=COMMENTS):
    """댓글 임베딩을 군집화하고 이름을 붙인다."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    z = np.load(raw_path, allow_pickle=True)
    keys = [str(x) for x in z["keys"]]
    E = z["emb"].astype("float32")
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    idx = {t: i for i, t in enumerate(keys)}

    with open(comments_path, encoding="utf-8") as f:
        comments = json.load(f)
    hit = [c for c in comments if c["text"] in idx]
    print(f"댓글 {len(comments):,}건 중 벡터가 있는 것 {len(hit):,}건")

    M = E[[idx[c["text"]] for c in hit]]
    Z = normalize(TruncatedSVD(100, random_state=seed).fit_transform(M))
    labels = KMeans(k, n_init=8, random_state=seed).fit_predict(Z)

    # 이름 - 그 군집에서만 튀는 말을 로그 오즈로 고른다
    glob, per = Counter(), defaultdict(Counter)
    for c, l in zip(hit, labels):
        ws = set(WORD.findall(c["text"]))
        glob.update(ws)
        per[int(l)].update(ws)

    n_all = len(hit)
    sizes = Counter(int(l) for l in labels)
    clusters = []
    for cid in sorted(per, key=lambda c: -sizes[c]):
        n = sizes[cid]
        scored = []
        for w, cnt in per[cid].items():
            if cnt < MIN_DF:
                continue
            p = (cnt + 1) / (n + 2)
            q = (glob[w] - cnt + 1) / (n_all - n + 2)
            scored.append((float(np.log(p / q) * np.sqrt(cnt)), w))
        terms = [w for _, w in sorted(scored, reverse=True)[:10]]
        name = next((NAMES[t] for t in terms if t in NAMES), " · ".join(terms[:2]))
        clusters.append({"id": cid, "name": name, "terms": terms,
                         "n_comments": n,
                         "share": round(n / n_all, 4),
                         "mean_likes": round(float(np.mean(
                             [c.get("likes", 0) for c, l in zip(hit, labels) if l == cid])), 1)})

    # 기사마다 어떤 결의 댓글을 불러냈나
    by_url = defaultdict(Counter)
    for c, l in zip(hit, labels):
        by_url[c["article_url"]][int(l)] += 1
    name_of = {c["id"]: c["name"] for c in clusters}
    articles = {}
    for url, cnt in by_url.items():
        n = sum(cnt.values())
        if n < MIN_COMMENTS:
            continue
        articles[url] = {
            "n": n,
            "top": name_of[cnt.most_common(1)[0][0]],
            # 전체를 싣는다 - top4 로 자르면 argmax 로 또 한 번 뭉개는 것과 같다.
            # 기사-댓글의 '관계'는 이 분포 전체이지 최빈값 하나가 아니다.
            "profile": {name_of[c]: round(v / n, 3) for c, v in cnt.most_common()},
        }

    return {"k": k, "seed": seed, "min_comments": MIN_COMMENTS,
            "n_comments": n_all, "clusters": clusters, "articles": articles}


def article_centroids(raw_path=RAW, comments_path=COMMENTS, min_comments=MIN_COMMENTS):
    """기사마다 댓글 무게중심을 낸다. (url, 정규화된 2048차원 벡터) 전체.

    `centroid_neighbors` 와 `layout.py` 의 "댓글 반응 지형"이 둘 다 이 벡터를
    쓴다 - 로딩·집계를 한 곳에만 둔다.
    """
    import numpy as np
    from sklearn.preprocessing import normalize

    z = np.load(raw_path, allow_pickle=True)
    keys = [str(x) for x in z["keys"]]
    E = z["emb"].astype("float32")
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    idx = {t: i for i, t in enumerate(keys)}

    with open(comments_path, encoding="utf-8") as f:
        comments = json.load(f)
    by_url = defaultdict(list)
    for c in comments:
        i = idx.get(c["text"])
        if i is not None:
            by_url[c["article_url"]].append(E[i])

    urls = [u for u, vs in by_url.items() if len(vs) >= min_comments]
    if not urls:
        return {}
    cent = normalize(np.stack([np.mean(by_url[u], axis=0) for u in urls]))
    return {u: cent[i] for i, u in enumerate(urls)}


def article_dispersion(raw_path=RAW, comments_path=COMMENTS, min_comments=MIN_COMMENTS):
    """기사마다 댓글이 서로 얼마나 다른 말을 했는지 - 군집도 이름도 없이 거리만.

    댓글을 모두 쌍으로 묶어 코사인 거리(1 - cos)를 내고 평균한다. 0에
    가까우면 댓글들이 서로 비슷한 말을 한 것(반응이 모였다), 클수록 댓글마다
    다른 말을 한 것(반응이 갈렸다).

    무게중심까지의 평균 거리(centroid 방식)를 먼저 써 봤는데, 댓글 수와
    상관이 0.51 로 났다 - 댓글이 적은 기사일수록 표본 자신에 맞춘 무게중심이
    표본을 더 촘촘히 설명해(적합 편향) 분산이 인위적으로 낮게 나왔다. 쌍으로
    재면 이 편향이 없다(재보니 상관 -0.02). 댓글 수는 이미 점 크기(반응
    수)로 따로 보여주므로, 색이 그것과 다시 얽히면 안 된다.

    K=8 군집으로 이름을 붙이는 것과 여기가 다른 점 - 군집은 경계를 하나
    긋고 "이 기사는 이 결" 이라고 범주를 매기지만, 실루엣이 K=6~26 에서
    0.042~0.045 로 평평해 그 경계가 데이터에 실재하지 않는다(`fit` 의
    글머리 설명). 그 위에 손으로 이름(NAMES)까지 붙이면 그 기사가
    "대표하는" 무언가가 있는 것처럼 보이는데, 실제로 군집은 기사의 새 정보를
    보태주지 못한다 - 댓글 자체가 원래 흩어진 구름이기 때문이다. 흩어진
    정도(분산)는 그 구름의 모양을 경계 없이 그대로 잰 것이라 이 문제가 없다.
    """
    import numpy as np

    z = np.load(raw_path, allow_pickle=True)
    keys = [str(x) for x in z["keys"]]
    E = z["emb"].astype("float32")
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    idx = {t: i for i, t in enumerate(keys)}

    with open(comments_path, encoding="utf-8") as f:
        comments = json.load(f)
    by_url = defaultdict(list)
    for c in comments:
        i = idx.get(c["text"])
        if i is not None:
            by_url[c["article_url"]].append((E[i], c))

    out = {}
    for u, items in by_url.items():
        n = len(items)
        if n < min_comments:
            continue
        M = np.stack([v for v, _ in items])
        iu = np.triu_indices(n, k=1)
        pair = 1.0 - (M @ M.T)[iu]
        # 숫자 하나로는 "갈렸다"가 추상적이다 - 가장 안 닮은 댓글 두 개를 같이
        # 실어 그 숫자가 실제로 무슨 말들 사이의 거리인지 보여준다.
        j = int(np.argmax(pair))
        c1, c2 = items[iu[0][j]][1], items[iu[1][j]][1]
        far = [{"t": _trunc(c1.get("text", "")), "l": c1.get("likes", 0)},
               {"t": _trunc(c2.get("text", "")), "l": c2.get("likes", 0)}]
        out[u] = {"n": n, "disp": round(float(pair.mean()), 4), "far_pair": far}
    return out


def _trunc(t, cap=220):
    t = " ".join((t or "").split())
    return t[:cap] + ("…" if len(t) > cap else "")


def centroid_neighbors(k=5, raw_path=RAW, comments_path=COMMENTS,
                       min_comments=MIN_COMMENTS, centroids=None):
    """기사마다 댓글 무게중심이 가장 가까운 기사 k개를 찾는다.

    이산 군집(K=8 최빈값이 같은 기사끼리)과 견주면 이쪽이 훨씬 낫다. 독립
    라벨(LLM 관점)과의 일치율을 재보면:

        이산 K=8 같은 버킷      평균 lift 1.28
        연속 무게중심 이웃 10    평균 lift 2.79    (2026-09-16 검정)

    댓글 공간은 뚜렷한 경계 없이 퍼진 구름이다(HDBSCAN 을 여러 차원·설정으로
    돌려도 83~100% 가 노이즈로 버려진다 - `06_probe_limits` 와 별개로 같은 날
    확인). 8개로 잘라 이름을 붙이는 순간 "가까운데 다른 버킷"과 "버킷은
    같은데 먼" 기사를 똑같이 취급해 정보를 버린다. 무게중심 최근접은 그 경계를
    아예 안 그리므로 이 손실이 없다.

    그래서 화면의 "댓글 군집" 이름표는 사람이 읽기 위한 요약일 뿐이고, 실제
    관계는 이 함수가 돌려주는 연속 이웃이 더 정확하게 담는다. 둘 다 화면에
    올린다 - 이름은 한눈에 읽히고, 이웃은 그 이름이 놓친 것을 보여준다.
    """
    from sklearn.neighbors import NearestNeighbors

    by_url = centroids if centroids is not None else article_centroids(
        raw_path, comments_path, min_comments)
    urls = list(by_url)
    if len(urls) < k + 1:
        return {}
    cent = [by_url[u] for u in urls]
    I = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(cent).kneighbors(cent)[1]

    return {urls[i]: [urls[j] for j in row if j != i][:k] for i, row in enumerate(I)}


def load(path=OUT):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(out_path=OUT, k=K):
    res = fit(k=k)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    print(f"{out_path}  라벨 붙은 기사 {len(res['articles']):,}건\n")
    for c in res["clusters"]:
        print(f"  {c['name']:16s} 댓글 {c['n_comments']:6,} ({c['share']:5.1%}) "
              f"평균공감 {c['mean_likes']:5.1f}   {' '.join(c['terms'][:7])}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT,
         int(sys.argv[2]) if len(sys.argv) > 2 else K)
