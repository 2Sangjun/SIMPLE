# -*- coding: utf-8 -*-
"""
기사 1,666건을 2D 지형으로 편다.

좌표가 무엇인가가 이 파일의 전부다. 지금 쓰는 것은 수업 서버의
**WeMM-Embedding-2B(1024차원)** 로 임베딩한 제목 + 본문 앞 1,000자다
(`coords_from_npz`). TF-IDF char_wb 경로(`coords`)도 남겨 두었다 - 서버가
없을 때 같은 화면을 만들 수 있고, 임베딩이 나아졌는지 견줄 기준이 된다.

즉 가까운 두 점은 "비슷한 말을 쓴 기사"다. 입장이 같다는 뜻이 아니다. 이
구분을 화면에도 적어 둔다 - 지형을 입장 지도로 읽는 순간 틀린 해석이 나온다.

본문을 1,000자보다 더 넣어 봤지만 나아지지 않았다. 3,000자판으로 다시
임베딩해 기사별로 짝지어 재니 관점 응집이 오히려 떨어졌다(이웃 10개 중 같은
관점 1.552 -> 1.477, Wilcoxon p=0.006). 글이 실제로 늘어난 기사만 보면
1.344 -> 1.197 (p=0.028) 로 차이가 더 뚜렷하다. 기사 뒷부분은 인용·배경으로
흘러가 초점을 흐린다. 관점은 본문에 없으니 본문을 더 줘도 나오지 않는다.

    위치   기사 간 관계   어휘가 비슷한 기사끼리 모인다
    색     기사-댓글 관계 그 기사 댓글들이 서로 얼마나 다른 말을 했는가(분산)
    크기   주목          그 기사가 실제로 받은 댓글 수(참값)
    시간   역동          기사 발행 시각. 창을 밀면 지형에 불이 옮겨붙는다

색은 군집 이름표(K=8)도 사안 키워드도 쓰지 않는다. 둘 다 사람이 정한
범주인데, 군집은 실루엣이 K=6~26 에서 평평해(0.042~0.045) 그 경계가
데이터에 없고, 사안은 다섯 개만 손으로 달아 확장이 안 된다(comment_clusters
의 `article_dispersion` 참고). 대신 그 기사에 달린 댓글들을 모두 쌍으로
묶어 코사인 거리를 재고 평균한 값 - 댓글들이 서로 비슷한 말을 했는지(모임)
다른 말을 했는지(갈림)를 범주 없이 직접 잰다.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

DATA = "cache/지방_선거/all_now_naver/data.json"
BODIES = "cache/bodies/C1_지방선거.jsonl"
COMMENTS = "export/C1_지방선거_comments.json"
LLM = "export/C1_지방선거_llm.json"
RECOUNT = "cache/recount/C1_지방선거.jsonl"

LEAD_CHARS = 1000        # export_bodies.py 와 같은 값을 쓴다
TOP_COMMENTS = 5         # 기사당 실을 댓글
TEXT_CAP = 220
COMMENT_ARTICLES = 320   # 반응 상위 몇 기사까지 댓글을 실을 것인가

# 분산도 색의 고정 눈금 - 사안마다 다시 재지 않는다. 사안별 백분위로 눈금을
# 잡으면 어떤 사안이든 절반은 모임, 절반은 갈림으로 칠해져 사안끼리 견줄 수
# 없다. 세 사안을 같은 모델(WeMM-Embedding-2B)로 잰 기사 분산도에서 정했다
# (2026-09-29):
#
#               p5     중앙    p95    같은 사안 무작위 댓글 쌍
#   지방선거   0.425  0.491  0.539   0.514
#   의대증원   0.450  0.503  0.547   0.531
#   배달수수료 0.445  0.507  0.555   0.553
#
# 양끝은 p5·p95 를 반올림, 기준은 중앙값을 반올림했다. 날값이라 사안 자체의
# 어휘 폭도 섞여 있다 - 배달수수료는 날값으로는 가장 갈렸지만 자기 사안 무작위
# 쌍 대비로는 가장 모였다(0.918 대 0.955). 모델을 바꾸면 눈금도 다시 정한다.
DISP_SCALE = {"lo": 0.44, "mid": 0.50, "hi": 0.55}


def parse_time(s):
    try:
        return datetime.strptime(s, "%a, %d %b %Y %H:%M:%S %z")
    except Exception:
        return None


def compose(title, body, lead=LEAD_CHARS):
    body = " ".join((body or "").split())
    return f"{(title or '').strip()}\n\n{body[:lead]}".strip()


def coords(texts, seed=42):
    """어휘 공간 -> 2D. 좌표를 만드는 유일한 자리."""
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    import umap

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                          min_df=3, max_features=300_000, sublinear_tf=True)
    X = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=100, random_state=seed)
    Z = normalize(svd.fit_transform(X))
    print(f"  TF-IDF {X.shape} -> SVD 100  설명분산 {svd.explained_variance_ratio_.sum():.1%}")

    return spread(Z, seed)


def spread(Z, seed=42):
    """고차원 벡터 -> 화면에 놓을 2D. TF-IDF 든 서버 임베딩이든 여기를 지난다.

    UMAP 을 PCA 1·2축에서 출발시킨다. UMAP 은 이웃을 지키는 데 강하지만(원공간
    이웃 10개 중 2D 에서도 이웃 0.48, PCA 2D 는 0.10) 방향에는 뜻이 없어 "왜
    오른쪽이냐"에 답할 수 없었다. 전역 배치는 알고리즘보다 초기화가 정한다
    (Kobak & Linderman 2021) - PCA 에서 출발하면 이웃 보존은 그대로(0.47~0.48)
    두고 가로가 PC1 을 따른다(순위상관 0.82~0.87). 세로와 PC2 는 시드에 따라
    0.44~0.68 이라 약하다(UMAP 은 같은 시드여도 병렬 실행이라 매번 조금 다르다).

    다만 그 방향에 이름을 붙여 화면에 적는 것은 그만뒀다(name_axes 참고).
    초기화는 남긴다 - 이웃 보존에 손해가 없고 시드마다 배치가 덜 흔들린다.

    반환: (좌표, PCA 점수). 예전엔 UMAP 의 주축을 가로로 눕혔는데, 그 회전을
    하면 PC 와의 정렬이 깨지므로 뺐다.
    """
    import numpy as np
    import umap
    from sklearn.decomposition import PCA

    P = PCA(2, random_state=seed).fit_transform(Z)
    init = P / np.abs(P).max(0) * 10      # UMAP 기본 초기화와 같은 크기로
    xy = umap.UMAP(n_neighbors=15, min_dist=0.12, metric="cosine", init=init,
                   random_state=seed).fit_transform(Z)
    xy = np.asarray(xy, dtype=float)

    # 동떨어진 작은 섬을 가장자리로 당긴다. 지방선거에서는 '모스 탄 입국' 기사
    # 몇 건이 나머지 99% 의 두 배 거리에 떨어져 화면을 세로로 늘렸다(지형이 위
    # 절반에 몰렸다). UMAP 에서 섬과 섬 사이 거리는 뜻이 없으므로, 1~99 백분위
    # 바깥으로 폭의 10% 까지만 두고 자른다 - 섬은 떨어진 채 가장자리에 남는다.
    q1, q99 = np.percentile(xy, 1, axis=0), np.percentile(xy, 99, axis=0)
    pad = (q99 - q1) * 0.10
    xy = np.clip(xy, q1 - pad, q99 + pad)

    lo, hi = xy.min(0), xy.max(0)
    span = (hi - lo).max()
    return (xy - lo) / span, P


def name_axes(xy, P, titles, tail=0.15, top=3):
    """화면 가로·세로 양끝 기사가 쓰는 말 - 진단용이라 화면에는 적지 않는다.

    각 축에서 양끝 15% 기사를 모아, 한쪽 끝 제목에 다른 쪽 끝보다 두드러지게
    많이 나오는 단어를 로그오즈로 뽑는다(지형 라벨과 같은 가중). 그 축이 PCA
    축을 얼마나 따르는지(align, 순위상관)도 같이 낸다.

    처음엔 이걸 화면 가장자리에 축 이름으로 적었다("장동혁·정원오·정청래 ◀ ▶
    사전투표율·오후·오전"). 그러나 PC1 변동의 90~94% 가 하위 사건 덩어리
    사이에서 나왔다 - 축이 아니라 "어느 사건인가" 꼬리표였다. 양끝이 같은
    속성의 반대값이 아니라 무관한 두 사건이라 가운데 자리에 뜻이 없고, 같은
    덩어리 안에서는 축 위치가 아무것도 말하지 않는다. 기사-댓글 CCA 1축도
    PC1 과 0.89 로 겹쳐(댓글이 기사 주제를 되풀이할 뿐) 반응 쪽 뜻도 없었다.
    빌드 로그에만 찍어 둔다.
    """
    import re
    import numpy as np
    from scipy.stats import spearmanr

    word = re.compile(r"[가-힣]{2,}")
    toks = [set(word.findall(t or "")) for t in titles]
    out = []
    for k, dim in enumerate(("x", "y")):
        o = np.argsort(xy[:, k])
        m = max(10, int(len(o) * tail))
        ends = {"lo": o[:m], "hi": o[-m:]}
        cnt = {s: Counter(w for i in idx for w in toks[i]) for s, idx in ends.items()}
        names = {}
        for s, other in (("lo", "hi"), ("hi", "lo")):
            scored = []
            for w, c in cnt[s].items():
                if c < 3:
                    continue
                p = (c + 1) / (m + 2)
                q = (cnt[other].get(w, 0) + 1) / (m + 2)
                scored.append((math.log(p / q) * math.sqrt(c), w))
            names[s] = [w for _, w in sorted(scored, reverse=True)[:top]]
        align = abs(float(spearmanr(xy[:, k], P[:, k]).correlation))
        out.append({"dim": dim, "lo": names["lo"], "hi": names["hi"],
                    "align": round(align, 2)})
    return out


def coords_from_npz(emb_path, bodies_path, urls, seed=42):
    """수업 서버가 만든 임베딩으로 좌표를 만든다.

    npz 의 keys 는 지금 URL 이 아니라 **임베딩에 넣은 텍스트**다. 그래서
    같은 텍스트로 뽑은 bodies_path 를 함께 받아 url <-> 텍스트를 잇는다.
    다음 번 내보내기에서 keys 가 URL 이 되면 그 경로도 그대로 받는다.

    반환: (좌표, 벡터, url 마스크). 벡터가 없는 기사는 지도에서 뺀다 -
    0벡터로 자리를 메우면 아무와도 안 닮은 점이 조용히 생긴다.
    """
    import numpy as np

    z = np.load(emb_path, allow_pickle=True)
    keys = [str(k) for k in z["keys"]]
    E = z["emb"].astype("float32")
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)

    if keys and keys[0].startswith("http"):
        vec_of = {k: E[i] for i, k in enumerate(keys)}
    else:
        with open(bodies_path, encoding="utf-8") as f:
            rows = json.load(f)
        by_text = {k: i for i, k in enumerate(keys)}
        vec_of = {}
        for r in rows:
            i = by_text.get(r["text"])
            if i is not None:
                vec_of[r["url"]] = E[i]

    mask = [u in vec_of for u in urls]
    Z = np.stack([vec_of[u] for u in urls if u in vec_of])
    print(f"  임베딩 {E.shape} · 좌표를 받은 기사 {len(Z)}/{len(urls)}")
    xy, P = spread(Z, seed)
    return xy, P, mask


def label_perspectives(articles, comments, llm, true_counts):
    """기사마다 관점과 사안 소속을 붙인다. 사안이 겹치면 표본이 많은 쪽을 쓴다."""
    from pipeline.perspectives import TOPICS, label_articles, select_topic

    persp, topics_of, pulled_of, sampled_of = {}, defaultdict(list), {}, {}
    for spec in TOPICS:
        sel = select_topic(articles, spec["keywords"])
        for a in sel:
            topics_of[a["url"]].append(spec["id"])
        labeled = label_articles(sel, comments, llm, true_counts,
                                 subject=set(spec["subject"]))
        for r in labeled:
            if r["n_sampled"] > sampled_of.get(r["url"], 0):
                sampled_of[r["url"]] = r["n_sampled"]
                persp[r["url"]] = r["perspective"]
                pulled_of[r["url"]] = r["pulled"]
    return persp, topics_of, pulled_of, sampled_of



def neighbourhood_checks(rows, topics, k=10):
    """지형이 무엇으로 갈라지는지 잰다. 화면이 이 숫자를 직접 말하게 한다.

    이웃 k개 중 같은 것의 비율을 기저율로 나눈다. 1.0 이면 무작위다. 사안은
    크게 뭉치고 관점은 거의 뭉치지 않는데, 그게 이 프로젝트의 요점이다 -
    어휘가 비슷한 기사가 서로 다른 관점의 댓글을 불러낸다.
    """
    import numpy as np
    from sklearn.neighbors import NearestNeighbors

    XY = np.array([[r["x"], r["y"]] for r in rows])
    idx = NearestNeighbors(n_neighbors=k + 1).fit(XY).kneighbors(XY)[1][:, 1:]

    out = {"k": k, "topics": [], "perspectives": []}
    for t in topics:
        mem = np.array([t["id"] in r["g"] for r in rows])
        if mem.sum() < 10:
            continue
        base = float(mem.mean())
        out["topics"].append({"name": t["name"], "n": int(mem.sum()),
                              "lift": round(float(mem[idx[mem]].mean() / base), 2)})

    for field, key in (("perspectives", "p"), ("clusters", "k")):
        P = [r.get(key) for r in rows]
        n_lab = sum(1 for p in P if p)
        if not n_lab:
            continue
        out.setdefault(field, [])
        for name, n in Counter(p for p in P if p).most_common(8):
            mem = np.array([p == name for p in P])
            nb = idx[mem]
            same = sum(1 for row in nb for j in row if P[j] == name)
            anylab = sum(1 for row in nb for j in row if P[j])
            lift = (same / anylab) / (n / n_lab) if anylab else 0.0
            out[field].append({"name": name, "n": int(n), "lift": round(lift, 2)})

    H = np.array([r["h"] for r in rows])
    dh = np.abs(H[idx] - H[:, None])
    rnd = np.abs(H[np.random.default_rng(0).permutation(len(H))][:, None] - H[:, None])
    out["time"] = {"neighbour_h": round(float(np.median(dh)), 1),
                   "random_h": round(float(np.median(rnd)), 1)}
    return out


def main(out_path="map_data.json", emb_path=None, bodies_path=None,
         lead_chars=LEAD_CHARS):
    from pipeline.events import load_true_counts
    from pipeline.perspectives import TOPICS

    with open(DATA, encoding="utf-8") as f:
        raw = json.load(f)
    articles = [a for a in raw["articles"] if a.get("url")]
    bodies = {}
    with open(BODIES, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            bodies[r["url"]] = r
    with open(COMMENTS, encoding="utf-8") as f:
        comments = json.load(f)
    with open(LLM, encoding="utf-8") as f:
        llm = json.load(f)
    true_counts = load_true_counts(RECOUNT)

    print(f"기사 {len(articles)}  본문 {sum(1 for a in articles if bodies.get(a['url'],{}).get('body'))}")

    persp, topics_of, pulled_of, sampled_of = label_perspectives(
        articles, comments, llm, true_counts)
    print(f"관점 붙은 기사 {len(persp)}")

    # 댓글 임베딩 군집. 없으면 그 층만 빠지고 나머지는 그대로 돈다.
    from pipeline import comment_clusters
    cc = comment_clusters.load()
    cc_near, cc_cent = {}, {}
    if cc:
        print(f"댓글 군집 {cc['k']}개 · 군집 붙은 기사 {len(cc['articles']):,}")
        cc_cent = comment_clusters.article_centroids()
        cc_near = comment_clusters.centroid_neighbors(centroids=cc_cent)
        print(f"댓글 무게중심 최근접 {len(cc_near):,}건")

    # 댓글이 서로 얼마나 다른 말을 했나 - 군집 이름표 대신 화면 색의 기본이
    # 되는 연속값. K=8 이름표는 실루엣이 평평해(0.042~0.045) 없는 경계를
    # 그리는 셈이었고, 사안 키워드는 다섯 개만 손으로 달아 확장이 안 된다.
    # 분산은 둘 다 아니다 - 댓글 쌍 사이 거리만으로 정하므로 범주도 키워드도
    # 없다(comment_clusters.article_dispersion 참고).
    cc_disp = comment_clusters.article_dispersion()
    print(f"댓글 반응 분산도 {len(cc_disp):,}건")

    if emb_path:
        urls = [a["url"] for a in articles]
        xy, P, mask = coords_from_npz(emb_path, bodies_path, urls)
        articles = [a for a, ok in zip(articles, mask) if ok]
        kind = f"{os.path.basename(emb_path)} → UMAP2"
        label = (f"수업 서버의 WeMM-Embedding-2B 로 임베딩한 "
                 f"제목 + 본문 앞 {lead_chars:,}자")
    else:
        texts = [compose(a.get("title"), bodies.get(a["url"], {}).get("body"),
                         lead_chars)
                 for a in articles]
        xy, P = coords(texts)
        kind = "tfidf-char_wb-2-4 → SVD100 → UMAP2"
        label = f"제목 + 본문 앞 {lead_chars:,}자의 글자 n-gram(2~4)"

    axes = name_axes(xy, P, [a.get("title", "") for a in articles])
    for ax in axes:
        print(f"  {ax['dim']}축  {'·'.join(ax['lo'])} ← → {'·'.join(ax['hi'])}"
              f"  (PC 정렬 {ax['align']})")

    by_url = defaultdict(list)
    for c in comments:
        by_url[c.get("article_url")].append(c)

    def top_comments(url):
        cs = sorted(by_url.get(url, []), key=lambda c: -c.get("likes", 0))
        out = []
        for c in cs[:TOP_COMMENTS]:
            t = " ".join((c.get("text") or "").split())
            out.append({"t": t[:TEXT_CAP] + ("…" if len(t) > TEXT_CAP else ""),
                        "l": c.get("likes", 0), "d": c.get("dislikes", 0)})
        return out

    order = sorted(articles, key=lambda a: -true_counts.get(a["url"], 0))
    with_comments = {a["url"] for a in order[:COMMENT_ARTICLES]}

    times = [parse_time(a["pubDate"]) for a in articles]
    t0 = min(t for t in times if t)
    rows = []
    for a, (x, y), t in zip(articles, xy, times):
        u = a["url"]
        hours = round((t - t0).total_seconds() / 3600, 2) if t else None
        if hours is None:
            continue
        rows.append({
            "x": round(float(x), 4), "y": round(float(y), 4),
            "h": hours,
            "r": true_counts.get(u, 0),
            "n": sampled_of.get(u, 0),
            "p": persp.get(u),
            "k": (cc["articles"].get(u, {}).get("top") if cc else None),
            # 댓글 군집 전체 분포 - 최빈값(k) 하나로는 기사-댓글 관계를 못 보여준다.
            "kp": (cc["articles"].get(u, {}).get("profile") if cc else None),
            "disp": (cc_disp.get(u, {}).get("disp") if u in cc_disp else None),
            "fp": (cc_disp.get(u, {}).get("far_pair") if u in cc_disp else None),
            "g": topics_of.get(u, []),
            "ti": a.get("title", ""),
            "s": a.get("source", ""),
            "j": (bodies.get(u, {}).get("journalist") or ""),
            "u": u,
            "c": top_comments(u) if u in with_comments else None,
        })
    rows.sort(key=lambda r: r["h"])

    # 댓글 무게중심이 가장 가까운 기사 - 이산 군집보다 정확한 '관계'.
    # 반드시 정렬 뒤에 인덱스를 매긴다. 정렬 전에 매기면 뒤섞인다.
    idx_of_url = {r["u"]: i for i, r in enumerate(rows)}
    for r in rows:
        near = cc_near.get(r["u"])
        if near:
            r["kn"] = [idx_of_url[v] for v in near if v in idx_of_url]

    # 댓글 반응 지형 - 기사 지형(x,y, 어휘 거리)과 나란한 두 번째 좌표(x2,y2,
    # 댓글 반응 거리). "기사는 어휘 거리로 가깝다/멀다를 재는데 댓글은 무슨
    # 기준이냐"는 질문에 범주(군집 이름 같다/다르다) 대신 이걸로 답한다 -
    # 댓글 무게중심을 같은 spread() 로 2D 에 편 것이다. 두 기사의 x2,y2 가
    # 가까우면 댓글 반응이 실제로 닮았다는 뜻이고, 이건 이산 라벨이 같냐보다
    # 훨씬 정확하다(이산 K=8 lift 1.28 대 연속 무게중심 lift 2.79, 09-16 검정).
    react_urls = [r["u"] for r in rows if r["u"] in cc_cent]
    react_base = None
    if len(react_urls) >= 20:
        import numpy as np

        M2 = np.stack([cc_cent[u] for u in react_urls])
        xy2, _ = spread(M2)
        for u, (x2, y2) in zip(react_urls, xy2):
            rows[idx_of_url[u]]["x2"] = round(float(x2), 4)
            rows[idx_of_url[u]]["y2"] = round(float(y2), 4)

        # 기준선 - '무작위 두 기사'의 댓글 반응 거리가 보통 얼마나 되는지.
        # 텍스트 이웃끼리의 거리 중앙값을 기준으로 쓰면 정의상 이웃의 절반은
        # 항상 '가깝다'가 되어 아무것도 말해주지 않는다(중앙값이니까). 그래서
        # lift 를 낼 때와 똑같이 무작위 기준선 대비로 잰다 - 1배 미만이면
        # 무작위보다 가깝다(반응도 닮았다), 1배 이상이면 무작위보다 멀다
        # (반응이 갈렸다).
        rng = np.random.default_rng(0)
        n = len(react_urls)
        i1 = rng.integers(0, n, 20000); i2 = rng.integers(0, n, 20000)
        XY2 = np.array([[rows[idx_of_url[u]]["x2"], rows[idx_of_url[u]]["y2"]]
                        for u in react_urls])
        react_base = round(float(np.median(np.linalg.norm(XY2[i1] - XY2[i2], axis=1))), 4)

        # 텍스트 이웃 전체에서, 반응 거리가 이 기준선보다 가까운 쌍이 몇 %인지.
        # 대부분(경험적으로 87%) 가깝게 나온다 - 텍스트 이웃은 이미 같은
        # 사안일 확률이 3.5~52배라, 같은 사안이면 댓글도 대충 비슷한 화제를
        # 다루기 때문이다(거친 상관). 반면 그 안에서 정확히 같은 관점까지
        # 일치하는 비율은 1.2~2.6배에 그친다(위 checks) - 거칠게는 닮아도
        # 세부 관점은 갈린다는 것이 이 프로젝트의 핵심이므로, 두 수치를
        # 같이 보여줘야 오해가 없다. 읽는 법 패널에서 이 값을 쓴다.
        from sklearn.neighbors import NearestNeighbors
        XY = np.array([[rows[idx_of_url[u]]["x"], rows[idx_of_url[u]]["y"]]
                       for u in react_urls])
        k = min(8, len(react_urls) - 1)
        nnI = NearestNeighbors(n_neighbors=k + 1).fit(XY).kneighbors(XY)[1][:, 1:]
        dpair = np.linalg.norm(XY2[nnI] - XY2[:, None, :], axis=2)
        react_close = round(float((dpair < react_base).mean()), 3)
        print(f"댓글 반응 지형 {len(react_urls):,}건 · 무작위 기준선 {react_base}"
              f" · 텍스트 이웃 중 더 가까운 비율 {react_close:.0%}")

    # 분산도 색 눈금은 고정값(DISP_SCALE)이다. 이 사안의 백분위는 색이 아니라
    # "이 사안 안에서 몇 %" 라는 글에만 쓴다.
    disp_vals = sorted(r["disp"] for r in rows if r["disp"] is not None)
    disp_stats = None
    if disp_vals:
        import numpy as np
        disp_stats = {
            "n": len(disp_vals),
            "lo": round(float(np.percentile(disp_vals, 5)), 4),
            "hi": round(float(np.percentile(disp_vals, 95)), 4),
            "median": round(float(np.percentile(disp_vals, 50)), 4),
            "scale": DISP_SCALE,
        }

    # 관점 목록은 전체 반응 순. 색을 이름에 고정하기 위해 여기서 한 번만 정한다.
    agg = Counter()
    for r in rows:
        if r["p"]:
            agg[r["p"]] += r["r"]

    payload = {
        "issue": {
            "keyword": raw.get("keyword", ""),
            "t0": t0.strftime("%Y-%m-%dT%H:%M"),
            "span_h": round(max(r["h"] for r in rows), 2),
            "n_articles": len(rows),
            "n_reaction": sum(true_counts.values()),
            "n_sampled": len(comments),
            "n_labeled": len(persp),
        },
        "space": {
            "kind": kind,
            "label": label,
            "lead_chars": lead_chars,
            "note": "가까울수록 비슷한 말을 쓴 기사. 입장이 같다는 뜻이 아니다.",
        },
        "perspectives": [{"name": k, "reaction": v} for k, v in agg.most_common()],
        "clusters": ([{"name": c["name"], "terms": c["terms"][:6],
                       "share": c["share"], "mean_likes": c["mean_likes"]}
                      for c in cc["clusters"]] if cc else []),
        "cluster_note": ({"k": cc["k"], "n_comments": cc["n_comments"],
                          "n_articles": len(cc["articles"])} if cc else None),
        "react": ({"n": len(react_urls), "base": react_base, "close_share": react_close}
                  if react_base is not None else None),
        "disp": disp_stats,
        "checks": neighbourhood_checks(rows, TOPICS),
        "topics": [{"id": t["id"], "name": t["name"], "blurb": t["blurb"]}
                   for t in TOPICS],
        "articles": rows,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{out_path}  {os.path.getsize(out_path)/1e6:.2f} MB")
    print(f"  관점 {len(agg)}  기간 {payload['issue']['span_h']:.0f}시간")
    for k, v in agg.most_common(8):
        print(f"    {k:14s} {v:7,}")


if __name__ == "__main__":
    # python -m pipeline.layout [out.json] [emb.npz] [bodies.json] [lead]
    a = sys.argv[1:]
    main(a[0] if a else "map_data.json",
         a[1] if len(a) > 1 else None,
         a[2] if len(a) > 2 else "export/C1_지방선거_bodies.json",
         int(a[3]) if len(a) > 3 else LEAD_CHARS)
