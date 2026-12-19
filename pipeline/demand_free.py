# -*- coding: utf-8 -*-
"""
요구 자유 추출 (LLM 대체 기준선, 12/06). 설계 docs/llm_unified_design_1206.md 2절의 req_what 을 문형으로 흉내낸다.
 - 요구 유형 7개 (낱말 사전) 를 쓰지 않는다. 요구 문형 (emotion_cats.DEMAND_CUES) 이 든 문장 = 요구 절.
 - 절에서 문형 낱말 · 조사를 지우고 TF-IDF (글자 2~3 gram) → KMeans 로 우리 자료에서 묶음을 만든다. 묶음 이름은 사람이 보고 짓는다 (승인 대상).
 - 이슈마다: 요구 몫 (전체 절) · 가장 큰 묶음 (잡다 뺌) · 그 몫 · 엔트로피 (= "누가 리드하나"의 기준선).
 CPU 만 씀 · 서버 · API 없음. (임베딩은 원격 서비스뿐이라 TF-IDF 로 대체. 임베딩이 가능해지면 같은 절로 다시 묶을 수 있음)
python pipeline/demand_free.py [k=16]  -> cache/landscape/demand_free.json · docs/demand_free_report.md
"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from emotion_cats import DEMAND_CUES
from demand_lex import SPLIT, CUE_RE

OUT = "cache/landscape/demand_free.json"; REP = "docs/demand_free_report.md"; K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
STRIP = re.compile("|".join(re.escape(c) for c in sorted(DEMAND_CUES, key=len, reverse=True)) + r"|[ㅋㅎㅠㅜ]+|[^0-9A-Za-z가-힣 ]")


def clauses(text):
    """요구 문형이 든 문장들 (너무 짧은 것 제외)."""
    out = []
    for s in SPLIT.split(text):
        s = s.strip(); m = CUE_RE.search(s)
        if len(s) >= 4 and m and "응원" not in s: out.append(s[max(0, m.start() - 25):m.end() + 6])   # 문형 직전 25자 + 문형 (무엇을 하라는지만 남김)
    return out


def core(s):
    return " ".join(STRIP.sub(" ", s).split())


def load():
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    F = members("main"); data = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        try: D, row, ref = MT.combine_h(ts)
        except (ValueError, FileNotFoundError): row = None   # 시각 파일 (SPLIT_DIR) 없는 컴퓨터: URL 첫 등장 기준 (중복 제거 같음)
        per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                u0 = x.get("u", "").split("?")[0]; i = u0 if row is None else row.get(u0)
                if i is None or i in per: continue
                per[i] = [" ".join(c["text"].split()) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for iss, urls in F[name].items():
            T = [t for u in urls for t in per.get(u if row is None else row.get(u), [])]
            if T: data[f"{name[:2]} · {iss}"] = T
    return data


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import MiniBatchKMeans
    data = load(); rec = []                                     # (이슈, 댓글 번호, 절)
    n = {k: len(v) for k, v in data.items()}
    for k, T in data.items():
        for j, t in enumerate(T):
            for c in clauses(t):
                if len(core(c)) >= 2: rec.append((k, j, c))
    print("댓글", sum(n.values()), "· 요구 절", len(rec), flush=True)
    V = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=5, sublinear_tf=True, max_features=60000)
    X = V.fit_transform([core(c) for _, _, c in rec])
    km = MiniBatchKMeans(K, random_state=1206, n_init=5, batch_size=4096).fit(X)
    lab = km.labels_; terms = np.array(V.get_feature_names_out())
    order = km.cluster_centers_.argsort(axis=1)[:, ::-1]
    cl = []
    for g in range(K):
        idx = np.where(lab == g)[0]
        sim = np.asarray(X[idx] @ km.cluster_centers_[g]).ravel()   # 중심과 가까운 절 (TF-IDF 는 L2 정규화라 내적 = 코사인 비슷)
        near = idx[np.argsort(-sim)][:5]
        coh = float(sim.mean() / np.linalg.norm(km.cluster_centers_[g]))   # 묶음 안 응집 (중심과의 평균 코사인)
        cl.append(dict(g=g, n=int(len(idx)), 응집=coh, 낱말=[t for t in terms[order[g][:10]]], 예=[rec[i][2] for i in near]))
    med = float(np.median([c["응집"] for c in cl]))
    for c in cl: c["잡다"] = bool(c["응집"] < 0.8 * med)                    # 응집이 중앙값의 0.8 배 미만 = 의미로 안 묶임 (조사 · 어미만 비슷). 기준은 임시, 승인 전
    bad = {c["g"] for c in cl if c["잡다"]}
    cl.sort(key=lambda c: -c["n"])
    per = defaultdict(set); cnt = defaultdict(Counter)           # 이슈 → 요구 있는 댓글, 묶음 → 댓글 수 (댓글 하나는 묶음마다 한 번)
    seen = defaultdict(set)
    for (k, j, c), g in zip(rec, lab):
        per[k].add(j)                                            # 요구 몫 = 잡다 묶음 포함 전체 절 기준
        if int(g) in bad: continue                               # 묶음 통계 (최대 묶음 · 엔트로피) 에서만 잡다 묶음을 뺌
        if (j, g) not in seen[k]: seen[k].add((j, g)); cnt[k][int(g)] += 1
    iss = {}
    for k in data:
        m = len(per[k]); tot = sum(cnt[k].values())
        p = np.array([v / tot for v in cnt[k].values()]) if tot else np.array([1.0])
        top = cnt[k].most_common(1)[0] if tot else (None, 0)
        iss[k] = dict(n=n[k], 요구있음=m, 요구몫=m / n[k], 최대묶음=top[0], 최대묶음몫=top[1] / tot if tot else None,
                      엔트로피=float(-(p * np.log(p)).sum()) if tot else None, 묶음={str(g): c for g, c in cnt[k].most_common()})
    json.dump(dict(k=K, 묶음=cl, 이슈=iss), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# 요구 자유 추출 (LLM 대체 기준선, 12/06)", "",
         f"`python pipeline/demand_free.py {K}`. 요구 문형 ({len(rec):,} 절) → 문형 낱말 지우고 TF-IDF (글자 2~3 gram) + KMeans k={K}. **유형 사전 안 씀.** 묶음 이름은 아직 없음 (사람이 짓고 D 번호 승인).", "",
         "응집 = 묶음 안 절과 중심의 평균 코사인. 중앙값의 0.8 배 미만은 '잡다' (조사 · 어미만 비슷해 묶인 것) 로 보고 묶음 통계에서만 뺌 (임시 기준, 승인 전). **잡다 묶음에도 진짜 요구가 많아 (예: 내란당 · 적당히 · 빨리 재판) 묶음 통계는 탐색용, 이슈 값으로 쓰지 않음**. '응원합니다' 오탐 (문형 '원합니다') 은 이 스크립트에서만 제외.", "", "## 묶음 (큰 순)", "", "| 묶음 | 절 수 | 응집 | 대표 글자 조각 | 가까운 예 |", "|---|---|---|---|---|"]
    for c in cl: L.append(f"| {c['g']}{' (잡다)' if c['잡다'] else ''} | {c['n']:,} | {c['응집']:.2f} | {' '.join(c['낱말'][:6])} | " + " / ".join(e.replace('|', '/')[:40] for e in c["예"][:3]) + " |")
    L += ["", "## 이슈별 (요구 몫 (전체 절) · 가장 큰 묶음 (잡다 뺌) · 몫 · 엔트로피)", "", "| 이슈 | 댓글 | 요구 있는 댓글 | 요구 몫 | 최대 묶음 | 최대 몫 | 엔트로피 |", "|---|---|---|---|---|---|---|"]
    for k, v in iss.items():
        L.append(f"| {k} | {v['n']:,} | {v['요구있음']:,} | {v['요구몫']:.1%} | {v['최대묶음']} | {('%.0f%%' % (100 * v['최대묶음몫'])) if v['최대묶음몫'] else '-'} | {('%.2f' % v['엔트로피']) if v['엔트로피'] is not None else '-'} |")
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT, REP)


if __name__ == "__main__":
    main()
