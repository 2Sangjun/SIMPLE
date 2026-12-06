# -*- coding: utf-8 -*-
"""
요구 절 묶음 (임베딩판, 12/06). demand_free.py 와 같은 절 (문형 든 문장) 을 TF-IDF 대신 bge-m3 (원격, 돈 0) 로 묶는다.
절 → 문형 낱말 지운 core → 임베딩 → KMeans. TF-IDF 판과 같은 틀 (응집 · 잡다 · 이슈별 엔트로피) 로 비교.
python pipeline/demand_free_embed.py [k=20]  -> cache/landscape/demand_free_embed.json · docs/demand_free_embed_report.md
"""
import json, os, sys, time, hashlib
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, requests
from dotenv import load_dotenv
import demand_free as DF

load_dotenv()
URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/embeddings"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
CACHE = "cache/landscape/demand_free_embed_vecs.npz"; OUT = "cache/landscape/demand_free_embed.json"; REP = "docs/demand_free_embed_report.md"


# 묶음 이름 (12/06 개발자 승인, D148). 묶음 번호는 K=20 · random_state=1206 · 캐시된 임베딩에서 고정.
NAMES = {2: "재투표", 19: "본투표", 6: "투표 독려 · 부정선거 반박", 17: "선거 잘 치르기", 7: "탄핵 · 해산", 5: "구속", 4: "수사 · 조사",
         0: "내란 처벌", 8: "극형 · 처단", 11: "복합 처벌 · 개혁", 12: "재판 재개", 13: "재판 재개", 14: "공정한 재판", 3: "특검",
         9: "북한 대응", 10: "상어 유인 · 구조", 15: "막연: 제대로 해라", 18: "막연: 국민 위해 일해라", 1: "막연: 그만해라", 16: "막연: 하지 마라 · 정도껏"}
VAGUE = {15, 18, 1, 16}
# 사전 7 유형 (emotion_cats.DEMAND_TYPES, 화면 요구 카드) 과의 대응 (12/06 정합성 점검 #3). 묶음 이름 → 가장 가까운 사전 유형, 없으면 '없음'.
# 사전의 해명·사과 · 체념·무관심 에 맞는 묶음은 없음 (체념은 요구 문형이 없어 이 절에 안 들어옴).
TYPE_NEAR = {"재투표": "재투표·무효", "탄핵 · 해산": "사퇴·파면", "구속": "처벌·구속", "내란 처벌": "처벌·구속", "극형 · 처단": "처벌·구속",
             "복합 처벌 · 개혁": "처벌·구속 + 대책·개선", "수사 · 조사": "규명·특검", "특검": "규명·특검", "북한 대응": "대책·개선",
             "상어 유인 · 구조": "대책·개선", "본투표": "없음 (투표 참여)", "투표 독려 · 부정선거 반박": "없음 (투표 참여)",
             "선거 잘 치르기": "없음 (투표 참여)", "재판 재개": "없음 (재판)", "공정한 재판": "없음 (재판)"}      # 내용 없는 촉구 → 이슈별 최대 묶음 · 엔트로피에서 뺌 (요구 몫에는 포함)


def embed(texts):
    uniq = sorted(set(texts)); old = {}
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True); old = dict(zip(z["t"].tolist(), z["v"]))
    need = [t for t in uniq if t not in old]; print("임베딩 필요", len(need), "/", len(uniq), flush=True)
    H = {"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}
    for i in range(0, len(need), 64):
        b = need[i:i + 64]
        for t in range(6):
            try:
                r = requests.post(URL, headers=H, timeout=120, json={"model": "BAAI/bge-m3", "input": b})
                if r.status_code == 200:
                    for x, e in zip(b, sorted(r.json()["data"], key=lambda d: d["index"])): old[x] = np.array(e["embedding"], dtype=np.float32)
                    break
                print("  ", r.status_code, r.text[:80], flush=True)
            except Exception as e: print("  다시", str(e)[:80], flush=True)
            time.sleep(3 * (t + 1))
        else: sys.exit("임베딩 실패 연속")
        if (i // 64) % 40 == 0: print("  ", i, flush=True)
    ks = list(old); np.savez(CACHE, t=np.array(ks, dtype=object), v=np.stack([old[k] for k in ks]))
    return old


def main():
    from sklearn.cluster import MiniBatchKMeans
    data = DF.load(); rec = []; n = {k: len(v) for k, v in data.items()}
    for k, T in data.items():
        for j, t in enumerate(T):
            for c in DF.clauses(t):
                if len(DF.core(c)) >= 2: rec.append((k, j, c))
    print("요구 절", len(rec), flush=True)
    E = embed([DF.core(c) for _, _, c in rec])
    X = np.stack([E[DF.core(c)] for _, _, c in rec]); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    km = MiniBatchKMeans(K, random_state=1206, n_init=5, batch_size=4096).fit(X); lab = km.labels_
    cl = []
    for g in range(K):
        idx = np.where(lab == g)[0]; C = km.cluster_centers_[g]; C = C / (np.linalg.norm(C) + 1e-9)
        sim = X[idx] @ C; near = idx[np.argsort(-sim)][:5]
        cl.append(dict(g=g, n=int(len(idx)), 응집=float(sim.mean()), 예=[rec[i][2] for i in near]))
    for c in cl: c["잡다"] = c["g"] in VAGUE; c["이름"] = NAMES[c["g"]]
    cl.sort(key=lambda c: -c["n"])
    # 주제 전용 표시: 한 묶음 이름의 절이 90% 넘게 한 주제 (특검 · 북한 · 지방) 에서 나오면 '주제 전용' (이슈 비교 때 주의)
    by = defaultdict(Counter); bi = defaultdict(Counter)
    for (k, j, c), g in zip(rec, lab): by[NAMES[int(g)]][k.split(" · ")[0]] += 1; bi[NAMES[int(g)]][k] += 1
    top = lambda t: t.most_common(1)[0][0] if t.most_common(1)[0][1] / sum(t.values()) > 0.9 else None
    only = {nm: (top(bi[nm]).split(" · ", 1)[1] + " (이슈)") if top(bi[nm]) else (top(by[nm]) + " (주제)") for nm in by if top(bi[nm]) or top(by[nm])}
    for c in cl: c["주제전용"] = only.get(c["이름"])
    # 이슈별 값은 모두 '댓글' 단위 (12/06 정합성 점검 #4 · #5): 한 댓글이 여러 이름에 들 수 있음
    dem = defaultdict(set); con = defaultdict(set); has = defaultdict(lambda: defaultdict(set))
    for (k, j, c), g in zip(rec, lab):
        dem[k].add(j)
        if int(g) in VAGUE: continue
        con[k].add(j); has[k][NAMES[int(g)]].add(j)
    names = sorted({NAMES[g] for g in NAMES if g not in VAGUE}); iss = {}
    for k in data:
        m = len(con[k]); sh = sorted(((nm, len(js) / m) for nm, js in has[k].items()), key=lambda x: -x[1]) if m else []
        cnt = np.array([len(js) for js in has[k].values()], float); p = cnt / cnt.sum() if cnt.sum() else np.array([1.0])
        iss[k] = dict(n=n[k], 요구몫=len(dem[k]) / n[k], 요구댓글=len(dem[k]), 내용요구댓글=m, 막연만몫=1 - m / len(dem[k]) if dem[k] else None,
                      상위=[[nm, v] for nm, v in sh[:3]], 상위1몫=sh[0][1] if sh else None,
                      흩어짐=float(-(p * np.log(p)).sum() / np.log(len(names))) if m else None)   # 0 = 한 가지만 · 1 = 모든 이름에 고르게
    json.dump(dict(k=K, 묶음=cl, 이슈=iss, 이름수=len(names), 사전유형=TYPE_NEAR), open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tot = sum(c["n"] for c in cl); jd = sum(c["n"] for c in cl if c["잡다"])
    L = ["# 요구 내용 묶음 - 임베딩 (bge-m3) 판 (12/06)", "",
         f"`python pipeline/demand_free_embed.py {K}`. 요구 문형이 든 절 {len(rec):,} 개를 임베딩으로 묶고 이름을 붙임 (D148, 12/06 승인). 12 · 13 은 '재판 재개' 하나.",
         f"- **막연** 4 묶음 (제대로 해라 · 국민 위해 일해라 · 그만해라 · 하지 마라) = 무엇을 하라는지 내용이 없는 촉구, 절의 {jd/tot:.0%}. 아래 이슈별 '무엇을 요구하나' 에서 뺀다.",
         "- **전용** = 그 이름의 절이 90% 넘게 한 이슈 (또는 한 주제) 에서 나옴. 이슈끼리 견줄 때 그 이슈에만 있는 요구라는 뜻.",
         "- 이슈별 숫자는 모두 **댓글 단위**. '문형 요구 몫' = 요구 문형이 든 댓글 / 전체 댓글 (화면의 '유형 요구 몫' 과 다름, 유형 낱말이 없어도 셈).", "",
         "| 묶음 | 이름 | 절 | 응집 | 전용 | 가까운 사전 유형 | 중심 가까운 절 |", "|---|---|---|---|---|---|---|"]
    for c in cl: L.append(f"| {c['g']}{' (막연)' if c['잡다'] else ''} | {c['이름']} | {c['n']:,} | {c['응집']:.2f} | {c['주제전용'] or ''} | {TYPE_NEAR.get(c['이름'], '')} | " + " / ".join(e.replace('|', '/')[:40] for e in c["예"][:3]) + " |")
    L += ["", "## 이슈별: 무엇을 요구하나 (댓글 단위)", "",
          f"- 가장 많은 요구 몫 = 내용 있는 요구 댓글 중 그 이름이 든 댓글 몫 (한 댓글이 여러 이름에 들 수 있어 합이 100% 를 넘을 수 있음).",
          f"- 흩어짐 0 ~ 1 = 요구가 이름 {len(names)} 개에 얼마나 고르게 퍼졌나 (0 = 한 가지만, 1 = 모두 같은 몫). 이름 수로 나눈 엔트로피.", "",
          "| 이슈 | 문형 요구 몫 | 요구 댓글 중 막연만 | 가장 많은 요구 | 2 · 3 위 | 흩어짐 |", "|---|---|---|---|---|---|"]
    pc = lambda v: "-" if v is None else f"{100 * v:.0f}%"
    for k, v in iss.items():
        t = v["상위"]
        L.append(f"| {k} | {v['요구몫']:.1%} | {pc(v['막연만몫'])} | {t[0][0] + ' ' + pc(t[0][1]) if t else '-'} | {' · '.join(f'{a} {pc(b)}' for a, b in t[1:])} | {('%.2f' % v['흩어짐']) if v['흩어짐'] is not None else '-'} |")
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("저장", OUT, REP, "막연 몫", round(jd / tot, 2), "주제 전용", only)


if __name__ == "__main__":
    main()
