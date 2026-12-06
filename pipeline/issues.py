# -*- coding: utf-8 -*-
"""
쟁점 - 지도 각도를 이름 있는 범주로. 옛 각도(떠난 방향 PCA 두 축)는 축에 이름이 없고 주제 · 렌즈마다 바뀌어 읽히지 않았다.

    쟁점 = 주제마다 기사가 키워드에서 떠난 방향 w = x - o (단위 벡터)를 구면 k-평균으로 묶은 것 (bge-m3)
    k    = 5 ~ 8 가운데 (bge ↔ qwen 일치 ARI + 씨앗 바꿈 일치 ARI) 가 가장 큰 것 - 모델 · 씨앗을 바꿔도 같은 묶음
           KFIX 는 점검으로 고른 k (특검 10). 의미 점검 = experiments/issues/k_meaning.py (끼어든 제목 · 이름으로 다시 나누기, 다른 모델이 판정)
    차례 = 둘레에서 이웃한 쟁점끼리 닮게 (묶음 가운데 cos 합이 가장 큰 원형 차례, k ≤ 10 이라 전부 본다).
           기사의 두 번째로 가까운 쟁점이 둘레 이웃인 몫 77 ~ 92% (무작위 29 ~ 40%) - 이웃이 닮은 차례다.
    이음매 = 가장 다른 이웃 쌍(가운데 cos 가 가장 작은)을 12시에 둔다 - 거기서 시계 방향으로 하나의 띠로 읽힌다.
    틈   = 이웃 쟁점 가운데 cos (nb) - 화면이 틈 각도를 (1 - cos) 에 비례해 준다 (닮으면 붙고, 다르면 벌어진다).
    기울기 = 부채꼴 안 각도. 기사마다 cos(u, 시계 방향 이웃) - cos(u, 반시계 방향 이웃) 을 |기울기| 98% 로 나눠 0 ~ 1 (gl, 18차부터 순위 대신 값).
           가장자리 = 옆 쟁점에 걸친 기사, 가운데 = 어느 쪽으로도 기울지 않은 기사. 시간은 각도에 쓰지 않는다 (재생으로 본다).
    이름 = LLM 이 주제마다 한 번, 묶음마다 고루 고른 제목 12개 (MMR, spread_pick) · 유독 많은 제목 말을 보고 짓는다 (cache/issues/{주제}.json).
           묶음이 같으면 (기사 url 목록이 같으면) 다시 부르지 않는다. 비용은 기사 · 댓글 수가 아니라 쟁점 수에 비례 (주제당 1회).
    점검: experiments/issues/issue_check.py

    python pipeline/issues.py      # 세 주제 쟁점 묶기 · 이름 짓기만 (map_spread_data.py 도 읽을 때 부른다)
"""
import hashlib, itertools, json, os, re, time
from collections import Counter

import numpy as np
try: import orcost
except ImportError: from pipeline import orcost

MODEL = "qwen/qwen3-235b-a22b-2507"
KS = range(5, 9)
KFIX = {"특검": 10, "부캉이": 8}      # 점검으로 고른 k (experiments/issues/k_check.py · k_meaning.py) - 특검 10: 80% 표본 일치 0.89 (8 은 0.80), 이름만 보고 다시 나누기 74% · kappa 0.72 (8 은 69% · 0.65). 부캉이 8: 다시 나누기 64% · 0.60 (5 는 57% · 0.48), 거르기 뒤 기준이 5 를 골라 3/5 가 묶음 약함이라 고정
CACHE = "cache/issues"
unit = lambda V: V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def skm(U, k, seed=0):
    from sklearn.cluster import KMeans
    return KMeans(k, n_init=20, random_state=seed).fit(U).labels_        # 단위 벡터에서 유클리드 k-평균 = 구면 (cos)


def group(U, UQ, ks=KS):
    """U = bge 떠난 방향, UQ = qwen 떠난 방향 (없는 행 NaN) -> 묶음 번호(둘레 차례), k, 점검 값"""
    from sklearn.metrics import adjusted_rand_score as ari
    ok = np.isfinite(UQ[:, 0]); best = None
    for k in ks:
        lb = skm(U, k); s = ari(lb[ok], skm(UQ[ok], k)) + ari(lb, skm(U, k, 7))
        if best is None or s > best[0]: best = (s, k, lb, ari(lb[ok], skm(UQ[ok], k)), ari(lb, skm(U, k, 7)))
    _, k, lb, aq, asd = best
    C = unit(np.array([U[lb == c].mean(0) for c in range(k)])); S = C @ C.T
    order = max(((0,) + p for p in itertools.permutations(range(1, k))), key=lambda o: sum(S[o[i], o[(i + 1) % k]] for i in range(k)))
    pos = {c: j for j, c in enumerate(order)}
    return np.array([pos[c] for c in lb]), k, {"ari_qwen": round(float(aq), 2), "ari_seed": round(float(asd), 2)}


def spread_pick(U, idx, n, lam=0.5):
    """고루 n 개 (MMR) - 묶음 가운데에 가까우면서 이미 고른 제목과 겹치지 않게. 가운데 12 는 같은 이야기 다른 언론사가 16 ~ 25% 쌍,
    고루 12 는 5 ~ 13%. 이름으로 다시 나누기는 같거나 조금 낫다 (42/68/62% -> 43/69/65%), 24 개로 늘려도 나아지지 않는다 (experiments/issues/title_pick.py)"""
    cen = unit(U[idx].mean(0)[None])[0]; sim = U[idx] @ cen
    ch = [int(np.argmax(sim))]; mx = U[idx] @ U[idx[ch[0]]]
    while len(ch) < min(n, len(idx)):
        sc = lam * sim - (1 - lam) * mx; sc[ch] = -9; j = int(np.argmax(sc)); ch.append(j); mx = np.maximum(mx, U[idx] @ U[idx[j]])
    return idx[ch]


def describe(A, U, g, k, nouns, kw):
    """묶음마다 고루 고른 대표 제목 12개 · 유독 많은 제목 말 8개"""
    tw = [Counter(set(w for w in nouns(a["ti"]) if w not in kw)) for a in A]; allw = Counter()
    for c in tw: allw.update(c)
    out = []
    for c in range(k):
        idx = np.where(g == c)[0]; cw = Counter()
        for i in idx: cw.update(tw[i])
        lift = sorted(((w, m * np.log((m / len(idx)) / ((allw[w] + 1) / len(A)))) for w, m in cw.items() if m >= 3), key=lambda x: -x[1])[:8]
        near = spread_pick(U, idx, 12)
        out.append({"n": int(len(idx)), "words": [w for w, _ in lift], "titles": [" ".join(A[i]["ti"].split())[:90] for i in near]})
    return out


def ask(name, keyword, desc):
    if os.getenv("NO_LLM") == "1":      # LLM 없이: 이름 = 유독 많은 제목 말 둘, 설명 = 대표 제목 앞부분 (연기 시험 · 크레딧이 없을 때)
        return [{"name": " · ".join(d["words"][:2]) or f"묶음 {c}", "desc": (d["titles"][0] if d["titles"] else "")[:25]} for c, d in enumerate(desc)], {}, "(NO_LLM)"
    import requests
    from dotenv import load_dotenv
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")
    blocks = "\n\n".join(f"[묶음 {c}] 기사 {d['n']}건 · 유독 많은 제목 말: {', '.join(d['words'])}\n" + "\n".join("- " + t for t in d["titles"]) for c, d in enumerate(desc))
    prompt = (f"뉴스 키워드 '{keyword}'로 모은 기사들을, 키워드에서 어느 쪽 이야기로 벗어났는지에 따라 {len(desc)}개 묶음으로 나눴다. "
              "묶음마다 대표 제목과 유독 많은 말을 보여 준다.\n\n" + blocks + "\n\n"
              "묶음마다 이름을 지어라. 규칙:\n"
              f"- name: 그 묶음이 다루는 하위 사안을 가리키는 2~10자 한국어 명사구. 키워드 '{keyword}' 자체는 쓰지 말 것. 묶음끼리 이름이 겹치거나 비슷하지 않게, 서로 무엇이 다른지가 드러나게.\n"
              "- desc: 무엇에 관한 기사들인지 25자 안팎 한 줄.\n"
              "- 평가 · 판단 · 정치적 수식은 넣지 말고 사실 기술만.\n"
              '출력은 JSON 하나만: {"issues": [{"id": 0, "name": "...", "desc": "..."}, ...]}')
    for t in range(5):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json={"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                    "response_format": {"type": "json_object"}, "usage": {"include": True}}, timeout=180)
            if r.status_code == 200:
                j = r.json(); orcost.log(j, MODEL); txt = j["choices"][0]["message"]["content"]
                got = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])["issues"]
                got = {int(x["id"]): x for x in got}
                if set(got) == set(range(len(desc))):
                    return [{"name": got[c]["name"].strip(), "desc": got[c]["desc"].strip()} for c in range(len(desc))], j.get("usage", {}), prompt
        except Exception as e: print("  이름 다시", e, flush=True)
        time.sleep(2 ** t)
    raise RuntimeError(f"{name}: 쟁점 이름을 못 받았다")


def name_branches(name, keyword, A, U, tree, top_rot, leaf_names):
    """가지(트리 가운데 노드) 이름 (10/29) - 잎 이름과 같은 모델 · 규칙으로, 주제마다 한 번. 그 전에는 c-TF-IDF 말 둘 ("대통령 · 선관위") 이라
    "선관위 · 대통령" 과 "대통령 · 선관위" 가 다른 가지인 것처럼 읽기 어려웠다. 넣는 것 = 아래 갈래 이름 · 유독 많은 제목 말 · 가지 가운데에 가까운 제목 5.
    트리 · 잎 이름이 같으면 캐시. -> {노드 번호: {name, desc}}"""
    import requests
    from dotenv import load_dotenv
    N = tree["nodes"]; leaf_of = np.array(tree["leaf"]); lname = {nid: leaf_names[c] for c, nid in enumerate(top_rot)}
    inner = [nd for nd in N if nd.get("parent") is not None and nd.get("kids") and nd["id"] not in lname]
    if not inner: return {}
    def leaves(nid): return [nid] if nid in lname or not N[nid].get("kids") else [x for k in N[nid]["kids"] for x in leaves(k)]
    def kid_lab(k): return lname.get(k) or f"가지 {k}"
    blocks = []
    for nd in inner:
        idx = np.where(np.isin(leaf_of, leaves(nd["id"])))[0]
        c = U[idx].mean(0); near = idx[np.argsort(-(U[idx] @ c))[:5]]
        blocks.append(f"[가지 {nd['id']}] 기사 {len(idx)}건 · 아래 갈래: {' / '.join(kid_lab(k) for k in nd['kids'])} · 유독 많은 제목 말: {', '.join(nd.get('words') or [])}\n" +
                      "\n".join("- " + " ".join(A[i]["ti"].split())[:90] for i in near))
    sig = hashlib.sha1(json.dumps([MODEL, [[nd["id"], nd["kids"]] for nd in inner], lname], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    path = f"{CACHE}/{name}_branches.json"
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if old.get("sig") == sig: return {int(k): v for k, v in old["names"].items()}
    if os.getenv("NO_LLM") == "1": return {}          # LLM 없이: 가지 이름은 제목 말로 둔다
    prompt = (f"뉴스 키워드 '{keyword}'로 모은 기사를 트리로 나눴다. 잎(가장 아래 갈래)에는 이미 이름이 있다. 가운데 가지마다 아래 갈래 이름 · 유독 많은 제목 말 · 대표 제목을 보여 준다.\n\n"
              + "\n\n".join(blocks) + "\n\n가지마다 이름을 지어라. 규칙:\n"
              f"- name: 아래 갈래들을 함께 묶는 상위 사안을 가리키는 2~10자 한국어 명사구. 키워드 '{keyword}' 자체는 쓰지 말 것. 아래 갈래 이름을 그대로 쓰지 말 것. 같은 부모 아래 가지끼리 무엇이 다른지가 드러나게.\n"
              "- desc: 무엇에 관한 기사들인지 25자 안팎 한 줄.\n- 평가 · 판단 · 정치적 수식은 넣지 말고 사실 기술만.\n"
              '출력은 JSON 하나만: {"branches": [{"id": 3, "name": "...", "desc": "..."}, ...]}')
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY"); want = {nd["id"] for nd in inner}
    for t in range(5):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json={"model": MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "response_format": {"type": "json_object"}, "usage": {"include": True}}, timeout=180)
            if r.status_code == 200:
                j = r.json(); orcost.log(j, MODEL); txt = j["choices"][0]["message"]["content"]
                got = {int(x["id"]): {"name": x["name"].strip(), "desc": x["desc"].strip()} for x in json.loads(txt[txt.index("{"):txt.rindex("}") + 1])["branches"]}
                if want <= set(got):
                    got = {k: v for k, v in got.items() if k in want}
                    json.dump({"sig": sig, "model": MODEL, "names": got, "usage": j.get("usage", {}), "prompt": prompt}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                    print(f"  {name} 가지 이름 ({MODEL}) {len(got)}개 · 토큰 {j.get('usage', {})}", flush=True)
                    return got
        except Exception as e: print("  가지 이름 다시", e, flush=True)
        time.sleep(2 ** t)
    print(f"  {name}: 가지 이름을 못 받았다 - 제목 말로 둔다", flush=True); return {}


def issues(name, keyword, A, X, XQ, tsel, nouns, kw):
    """A = 기사 (u · ti), X = bge 본문 벡터, XQ = qwen 본문 벡터 (못 본 것 NaN), tsel = 제목에 키워드.
    -> (기사마다 쟁점 번호(둘레 차례), {k, names, desc, n, words, nb, ari_qwen, ari_seed, model}, 기사마다 기울기 순위 0 ~ 1)"""
    o = X[tsel].mean(0); o /= np.linalg.norm(o); U = unit(X - o)
    okq = np.isfinite(XQ[:, 0]); oq = np.nan_to_num(XQ)[tsel & okq].mean(0); oq /= np.linalg.norm(oq)
    UQ = np.where(okq[:, None], unit(np.nan_to_num(XQ) - oq), np.nan)
    tree = None
    if os.getenv("TREE", "1") != "0":
        # 쟁점 = 트리의 맨 위 층 (issue_tree.py, 10/26 결정 - k 를 손으로 고르지 않는다). 트리는 기사 · 문턱이 같으면 캐시
        import issue_tree as IT
        from sklearn.metrics import adjusted_rand_score as ari
        tsig = hashlib.sha1(json.dumps([[a["u"] for a in A], IT.P, 2]).encode()).hexdigest(); tp = f"{CACHE}/{name}_tree.json"
        try: old_t = json.load(open(tp, encoding="utf-8")) if os.path.exists(tp) else {}
        except ValueError: old_t = {}                                     # 쓰다 만 캐시 - 다시 만든다
        if old_t.get("sig") == tsig: tree = old_t["tree"]
        else:
            t0_ = time.time(); full = IT.build(U, [a["ti"] for a in A], [a.get("h") for a in A]); IT.describe(full, A, nouns, kw)
            tree = dict(IT.compact(full), leaf=full["leaf"].tolist(), g=full["g"].tolist(), unit=full["unit"].tolist(), sec=round(time.time() - t0_, 1))
            os.makedirs(CACHE, exist_ok=True); json.dump({"sig": tsig, "tree": tree}, open(tp + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(tp + ".tmp", tp)
            print(f"  {name} 쟁점 트리: 사건 {tree['n_units']} · 노드 {len(tree['nodes'])} · 잎 {sum(1 for x in tree['nodes'] if x.get('leaf'))} · 맨 위 {len(tree['top'])} · {tree['sec']}초", flush=True)
        g = np.array(tree["g"]); k = len(tree["top"]); okq = np.isfinite(UQ[:, 0])
        chk = {"tree": True, "ari_qwen": round(float(ari(g[okq], skm(UQ[okq], k))), 2), "ari_seed": None}
    else:
        g, k, chk = group(U, UQ, [KFIX[name]] if name in KFIX else KS)
    sig = hashlib.sha1(json.dumps([sorted(A[i]["u"] for i in np.where(g == c)[0]) for c in range(k)]).encode()).hexdigest()
    os.makedirs(CACHE, exist_ok=True); path = f"{CACHE}/{name}.json"
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    desc = describe(A, U, g, k, nouns, kw)
    if old.get("sig") == sig: names = old["names"]
    else:
        names, usage, prompt = ask(name, keyword, desc)
        json.dump({"sig": sig, "model": MODEL, "names": names, "usage": usage, "desc": desc, "prompt": prompt}, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  {name} 쟁점 이름 ({MODEL}) 토큰 {usage}", flush=True)
    # 이음매 - 가장 다른 이웃 쌍 사이에서 시작 (이름 캐시는 돌리기 전 차례로 남는다)
    C = unit(np.array([U[g == c].mean(0) for c in range(k)])); nb = np.array([C[c] @ C[(c + 1) % k] for c in range(k)])
    s0 = (int(np.argmin(nb)) + 1) % k; rot = lambda L: [L[(c + s0) % k] for c in range(k)]
    g = (g - s0) % k; C = C[rot(list(range(k)))]; nb = rot(list(nb)); names = rot(names); desc = rot(desc)
    # 기울기 - cos(u, 시계쪽 이웃 중심) − cos(u, 반시계쪽 이웃 중심) 의 값 그대로 (17차, 순위였던 것). 이 주제 |기울기| 98백분위로 나눠 −1 ~ 1 -> 0 ~ 1
    #   순위는 옆 쟁점에 걸친 기사가 없어도 가장자리를 채웠다. 값이면 가장자리가 빈 것 = 걸친 기사가 없다
    lean = np.array([U[i] @ C[(g[i] + 1) % k] - U[i] @ C[(g[i] - 1) % k] for i in range(len(g))])
    # 별자리 지도 (11/03, /v2) - 기사마다 쟁점 가운데마다 cos (둘레 차례). 화면이 RadViz 식으로 각도를 정한다 (D32 τ)
    sim_of = np.round(U @ C.T, 3)
    gl = 0.5 + 0.5 * np.clip(lean / max(float(np.quantile(np.abs(lean), 0.98)), 1e-9), -1, 1)
    # 판정 - 묶음 약함(여러 이야기) · 이름 약함(다시 지음) · 통과 (pipeline/issue_audit.py). AUDIT=0 이면 건너뛴다
    au = None
    if os.getenv("AUDIT", "1") != "0":
        import issue_audit
        # 트리 쟁점의 안정성은 트리 자신의 검정으로 (부모를 Ward 로 다시 자른 Jaccard). k-평균 되묶기는 크기가 고르지 않은 갈래를 재현하지 못해 거의 다 '흔들림'이 된다
        jt = rot([tree["nodes"][t].get("stab", 1.0) for t in tree["top"]]) if tree is not None else None
        au = issue_audit.audit(name, keyword, A, U, g, k, names, jac=jt); names = [{"name": x["name"], "desc": x["desc"]} for x in au]
        for x in au: x["v"] = issue_audit.tier(x)
    meta = dict(k=k, names=[x["name"] for x in names], desc=[x["desc"] for x in names], n=[d["n"] for d in desc], words=[d["words"][:5] for d in desc],
                nb=[round(float(x), 3) for x in nb], sim=[[round(float(x), 2) for x in r] for r in C @ C.T], model=MODEL, audit=[dict({q: x[q] for q in ("v", "jac", "intr", "rec")}, rec2=x.get("rec2", x["rec"])) for x in au] if au else None,
                split=umbrella(keyword, [a["ti"] for a, t in zip(A, tsel) if t], [int(x) for x, t in zip(g, tsel) if t]), **chk)
    meta["sim_of"] = sim_of.tolist()
    if tree is not None:
        # 트리 - 맨 위 층 차례가 이음매 돌리기(s0)로 바뀌었으니 top 도 같이 돌린다. 기사마다 잎은 map_spread_data 가 gt 로 싣는다
        bn = name_branches(name, keyword, A, U, tree, rot(tree["top"]), meta["names"]) if os.getenv("BRNAME", "1") != "0" else {}
        nodes = [dict(nd, **bn[nd["id"]]) if nd["id"] in bn else nd for nd in tree["nodes"]]
        meta["tree"] = {"nodes": nodes, "top": rot(tree["top"]), "params": tree["params"], "n_units": tree["n_units"]}
        # 시간 따라 (D27 · D28, 11/03) - 창마다 같은 트리를 어디서 자르나 · 갈라짐 · 합쳐짐 (issue_tree.over_time, 무료 · 주제당 수 초)
        if os.getenv("TREE_TIME", "1") != "0": meta["tree"]["time"] = IT.over_time(U, [a.get("h") for a in A], tree)
        meta["unit_of"] = tree["unit"]      # 기사마다 사건 번호 (같은 사건 받아쓰기 묶음) - 화면의 급변 구간 사건 표시
        meta["leaf_of"] = tree["leaf"]      # sim = 쟁점 가운데끼리 cos (둘레 차례) - 이웃 아닌 닮은 쌍을 화면이 잇는다
    return g, meta, gl


SPLIT_STOP = set("종합 속보 단독 오늘 이번 지난 관련 대한 위한 역대 전국동시 첫날 이틀간 뜨거운 해당 별도 일반".split())


def umbrella(keyword, titles, groups=None, each=0.05, show=0.02, conc=0.5):
    """넓은 키워드 (D08) - 제목에서 키워드 바로 앞에 붙는 말이 둘 이상 (제목 기사의 5% 이상씩) 이고, **그 말들이 서로 다른 쟁점 잎에 몰려 있으면**
    키워드가 여러 사건을 덮는 이름이다 (특검: '선관위' 0.17 → 잎 14 에 0.65 · '조작기소' 0.15 → 잎 8 에 0.91).
    10/29 전에는 몫만 봐서 한 사건의 꾸밈말에도 켜졌다 (한파: '대부분 지역 한파' 0.27 · '곳곳' - 둘 다 같은 잎 · 선관위 특검: '대통령' · '주진우' - 같은 잎).
    groups = 그 제목 기사들의 쟁점 번호 (없으면 몫만 본다). 몰림 = 그 말이 든 기사 가운데 가장 많은 잎의 몫 ≥ conc. 무료.
    -> None | {"mods": [[말, 몫, 잎, 몰림]...], "suggest": ["말 키워드", ...]} - 수집 화면이 '더 좁은 키워드로 나누기'를 권한다"""
    if not titles: return None
    hit = {}
    for i, ti in enumerate(titles):
        for w in set(m.group(1) for m in re.finditer(r"([가-힣A-Za-z]{2,})[\s‘'\"·]*" + re.escape(keyword), ti)):
            if w not in SPLIT_STOP and w != keyword: hit.setdefault(w, []).append(i)
    mods = []
    for w, ix in sorted(hit.items(), key=lambda x: -len(x[1])):
        f = len(ix) / len(titles)
        if f < show: break
        if groups is None: mods.append([w, round(f, 3), None, None]); continue
        top, n = Counter(groups[i] for i in ix).most_common(1)[0]
        mods.append([w, round(f, 3), int(top), round(n / len(ix), 2)])
    big = [m for m in mods if m[1] >= each and (groups is None or m[3] >= conc)]
    if len({m[2] for m in big}) < 2 if groups is not None else len(big) < 2: return None
    keep = [m for m in mods if groups is None or m[3] >= conc]
    return {"mods": [m[:2] for m in keep], "leaf": [m[2] for m in keep], "suggest": [f"{m[0]} {keyword}" for m in keep]}


def toward(X, E, g, k, tsel, ref=None):
    """댓글 · 답글 판의 각도 - 글이 지도의 어느 쟁점 이야기인가 (내용으로, LLM 없음).
    점수 s_c = e . C_c (C_c = 쟁점 c 기사들이 키워드에서 떠난 방향 평균, 둘레 차례) 를 쟁점마다 표준화 (ref = 댓글의 (평균, 표준편차) - 답글도 댓글 기준).
    -> 쟁점 번호 (못 본 글 -1), 확신 = 1위 - 2위 점수 차, 기울기 = 시계 이웃 점수 - 반시계 이웃 점수, (평균, 표준편차)
    점검 (experiments/issues/reaction_issue_check_e.py · reaction_issue_conf.py): bge ↔ qwen 같은 쟁점 0.49 ~ 0.54 (아무 짝 0.13 ~ 0.17),
    확신 0.3 넘는 댓글(56%)만 0.60 ~ 0.65. 짧은 말 · 욕은 어느 쟁점으로도 확신이 낮다. 자기 기사 쟁점에 놓이는 댓글 19 ~ 31%."""
    o = X[tsel].mean(0); o /= np.linalg.norm(o); U = unit(X - o)
    C = unit(np.array([U[g == c].mean(0) for c in range(k)])); S = np.nan_to_num(E) @ C.T
    mu, sd = ref if ref is not None else (S.mean(0), S.std(0)); Z = (S - mu) / sd
    top = np.argmax(Z, 1); srt = np.sort(Z, 1); mg = srt[:, -1] - srt[:, -2]
    lean = Z[np.arange(len(Z)), (top + 1) % k] - Z[np.arange(len(Z)), (top - 1) % k]
    top[~np.isfinite(E[:, 0])] = -1
    return top, mg, lean, (mu, sd)


if __name__ == "__main__":
    import sys, warnings
    warnings.filterwarnings("ignore"); os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    sys.path.insert(0, "experiments/issues")
    from issue_check import articles, TOPICS, nouns           # map_spread_data 와 같은 기사
    for name, cfg in TOPICS.items():
        A, X, XQ, tsel = articles(name)
        kw = {k.lower() for k in cfg["kws"]} | {k.replace(" ", "").lower() for k in cfg["kws"]} | {name.lower()}
        g, meta, gl = issues(name, cfg["kws"][0], A, X, XQ, tsel, nouns, kw)
        print(f"\n{name}: k={meta['k']} · bge↔qwen ARI {meta['ari_qwen']} · 씨앗 ARI {meta['ari_seed']} · 이웃 cos {meta['nb']}")
        for c in range(meta["k"]): print(f"  {c} {meta['names'][c]} ({meta['n'][c]}) - {meta['desc'][c]} · {' '.join(meta['words'][c])}")
