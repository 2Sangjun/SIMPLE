# -*- coding: utf-8 -*-
"""
쟁점 판정 - 쟁점(기사 떠난 방향 묶음)이 요약을 못 하는 까닭이 '묶음'인가 '이름'인가를 쟁점마다 가려 처리한다.

    묶음 점검 (이름을 보이지 않는다 - 묶음 자체만 본다)
      되묶기 Jaccard   80% 표본으로 10번 다시 묶어, 이 쟁점과 가장 겹치는 묶음의 Jaccard 평균 (Hennig 2007, 0.6 아래 = 녹는 묶음)   무료
      끼어든 제목      이 쟁점 제목 5 + 다른 쟁점 1 -> 다른 하나 고르기, 30문항 (우연 17%)                                      LLM
    이름 점검 (이름만 보인다)
      이름 맞힘        쟁점 이름 · 설명만 보고 이 쟁점 제목 30개를 다시 넣었을 때 자기 이름으로 간 몫                          LLM

    판정
      묶음 약함  Jaccard < 0.6 또는 끼어든 제목 < 60%  -> 화면은 회색 '여러 이야기' (이름 후보는 풀이에만)
      이름 약함  묶음은 되는데 이름 맞힘 < 60%           -> 한 번 다시 짓는다 (대표 제목 대신 무작위 제목 20 + 어디로 잘못 갔나를 보여 주고)
                                                         새 이름은 그 쟁점을 낫게 할 때만 남기고, 남긴 이름 묶음으로 다시 잰다
                                                         그래도 < 60% 면 이름에 '이름 약함' 표시
      통과

    판정 모델 = JUDGE (이름 지은 모델 issues.MODEL 과 다르게 - 자기 이름을 채점하지 않게). 온도 0.
    비용은 쟁점 수에 비례 (쟁점마다 LLM 4 ~ 6회, 주제당 약 $0.03 ~ 0.05). 묶음 · 이름이 같으면 캐시 (cache/issues/{주제}_audit.json).
    점검 배경: experiments/issues/k_check.py · k_meaning.py, docs/map_spread_method.md §4.19 ~ 4.20
"""
import hashlib, json, os, random, time

import numpy as np

JUDGE_LLM = "openai/gpt-4.1-mini"
ENGINE = os.getenv("JUDGE", "jev")         # 끼어든 제목 · 이름 맞힘을 누가 고르나 - jev (judge.py, 기본) | llm. 다시 짓기는 늘 LLM (글을 짓는다)
JUDGE = "jev" if ENGINE == "jev" else JUDGE_LLM      # 캐시 서명 · 기록에 쓰는 이름. Jev 는 LLM 과 등급 0.88 일치, 정답 대비 맞힘 비슷 (experiments/jev/jev_judge_check.py)
TH_JAC, TH_INTR, TH_NAME = 0.6, 0.6, 0.6
NQ = 30
CACHE = "cache/issues"
clean = lambda s: " ".join(s.split())[:90]
USE = {"in": 0, "out": 0}


_MEMO = None
def _call(prompt, model=JUDGE_LLM):
    """같은 물음(모델 + 글)은 다시 부르지 않는다 (cache/issues/audit_calls.json)"""
    global _MEMO
    mp = f"{CACHE}/audit_calls.json"
    if _MEMO is None: _MEMO = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    h = hashlib.sha1((model + "|" + prompt).encode()).hexdigest()
    if h in _MEMO: return _MEMO[h]
    _MEMO[h] = _ask(prompt, model); json.dump(_MEMO, open(mp, "w", encoding="utf-8"), ensure_ascii=False); return _MEMO[h]


def _ask(prompt, model):
    import requests
    from dotenv import load_dotenv
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")
    for t in range(6):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                    "response_format": {"type": "json_object"}}, timeout=180)
            if r.status_code == 200:
                j = r.json(); txt = j["choices"][0]["message"]["content"]; u = j.get("usage", {})
                USE["in"] += u.get("prompt_tokens", 0); USE["out"] += u.get("completion_tokens", 0)
                return json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
            print("  판정 다시", r.status_code, r.text[:160], flush=True)
        except Exception as e: print("  판정 다시", e, flush=True)
        time.sleep(2 ** t)
    raise RuntimeError("판정을 못 받았다")


def wilson(p, n, z=1.96):
    """비율 p (n 문항) 의 95% 구간"""
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def tier(x, n=NQ):
    """판정 5단계 (17차) - 30문항이라 쟁점 하나의 응집도는 ±15 ~ 17%p 흔들린다. 구간 전체가 기준 밑일 때만 '혼합'
       mixed   응집도 95% 구간 위끝 < 60%          - 여러 사안이 섞인 군집 (확실)
       unsure  응집도 < 60% 이지만 구간이 60% 를 걸침 - 경계
       unstable 안정성 Jaccard < 0.6 (응집은 됨)       - 섞인 게 아니라 경계가 흔들린다
       name    레이블 재현율 < 60% (다시 지은 뒤)
       ok
    화면(데모)은 어느 단계든 색 · 이름을 그대로 두고 표시만 붙인다 - 의심스러워도 잡아낸 쟁점을 보여 준다"""
    if x["intr"] < TH_INTR: return "mixed" if wilson(x["intr"], n)[1] < TH_INTR else "unsure"
    if x["jac"] < TH_JAC: return "unstable"
    if x.get("rec2", x["rec"]) < TH_NAME: return "name"
    return "ok"


def jaccard(U, g, k, n=10):
    """쟁점마다 되묶기 Jaccard 평균 (80% 표본, 씨앗을 바꿔)"""
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(0); J = np.zeros((n, k))
    for b in range(n):
        idx = rng.choice(len(U), int(.8 * len(U)), replace=False); lb = KMeans(k, n_init=10, random_state=100 + b).fit(U[idx]).labels_; gi = g[idx]
        for c in range(k):
            A = set(np.where(gi == c)[0])
            J[b, c] = max(len(A & set(np.where(lb == d)[0])) / max(len(A | set(np.where(lb == d)[0])), 1) for d in range(k))
    return J.mean(0)


def intrusion(A, g, k, rng):
    """쟁점마다 끼어든 제목 맞힘 (NQ 문항, 10문항씩 부른다)"""
    mem = {c: list(np.where(g == c)[0]) for c in range(k)}; out = []
    if os.getenv("AUDIT_DEBUG"): print("  intrusion k", k, "크기", [len(mem[c]) for c in range(k)], "g 값", sorted(set(np.asarray(g).tolist()))[:20], flush=True)
    for c in range(k):
        hit = 0
        if not mem[c]: out.append(0.0); continue                                    # 빈 쟁점 - 물을 것 없음 (약한 쟁점으로)
        for b0 in range(0, NQ, 10):
            items, ans = [], []
            for q in range(10):
                own = rng.sample(mem[c], 5) if len(mem[c]) >= 5 else rng.choices(mem[c], k=5); oc = rng.choice([x for x in range(k) if x != c and mem[x]]); ts = [clean(A[i]["ti"]) for i in own] + [clean(A[rng.choice(mem[oc])]["ti"])]   # 빈 쟁점은 끼어들 제목이 없다 (지방선거 굽기 10/29 멈춤), 5 개 못 되면 겹쳐 뽑음
                o = list(range(6)); rng.shuffle(o); items.append([ts[x] for x in o]); ans.append(o.index(5))
            if ENGINE == "jev":                  # 문항마다 따로 (같은 씨앗 · 같은 문항)
                import judge as J
                picks = J.many(lambda it: J.ask("\n".join(f"{j}. {t}" for j, t in enumerate(it)),
                                                {"pick": {"type": "choice", "instructions": "뉴스 제목 6개 가운데 5개는 같은 하위 사안을 다룬 기사이고 1개는 다른 사안의 기사가 끼어 있다. 끼어든 제목은?",
                                                          "criteria": {str(j): f"{j}번: {t}" for j, t in enumerate(it)}}}), items)
                hit += sum(p is not None and int(p["pick"]["c"]) == ans[q] for q, p in enumerate(picks)); continue
            body = "\n\n".join(f"[문항 {q}]\n" + "\n".join(f"  {j}. {t}" for j, t in enumerate(it)) for q, it in enumerate(items))
            got = _call("뉴스 제목 6개씩 묶인 문항들이다. 문항마다 5개는 같은 하위 사안을 다룬 기사이고 1개는 다른 사안의 기사가 끼어 있다. "
                        "문항마다 끼어든 제목의 번호(0~5)를 골라라.\n\n" + body + '\n\n출력은 JSON 하나만: {"answers": [{"q": 0, "pick": 3}, ...]}')["answers"]
            got = {int(x["q"]): int(x["pick"]) for x in got}; hit += sum(got.get(q) == ans[q] for q in range(10))
        out.append(hit / NQ)
    return out


def reassign(A, g, k, names, keyword, rng):
    """이름 · 설명만 보고 쟁점마다 제목 NQ 개를 다시 넣는다 -> 자기 이름으로 간 몫, 잘못 간 곳 세기 (k = 어디도 아님)"""
    perm = list(range(k)); rng.shuffle(perm)
    menu = "\n".join(f"  {j}. {names[c]['name']} — {names[c]['desc']}" for j, c in enumerate(perm))
    rec, where = [], []
    for c in range(k):
        mem = list(np.where(g == c)[0]); pick = rng.sample(mem, min(NQ, len(mem)))
        if ENGINE == "jev":                      # 제목마다 따로 - 고를 것 = 이름 (설명이 기준), 어디에도 맞지 않음
            import judge as J
            crit, n2c = {}, {}
            for c2 in range(k):
                nm = names[c2]["name"] if names[c2]["name"] not in crit else f"{names[c2]['name']} ({c2})"
                crit[nm] = names[c2]["desc"]; n2c[nm] = c2
            crit["어디에도 맞지 않음"] = "위 사안 어디에도 맞지 않는다"
            got = J.many(lambda i: J.ask(f"뉴스 키워드 '{keyword}' 기사 제목: {clean(A[i]['ti'])}",
                                         {"pick": {"type": "choice", "instructions": f"'{keyword}' 기사들을 하위 사안으로 나눴다. 이 제목에 가장 맞는 사안은?", "criteria": crit}}), pick)
            ps = [n2c.get(a["pick"]["c"], k) if a else k for a in got]
            rec.append(float(np.mean([p == c for p in ps]))); where.append(np.bincount(ps, minlength=k + 1).tolist()); continue
        body = "\n".join(f"[{q}] {clean(A[i]['ti'])}" for q, i in enumerate(pick))
        got = _call(f"뉴스 키워드 '{keyword}'의 기사들을 하위 사안으로 나눈 목록이다:\n{menu}\n  {k}. 어디에도 맞지 않음\n\n"
                    "아래 제목마다 가장 맞는 사안 번호를 골라라.\n\n" + body + '\n\n출력은 JSON 하나만: {"answers": [{"q": 0, "pick": 2}, ...]}')["answers"]
        got = {int(x["q"]): int(x["pick"]) for x in got}
        ps = [perm[got[q]] if got.get(q) is not None and 0 <= got[q] < k else k for q in range(len(pick))]
        rec.append(float(np.mean([p == c for p in ps]))); where.append(np.bincount(ps, minlength=k + 1).tolist())
    return rec, where


def rename(A, U, g, k, names, keyword, where, weak, rng):
    """이름 약한 쟁점만 다시 짓는다 - 무작위 제목 20 (대표 제목만 보면 가장자리를 못 덮는다) + 그 제목이 어디로 잘못 갔나"""
    blocks = []
    for c in range(k):
        mem = list(np.where(g == c)[0]); ts = [clean(A[i]["ti"]) for i in rng.sample(mem, min(20, len(mem)))]
        miss = ", ".join(f"'{names[d]['name'] if d < k else '어디도 아님'}' {n}개" for d, n in sorted(enumerate(where[c]), key=lambda x: -x[1]) if d != c and n)
        tag = "다시 지을 것" if c in weak else "그대로 둘 것"
        blocks.append(f"[묶음 {c}] ({tag}) 지금 이름: {names[c]['name']} — {names[c]['desc']}\n" + (f"  이 묶음 제목이 잘못 간 곳: {miss}\n" if c in weak else "") + "\n".join("- " + t for t in ts))
    got = _call(f"뉴스 키워드 '{keyword}'의 기사 묶음들과 지금 이름이다. 무작위로 뽑은 제목을 보여 준다. "
                "'다시 지을 것' 묶음은 지금 이름으로는 제목들이 다른 묶음으로 잘못 갔다. 그 묶음의 제목 전체를 덮고 다른 묶음과 갈리는 이름을 다시 지어라.\n\n"
                + "\n\n".join(blocks) + "\n\n규칙: name 은 2~10자 한국어 명사구, 키워드 자체는 쓰지 말 것, 평가 · 정치적 수식 없이 사실만. desc 는 25자 안팎 한 줄.\n"
                '출력은 JSON 하나만, 다시 지을 것만: {"issues": [{"id": 0, "name": "...", "desc": "..."}]}', model=__import__("issues").MODEL)["issues"]
    out = [dict(x) for x in names]
    for x in got:
        c = int(x["id"])
        if c in weak: out[c] = {"name": x["name"].strip(), "desc": x["desc"].strip()}
    return out


def audit(topic, keyword, A, U, g, k, names, jac=None):
    """-> 쟁점마다 {v: ok | name | group, jac, intr, rec, name, desc, old?}. 캐시는 묶음 · 이름이 같을 때
    jac = 쟁점마다 안정성을 밖에서 줄 때 (트리 쟁점 - 트리 자신의 Ward 다시 자르기). 없으면 k-평균 되묶기"""
    sig = hashlib.sha1(json.dumps([[sorted(A[i]["u"] for i in np.where(g == c)[0]) for c in range(k)], names, JUDGE, NQ, jac], ensure_ascii=False).encode()).hexdigest()
    path = f"{CACHE}/{topic}_audit.json"
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    if old.get("sig") == sig: return old["issues"]
    rng = random.Random(topic); USE["in"] = USE["out"] = 0
    jac = np.array(jac, float) if jac is not None else jaccard(U, g, k); intr = intrusion(A, g, k, rng); rec, where = reassign(A, g, k, names, keyword, random.Random(topic + "+"))      # 다시 지은 이름과 같은 제목으로 견준다 (짝)
    grp = [c for c in range(k) if jac[c] < TH_JAC or intr[c] < TH_INTR]
    weak = [c for c in range(k) if c not in grp and rec[c] < TH_NAME]
    nm, rec2 = names, rec
    if weak:
        # 다시 지은 이름은 그 쟁점을 낫게 할 때만 남긴다 - 이웃 이름과 몫을 다투므로 (한 쟁점이 오르면 옆 쟁점이 떨어질 수 있다) 남긴 이름 묶음으로 다시 잰다
        new = rename(A, U, g, k, names, keyword, where, weak, rng); rn, _ = reassign(A, g, k, new, keyword, random.Random(topic + "+"))
        keep = [c for c in weak if rn[c] > rec[c]]
        nm = [new[c] if c in keep else names[c] for c in range(k)]
        rec2 = rn if set(keep) == set(weak) else (rec if not keep else reassign(A, g, k, nm, keyword, random.Random(topic + "+"))[0])
        weak = keep + [c for c in weak if c not in keep]
    out = []
    for c in range(k):
        v = "group" if c in grp else ("name" if rec2[c] < TH_NAME else "ok")      # 이름 맞힘은 마지막 이름 묶음으로 잰 값
        d = {"v": v, "jac": round(float(jac[c]), 2), "intr": round(intr[c], 2), "rec": round(rec[c], 2), "name": nm[c]["name"], "desc": nm[c]["desc"]}
        if nm[c]["name"] != names[c]["name"]: d["old_name"] = names[c]["name"]
        d["rec2"] = round(rec2[c], 2)
        out.append(d)
    cost = USE["in"] * 0.4e-6 + USE["out"] * 1.6e-6 + (__import__("judge").USE["usd"] if ENGINE == "jev" else 0)      # 다시 짓기(LLM) + 판정
    json.dump({"sig": sig, "judge": JUDGE, "th": [TH_JAC, TH_INTR, TH_NAME], "nq": NQ, "issues": out, "usage": dict(USE), "usd_judge": round(cost, 4)},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {topic} 쟁점 판정 ({JUDGE}) " + " · ".join(f"{x['name']} {x['v']}" for x in out) + f" · 약 ${cost:.3f}", flush=True)
    return out
