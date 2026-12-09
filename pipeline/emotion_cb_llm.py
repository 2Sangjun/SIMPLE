# -*- coding: utf-8 -*-
"""정서 코드북 2 단계 (설계 docs/emotion_codebook_design_1208.md): 자유 서술. 제목만 맥락.
python pipeline/emotion_cb_llm.py smoke [n]   -> 이슈마다 고르게 n (기본 60) 건 1 회
결과: cache/landscape/emotion_cb_llm.json (캐시 겸), 요약 출력
"""
import json, os, sys, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import requests
from dotenv import load_dotenv
NOEX = os.getenv("NOEX") == "1"   # 예시 낱말 뺀 변형 (예시 영향 비교)
NEUT = os.getenv("NEUT") == "1"   # 중립 지시 변형 (없음이 기본, 약한 의견 · 제안 · 질문은 없음)
load_dotenv(); CP = "cache/landscape/emotion_cb_llm" + ("_neut" if NEUT else "_noex" if NOEX else "") + ".json"; _L = threading.Lock()
MODEL = "Qwen4-35B-A3B-NVFP4"
URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/chat/completions"
GUIDE = """너는 뉴스 댓글을 읽는 연구 보조다. 댓글 하나에서 글쓴이가 **드러내는 감정**을 적는다.
기사 제목이 주어진다. 제목과 댓글로 읽히는 것만 적고, 추측으로 채우지 않는다.

1. feel: 느낀 것 1 ~ 2개, 각각 2 ~ 6자 짧은 낱말이나 구 (예: "허탈", "조롱", "안도"). 미리 정한 목록 없음, 네 말로.
   감정이 안 드러나는 사실 전달 · 질문 · 정보 공유면 ["없음"]. 제목과 댓글로도 판단이 안 되면 ["판단불가"].
2. evidence: 그렇게 읽은 근거가 되는 댓글 속 구절 (10자 안팎, 원문 그대로). feel 이 없음 · 판단불가 면 빈 문자열.
3. polarity: 전체 정서의 방향, -2 (강한 부정) -1 (부정) 0 (중립 · 혼합) 1 (긍정) 2 (강한 긍정).
4. intensity: 1 (약함) 2 (보통) 3 (강함). 없음 · 판단불가면 0.
긍정 · 중립도 있다. 비꼬기는 겉 낱말이 아니라 실제 방향으로 (비꼬는 칭찬 = 조롱, 부정).
개인 이름 · 아이디 · 연락처가 근거 구절에 있으면 "○○" 로 가린다."""


def prompt(x):
    G = GUIDE.replace(' (예: "허탈", "조롱", "안도")', "") if (NOEX or NEUT) else GUIDE
    if NEUT:
        G = G.replace('감정이 안 드러나는 사실 전달 · 질문 · 정보 공유면 ["없음"].', '**["없음"] 이 기본이다.** 감정 낱말이 댓글에서 직접 읽힐 때만 적는다. 약한 의견 · 제안 · 질문 · 주장 · 예측 · 일상 이야기 · 정보 공유는 감정이 아니므로 ["없음"].')
        G = G.replace("긍정 · 중립도 있다.", "긍정 · 중립도 많다. 억지로 부정으로 읽지 않는다.")
    return (f"{G}\n\n[기사 제목] {x['title']}\n[댓글] {' '.join(x['text'].split())}\n\n"
            '출력은 JSON 하나만: {"feel": [..], "evidence": "..", "polarity": 정수, "intensity": 정수}')


def ask(x, cache, rep=0):
    ck = f"{x['id']}|{rep}"
    if ck in cache: return cache[ck]
    for t in range(6):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, timeout=300,
                              json={"model": MODEL, "messages": [{"role": "user", "content": prompt(x)}],
                                    "temperature": .5, "max_tokens": 6000, "stream": False})
            if r.status_code == 401: sys.exit(f"401: {r.text[:100]}")
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"] or ""
                try: a = json.loads(txt[txt.rindex("{"):txt.rindex("}") + 1])
                except Exception: a = None
                with _L:
                    cache[ck] = a; json.dump(cache, open(CP, "w", encoding="utf-8"), ensure_ascii=False)
                return a
            print("  ", r.status_code, r.text[:80], flush=True)
        except Exception as e: print("  다시", str(e)[:80], flush=True)
    return None


def smoke(n):
    items = json.load(open("cache/landscape/emotion_cb_sample.json", encoding="utf-8"))["items"]
    by = {}
    for x in items: by.setdefault(x["issue"], []).append(x)
    k = -(-n // len(by)); pick = [x for v in by.values() for x in v[:k]][:n]   # 이슈마다 앞에서 (해시 순이라 무작위)
    cache = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(lambda x: ask(x, cache), pick))
    bad = sum(a is None or not isinstance(a.get("feel"), list) for a in res)
    ok = [a for a in res if a and isinstance(a.get("feel"), list)]
    nf = lambda a, w: a["feel"][:1] == [w]
    print(f"건수 {len(res)} · 형태 깨짐 {bad} · 없음 {sum(nf(a,'없음') for a in ok)} · 판단불가 {sum(nf(a,'판단불가') for a in ok)}")
    print("극성", sorted(Counter(a.get("polarity") for a in ok).items(), key=lambda z: str(z[0])))
    print("낱말 상위", Counter(w for a in ok for w in a["feel"]).most_common(25))
    print("근거 길이 중앙", sorted(len(a.get("evidence") or "") for a in ok)[len(ok) // 2])


def stab(n=300, R=3):
    import numpy as np
    items = json.load(open("cache/landscape/emotion_cb_sample.json", encoding="utf-8"))["items"]
    by = {}
    for x in items: by.setdefault(x["issue"], []).append(x)
    k = -(-n // len(by)); pick = [x for v in by.values() for x in v[:k]][:n]
    cache = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    jobs = [(x, r) for x in pick for r in range(R)]
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda j: ask(j[0], cache, j[1]), jobs))
    ok = lambda a: a and isinstance(a.get("feel"), list) and a["feel"] and isinstance(a.get("polarity"), int)
    A = [[cache.get(f"{x['id']}|{r}") for r in range(R)] for x in pick]
    A = [row for row in A if all(ok(a) for a in row)]
    print(f"댓글 {len(pick)} · 3 회 모두 정상 {len(A)} · 정상 아님 {len(pick) - len(A)}")
    cls = lambda a: a["feel"][0] if a["feel"][0] in ("없음", "판단불가") else "감정"
    print("분류 (감정 / 없음 / 판단불가) 3 회 일치", sum(len({cls(a) for a in row}) == 1 for row in A), "/", len(A))
    print("판단불가 비율", sum(cls(a) == "판단불가" for row in A for a in row) / (3 * len(A)))
    print("극성 3 회 같음", sum(len({a["polarity"] for a in row}) == 1 for row in A), "· 모든 쌍 ±1", sum(max(a["polarity"] for a in row) - min(a["polarity"] for a in row) <= 1 for row in A))
    pr = [(0, 1), (0, 2), (1, 2)]
    print("낱말 쌍 겹침", sum(bool(set(row[i]["feel"]) & set(row[j]["feel"])) for row in A for i, j in pr), "/", 3 * len(A))
    words = sorted({w for row in A for a in row for w in a["feel"]})
    H = {"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}; E = {}
    for i in range(0, len(words), 64):
        b = words[i:i + 64]
        r = requests.post(URL.replace("chat/completions", "embeddings"), headers=H, timeout=120, json={"model": "BAAI/bge-m3", "input": b})
        for w, e in zip(b, sorted(r.json()["data"], key=lambda d: d["index"])): E[w] = np.array(e["embedding"], dtype=np.float32)
    def v(a):
        m = np.mean([E[w] for w in a["feel"]], 0); return m / np.linalg.norm(m)
    V = np.array([[v(a) for a in row] for row in A])
    same = np.array([V[n, i] @ V[n, j] for n in range(len(A)) for i, j in pr])
    rng = np.random.default_rng(0); rnd = np.array([V[rng.integers(len(A)), 0] @ V[rng.integers(len(A)), 1] for _ in range(3000)])
    print(f"feel 임베딩 코사인: 같은 댓글 쌍 평균 {same.mean():.3f} (중앙 {np.median(same):.3f}) · 다른 댓글 무작위 쌍 평균 {rnd.mean():.3f}")
    print("같은 댓글 쌍이 무작위 쌍 95 분위 위인 몫", float((same > np.quantile(rnd, .95)).mean()))
    print("1 위 낱말 (3 회 합)", Counter(w for row in A for a in row for w in a["feel"]).most_common(12))


def full():
    items = json.load(open("cache/landscape/emotion_cb_sample.json", encoding="utf-8"))["items"]
    cache = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(lambda x: ask(x, cache, 0), items))
    ok = [a for a in res if a and isinstance(a.get("feel"), list) and a["feel"]]
    print(f"전체 {len(res)} · 정상 {len(ok)} · 판단불가 {sum(a['feel'][0] == '판단불가' for a in ok)} · 없음 {sum(a['feel'][0] == '없음' for a in ok)}")
    print("낱말 상위", Counter(w for a in ok for w in a["feel"]).most_common(20))


def reps(R=3):
    items = json.load(open("cache/landscape/emotion_cb_sample.json", encoding="utf-8"))["items"]
    cache = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    jobs = [(x, r) for r in range(1, R) for x in items]   # 0 회는 full 로 이미 있음, 반복 1 · 2 회
    with ThreadPoolExecutor(8) as ex: res = list(ex.map(lambda j: ask(j[0], cache, j[1]), jobs))
    print(f"추가 호출 {len(jobs)} · 정상 {sum(bool(a) for a in res)}")


if __name__ == "__main__":
    if sys.argv[1] == "reps": reps()
    if sys.argv[1] == "full": full()
    if sys.argv[1] == "stab": stab()
    if sys.argv[1] == "smoke": smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 60)
