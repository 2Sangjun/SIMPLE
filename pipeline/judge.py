# -*- coding: utf-8 -*-
"""
판정 - Jev (TypeSafe 결정 모델, OpenRouter /api/v1/systemone). 글을 짓지 않고 고르기만 한다: 고른 답 · 확신 · 확률.

    거르기 (article_filter) · 끼어든 제목 · 이름 맞힘 (issue_audit) 이 쓴다. 이름 짓기 · 다시 짓기는 글을 지어야 해서 LLM 그대로.
    사람 정답 88 에서 거르기 맞음 LLM 0.61 · Jev 0.80, 쟁점 판정 등급 LLM 과 0.88 (experiments/jev/label_score.py · jev_judge_check.py).
    한 번에 0.7초 안팎 · 문항 길이에 따라 $0.00002 ~ 0.00004. 같은 글 · 같은 질문은 캐시 (cache/judge/jev.json) - 다시 돌리면 공짜.

    ask(state, questions) -> {질문: {"c": 고른 것, "p": 확신}} | None
    many(fn, xs)          8개 병렬
"""
import concurrent.futures as cf
import hashlib, json, os, threading, time

MODEL = "~typesafe/jev-latest"
URL = "https://openrouter.ai/api/v1/systemone"
CACHE = "cache/judge/jev.json"
USE = {"calls": 0, "usd": 0.0}
_lock = threading.Lock(); _memo = None


def _load():
    global _memo
    if _memo is None: _memo = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}
    return _memo


def save():
    if _memo is None: return
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with _lock:                                                  # 디스크 것과 합쳐 쓴다 (두 실행이 같이 돌 때 서로 지우지 않게)
        try: _memo.update({k: v for k, v in json.load(open(CACHE, encoding="utf-8")).items() if k not in _memo})
        except (OSError, ValueError): pass
        tmp = f"{CACHE}.{os.getpid()}.tmp"; json.dump(_memo, open(tmp, "w", encoding="utf-8"), ensure_ascii=False); os.replace(tmp, CACHE)


def ask(state, questions):
    import requests
    from dotenv import load_dotenv
    m = _load(); h = hashlib.sha1(json.dumps([MODEL, state, questions], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if h in m: return m[h]
    load_dotenv(); key = os.getenv("OPENROUTER_API_KEY")
    for k in range(5):
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json={"model": MODEL, "state": state, "questions": questions}, timeout=60)
            if r.status_code == 200:
                j = r.json(); out = {q: {"c": a["choice"], "p": a.get("confidence")} for q, a in j["answers"].items()}
                with _lock: m[h] = out; USE["calls"] += 1; USE["usd"] += j.get("usage", {}).get("cost", 0)
                return out
        except requests.RequestException: pass
        time.sleep(2 ** k)
    return None


def many(fn, xs, workers=8):
    with cf.ThreadPoolExecutor(workers) as ex: out = list(ex.map(fn, xs))
    save(); return out
