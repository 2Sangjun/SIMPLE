# -*- coding: utf-8 -*-
"""
OpenRouter 호출마다 그 호출의 실제 비용을 적는다 (계정 사용액 차이 대신 - 다른 작업과 섞이지 않음).

    import orcost; orcost.log(r.json(), model)      # 응답을 받은 자리에서
    환경 변수 OR_COST_FILE 이 있을 때만 그 파일에 한 줄씩 붙인다 (live.py 가 단계마다 정해 줌, 하위 프로세스도 물려받음).
    값 = 응답의 usage.cost (OpenRouter 가 매긴 그 호출의 값). 없으면 토큰 수 × 모델 단가 (/api/v1/models), 그것도 못 구하면 cost 없음.
    orcost.total(path) -> (달러 합, 호출 수, 값 모르는 호출 수)
"""
import json, os, threading

_L = threading.Lock(); _P = None


def _price(model):
    """모델의 입력 · 출력 토큰 단가 (달러). 한 번만 받아 둔다"""
    global _P
    if _P is None:
        _P = {}
        try:
            import requests
            for u in ("https://openrouter.ai/api/v1/models", "https://openrouter.ai/api/v1/embeddings/models"):
                try:
                    for m in requests.get(u, timeout=20).json().get("data", []):
                        p = m.get("pricing") or {}; _P[m["id"]] = (float(p.get("prompt") or 0), float(p.get("completion") or 0))
                except Exception: pass
        except Exception: pass
    return _P.get(model)


def log(j, model=None):
    f = os.getenv("OR_COST_FILE")
    if not f: return
    try:
        u = (j or {}).get("usage") or {}; model = model or (j or {}).get("model"); c = u.get("cost")
        pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
        src = "usage.cost"
        if c is None:
            p = _price(model); src = "토큰×단가" if p else None
            c = pt * p[0] + ct * p[1] if p else None
        row = json.dumps({"model": model, "pt": pt, "ct": ct, "cost": None if c is None else float(c), "src": src}, ensure_ascii=False)
        with _L, open(f, "a", encoding="utf-8") as o: o.write(row + "\n")
    except Exception: pass


def total(path):
    s = n = miss = 0
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8"):
            try: r = json.loads(ln)
            except Exception: continue
            n += 1
            if r.get("cost") is None: miss += 1
            else: s += r["cost"]
    return s, n, miss
