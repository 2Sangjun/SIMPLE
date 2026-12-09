# -*- coding: utf-8 -*-
"""
LLM 통합 판정 (설계 docs/llm_unified_design_1206.md). 댓글 한 건에 요구 · 책임 귀속 (비난 대상) · 정서 (KOTE 43 + VAD) 를 한 번에 묻는다 (지지도는 12/07 뺌).
자체 서버 Qwen3.8 (돈 0). 범주를 미리 주지 않음: 요구는 자유 서술, 책임은 이름만, 정서는 KOTE 43 라벨 이름 + VAD.
  python pipeline/llm_unified.py smoke [N]   -> 형식 · 속도 확인만 (정확도 안 봄, 사람 답과 대조 안 함). 결과 cache/unified/smoke.json
  python pipeline/llm_unified.py issue [N]   -> 이슈 표본 (llm_issue_sample.py 의 4,800) 중 앞 N 건 (기본 전부). 이어달리기: 이미 있는 id 는 건너뜀.
                                              결과 cache/unified/issue.jsonl (한 줄 한 건, 건마다 저장). 서버 오류 연속 중단 시 지금까지 것은 남음.
"""
import json, os, pickle, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import requests
from dotenv import load_dotenv

load_dotenv()
MODEL = "Qwen4-35B-A3B-NVFP4"
URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/chat/completions"
_L = threading.Lock()
LABS = pickle.load(open("cache/landscape/kote_model.pkl", "rb"))["labs"]   # KOTE 43 라벨 이름

GUIDE = f"""너는 뉴스 댓글을 코딩하는 연구 보조다. 댓글 하나를 읽고 아래 항목을 판정한다. 기사 제목은 맥락일 뿐, 판정 대상은 **댓글을 쓴 사람이 댓글에서 드러낸 것**이다. 댓글에 없는 것을 짐작해서 채우지 않는다.

[요구] 댓글이 누군가에게 무엇을 하라고 · 하지 말라고 요구하는가 (예 / 아니오 / 애매).
 - 요구이면 req_who = 요구를 받는 쪽 (누가), req_what = 무엇을 하라는지 (짧은 한 구절). 댓글에 쓰인 말에 가깝게 쓴다.
 - 비판 · 감정 표현 · 사실 전달 · 이미 일어난 일의 서술만 있으면 아니오. 아니오이면 req_who · req_what 은 null.

[책임] 댓글이 잘못이나 책임을 돌리는 대상이 있으면 blame 에 적는다 (여럿이면 모두, 최대 3).
 - name = 댓글에 나온 이름 · 호칭을 **댓글에 쓰인 글자 그대로**. quote = 근거가 된 댓글 속 구절 (원문 그대로).
 - 대상이 댓글에 직접 나오지 않으면 빈 목록 []. 이름을 추정해서 만들지 않는다.

[정서] 댓글이 드러내는 감정을 아래 43 라벨에서 최대 3개, 강한 순으로 고른다 (emo). 드러난 감정이 없으면 빈 목록 [].
 {" · ".join(LABS)}
 그리고 같은 감정을 세 축으로 1~9 점 매긴다 (vad): v = 쾌 (1 매우 불쾌 · 5 중립 · 9 매우 유쾌), a = 각성 (1 매우 차분 · 9 매우 격앙), d = 지배 (1 무력 · 통제 못 함 · 9 주도 · 통제함). 감정이 없으면 v=5 · a=1 · d=5.

애매는 아껴 쓴다. 출력은 JSON 하나만:
{{"req": "예|아니오|애매", "req_who": null, "req_what": null, "blame": [{{"name": "", "quote": ""}}], "emo": [], "vad": {{"v": 5, "a": 1, "d": 5}}}}"""
# 12/07: 지지도 (sup · 대상 목록) 뺌. 옹호 (advocate) 필드는 docs/advocacy_blame_design_1207.md 의 재실행 때 더함 (이 파일은 아직 안 더함 - 이미 돈 issue.jsonl 과 프롬프트가 갈리지 않게).


def prompt(x):
    return f"{GUIDE}\n\n[기사 제목] {x['title']}\n[댓글] {' '.join(x['text'].split())}"


def parse(txt):
    try: return json.loads(txt[txt.rindex("{"):txt.rindex("}") + 1])
    except Exception:
        try: return json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
        except Exception: return None


def check(a, x):
    """형식 점검 (정확도 아님): 필드 · 라벨 이름 · 책임 이름이 원문에 있는지."""
    if not a: return ["파싱 실패"]
    bad = []
    for k in ("req", "blame", "emo", "vad"):
        if k not in a: bad.append(f"필드 없음 {k}")
    bad += [f"모르는 라벨 {e}" for e in a.get("emo") or [] if e not in LABS]
    txt = " ".join(x["text"].split())
    for b in a.get("blame") or []:
        if not isinstance(b, dict) or b.get("name", "") not in txt: bad.append(f"이름이 원문에 없음 {b}")
    v = a.get("vad") or {}
    if not all(isinstance(v.get(k), (int, float)) and 1 <= v[k] <= 9 for k in "vad"): bad.append(f"VAD 범위 {v}")
    return bad


def fold(a):
    """LLM 답 하나 → 사전 · KOTE 값과 같은 정의의 집계 단위 (12/06 정합성 점검 #7 · #8 · #9, 돌리기 전 고정).
    - emo1: 정서 1순위 = emo[0] 의 6 범주 (emotion_cats). 43 라벨 밖 라벨은 버림. 빈 목록 = 'none' (감정 없음, KOTE 에는 없는 칸이라 따로 셈).
    - emo_has: 3 개 라벨의 범주 집합 ('있음' 쪽 비교용). anger1: 1순위가 분노 계열 = 화면 '분노가 1순위인 댓글' 과 같은 정의.
    - req: 예 = 1, 아니오 = 0, 애매 = None (요구 몫 분자에서 빼고 분모에는 넣음, 애매 몫은 따로 보고)."""
    from emotion_cats import cat_of_label
    if not a: return None
    em = [l for l in (a.get("emo") or []) if l in LABS]
    cats = [cat_of_label(l) for l in em]
    return dict(emo1=cats[0] if cats else "none", emo_has=sorted(set(cats)), anger1=bool(cats) and cats[0] == "anger",
                req={"예": 1, "아니오": 0}.get(a.get("req")), req_ambig=a.get("req") == "애매")


WORKERS = 2         # 동시 호출 수 (서버 공용이라 보수적으로, 12/06 인계서)
MAX_CONSEC = 3       # 서버 오류 (연결 · 5xx · 429 · 타임아웃) 가 이어서 이만큼 나면 전체 중단
_SEM = threading.Semaphore(WORKERS); _STOP = threading.Event(); _consec = 0


class ServerDown(RuntimeError): pass


def _note(ok):
    """서버 호출 결과를 센다. 성공하면 연속 오류 0, 연속 MAX_CONSEC 번 실패하면 모든 워커 중단."""
    global _consec
    with _L:
        _consec = 0 if ok else _consec + 1
        if _consec >= MAX_CONSEC: _STOP.set()


def _wait(t, retry_after=None):
    d = float(retry_after) if retry_after and str(retry_after).replace(".", "").isdigit() else min(120, 5 * 2 ** t)   # 지수 백오프 5 · 10 · 20 · 40 .. 최대 120초
    time.sleep(d * (0.8 + 0.4 * random.random()))                                                                 # 지터


def ask(x, temp=0.0, retries=5):
    for t in range(retries):
        if _STOP.is_set(): raise ServerDown(f"서버 오류 연속 {MAX_CONSEC} 회 - 중단")
        t0 = time.time(); ra = None
        with _SEM:                                                   # 동시 호출 상한
            try:
                r = requests.post(URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, timeout=300,
                                  json={"model": MODEL, "messages": [{"role": "user", "content": prompt(x)}], "temperature": temp, "max_tokens": 6000, "stream": False})
                if r.status_code in (401, 403, 400): _STOP.set(); raise ServerDown(f"{r.status_code}: {r.text[:100]}")   # 키 · 모델 문제는 재시도 의미 없음
                if r.status_code == 200:
                    j = r.json(); txt = j["choices"][0]["message"]["content"] or ""; _note(True)
                    return dict(id=x["id"], sec=round(time.time() - t0, 1), tokens=j.get("usage", {}).get("completion_tokens"), raw=txt, a=parse(txt))
                ra = r.headers.get("Retry-After"); _note(False); print("  ", r.status_code, r.text[:80], flush=True)
            except ServerDown: raise
            except Exception as e: _note(False); print("  다시", str(e)[:80], flush=True)
        if _STOP.is_set(): raise ServerDown(f"서버 오류 연속 {MAX_CONSEC} 회 - 중단")
        _wait(t, ra)
    return dict(id=x["id"], sec=None, tokens=None, raw="", a=None)


def smoke(n):
    E = json.load(open("cache/landscape/emotion_items.json", encoding="utf-8"))["items"]
    rnd = random.Random(1206)
    items = rnd.sample(E, min(n, len(E)))                       # 정서 · 요구 문항 (지지도 문항은 12/07 뺌)
    t0 = time.time()
    try:
        with ThreadPoolExecutor(WORKERS) as ex: out = list(ex.map(ask, items))
    except ServerDown as e: sys.exit(f"중단: {e}")
    wall = time.time() - t0
    res = []
    for x, o in zip(items, out):
        res.append(dict(title=x["title"], text=x["text"], targets=x.get("targets"), **o, 형식문제=check(o["a"], x)))
    os.makedirs("cache/unified", exist_ok=True)
    json.dump(res, open("cache/unified/smoke.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    secs = [r["sec"] for r in res if r["sec"]]; toks = [r["tokens"] for r in res if r["tokens"]]
    print(f"건 {len(res)} · 전체 {wall:.0f}초 (병렬 {WORKERS}) · 건당 중앙 {sorted(secs)[len(secs)//2] if secs else '-'}초 · 완성 토큰 중앙 {sorted(toks)[len(toks)//2] if toks else '-'}")
    print(f"파싱 성공 {sum(1 for r in res if r['a'])}/{len(res)} · 형식 문제 있는 건 {sum(1 for r in res if r['형식문제'])}")
    for r in res:
        print(f"- {r['id']} {r['sec']}초 | {' '.join(r['text'].split())[:60]} | {json.dumps(r['a'], ensure_ascii=False)[:230] if r['a'] else r['raw'][:100]} | 문제 {r['형식문제']}")


def run_issue(n=None):
    items = json.load(open("cache/landscape/llm_issue_items.json", encoding="utf-8"))["items"]
    # 이슈마다 한 건씩 번갈아 (중간에 멈춰도 이슈별 표본 크기가 비슷하게 남도록)
    by = {}
    for x in items: by.setdefault(x["issue"], []).append(x)
    order = [x for grp in zip(*by.values()) for x in grp]
    order = order[:n] if n else order
    P = "cache/unified/issue.jsonl"; os.makedirs("cache/unified", exist_ok=True)
    done = set()
    if os.path.exists(P): done = {json.loads(l)["id"] for l in open(P, encoding="utf-8") if l.strip()}
    todo = [x for x in order if x["id"] not in done]
    print(f"전체 {len(order)} · 이미 {len(order) - len(todo)} · 남음 {len(todo)}", flush=True)
    t0 = time.time(); k = 0
    with open(P, "a", encoding="utf-8") as f, ThreadPoolExecutor(WORKERS) as ex:
        try:
            for o in ex.map(ask, todo):
                f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush(); k += 1
                if k % 50 == 0: print(f"  {k}/{len(todo)} · {time.time() - t0:.0f}초", flush=True)
        except ServerDown as e:
            print(f"중단: {e} (저장된 {k} 건은 남음, 다시 돌리면 이어서)"); return
    print(f"끝: {k} 건 · {time.time() - t0:.0f}초")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "issue": run_issue(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif len(sys.argv) > 1 and sys.argv[1] == "smoke": smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    else: sys.exit(__doc__)
