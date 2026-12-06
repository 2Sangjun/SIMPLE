# -*- coding: utf-8 -*-
"""
D101 공격성 LLM 판정 - 사람 대조 (설계 docs/pipeline_gates.md D101, 결과를 보기 전에 커밋)
  D90 사람 라벨 200 (cache/hostile/civil_items.json + civil_labels.json) 에 코딩 지침 (docs/incivility.md 3 절) 을 그대로 준다.
  맥락 = 기사 제목 + 댓글. 한 호출에 무례 · 불관용 (예 / 아니오 / 애매) + 불관용 대상. temperature 0.
  한 번만 돌린다 - 결과를 보고 프롬프트를 고치지 않는다. 못 읽은 답은 다시 부르지 않고 '아니오' 로 셈 (몇 개인지 보고).

  python pipeline/incivility_llm.py [모델 ...]    -> {SPLIT}/incivility_llm.json · docs/incivility_llm_report.md
  비용: 호출마다 OR_COST_FILE (orcost) + 응답 usage.cost 합을 출력. 캐시 cache/hostile/civil_llm.json (다시 돌리면 공짜)
"""
import json, os, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import requests
from dotenv import load_dotenv
import axes as AX
import orcost
from measures import GATE
from incivility_human import kappa

load_dotenv(); KEY = os.getenv("OPENROUTER_API_KEY")
MODELS = sys.argv[1:] or ["anthropic/claude-sonnet-5.5", "openai/gpt-5.6-luna"]
CP = "cache/hostile/civil_llm.json"; SPLIT = AX.SPLIT; _LOCK = threading.Lock()
AXN = {"inc": "무례", "intol": "불관용"}; TG = ["정치 성향", "지역", "성별", "국적 / 민족", "기타"]

GUIDE = """너는 뉴스 댓글을 코딩하는 연구 보조다. 아래 지침대로 댓글 하나를 두 축에서 따로 판정한다 (둘 다 예일 수 있음).

[무례] (예 / 아니오 / 애매): 다음 중 하나라도 있으면 예
- 욕설 · 비속어 (ㅅㅂ, 개-, 놈 · 년 등 비하 호칭 포함)
- 사람 (정치인 · 기자 · 다른 댓글러) 에 대한 모욕 · 비하 별명 · 외모 · 지능 깎아내리기
- 조롱 · 비꼬기로 상대를 깎아내림
- 날 선 비판 · 반대 · 요구 ('해체하라', '사퇴하라', '틀렸다') 만 있으면 아니오 (강한 의견 ≠ 무례)

[불관용] (예 / 아니오 / 애매): 사람 개인이 아니라 집단 (성별 · 지역 · 출신 · 국적 · 민족 · 종교 · 성소수자 · 연령 · 장애 · 정치 성향 집단) 을 깎아내리거나, 고정관념으로 몰거나, 배제 · 위협함
- 예: 정치 성향 집단 비하 별명 ("2찍", "개딸", "좌빨", "수박" 처럼 집단을 낮추는 말), 지역 비하, 성별 혐오 표현
- 정당 · 정부를 비판만 하면 아니오 (집단 비하가 있어야 예)
- 예이면 대상 집단을 고름 (정치 성향 · 지역 · 성별 · 국적 / 민족 · 기타)

애매는 아껴 쓴다."""


def prompt(x):
    return (f"{GUIDE}\n\n[댓글이 달린 기사 제목] {x['title']}\n[댓글] {' '.join(x['text'].split())}\n\n"
            '출력은 JSON 하나만: {"inc": "예" | "아니오" | "애매", "intol": "예" | "아니오" | "애매", "tg": [대상 집단, 불관용이 예일 때만]}')


LOCAL_LLM_URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/chat/completions"   # OpenAI 호환 서버 주소 = 환경 변수 SIMPLE_LLM_BASE
QWEN_URL = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1") + "/chat/completions"


def post(m, x):
    """'qwen:모델' = 알리바바 Model Studio (OpenAI 호환, 키 DASHSCOPE_API_KEY) · 그 밖 = OpenRouter"""
    msg = [{"role": "user", "content": prompt(x)}]
    if m.startswith("local:"):   # 자체 서버 (Open WebUI, 키는 .env DASHSCOPE_API_KEY 자리에 둠)
        return requests.post(LOCAL_LLM_URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, timeout=300,
                             json={"model": m[7:], "messages": msg, "temperature": 0, "max_tokens": 6000, "stream": False})   # D101 결과 뒤: 1,500 은 생각이 다 씀
    if m.startswith("qwen:"):
        return requests.post(QWEN_URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, timeout=120,
                             json={"model": m[5:], "messages": msg, "temperature": 0, "max_tokens": 1500, "enable_thinking": False})
    return requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"}, timeout=120,
                         json=dict({"model": m, "messages": msg, "temperature": 0, "max_tokens": 1500, "usage": {"include": True}},
                                   **({"reasoning": {"effort": "low"}} if "claude" in m else {})))


def call(m, x, cache):
    ck = f"{m}|{x['id']}"
    if ck in cache: return cache[ck]
    for t in range(8):                                         # 연결 실패 (서버 주소 못 찾음) 가 잦아 8 번까지
        try:
            r = post(m, x)
            if r.status_code in (401, 402, 403):                 # 키 · 잔액 문제는 다시 불러도 같음 - 바로 멈춤
                sys.exit(f"{m} {r.status_code}: {r.text[:200]}")
            if r.status_code == 200:
                j = r.json(); orcost.log(j, m); txt = j["choices"][0]["message"]["content"] or ""
                try: a = json.loads(txt[txt.rindex("{"):txt.rindex("}") + 1])
                except Exception: a = None                       # 못 읽으면 다시 부르지 않음
                cache[ck] = dict(a=a, raw=txt[-400:], cost=(j.get("usage") or {}).get("cost"))
                with _LOCK:                                      # 답마다 저장 - 중간에 끊겨도 받은 답은 남음
                    json.dump(cache, open(CP, "w", encoding="utf-8"), ensure_ascii=False, indent=0); print(f"  {m} {sum(k.startswith(m + '|') for k in cache)}", flush=True)
                return cache[ck]
            print("  ", m, r.status_code, r.text[:200], flush=True)
        except Exception as e: print("  다시", m, e, flush=True)
        time.sleep(min(2 ** t, 60))
    return None


YN = {"예": "y", "아니오": "n", "애매": "m"}


def main():
    X = json.load(open("cache/hostile/civil_items.json", encoding="utf-8")); L = json.load(open("cache/hostile/civil_labels.json", encoding="utf-8"))
    it = [x for x in X["items"] if x["id"] in L and L[x["id"]].get("inc") and L[x["id"]].get("intol")]
    W = np.array([X["weights"][f"{x['src']}|{x['stratum']}"]["pool"] / X["weights"][f"{x['src']}|{x['stratum']}"]["n"] for x in it])
    cache = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    out = dict(n=len(it), gate=GATE["kappa"], models={})
    print(f"사람 라벨 {len(it)} 문항 · 통과 κ ≥ {GATE['kappa']}")
    for m in MODELS:
        with ThreadPoolExecutor(8) as ex: R = list(ex.map(lambda x: call(m, x, cache), it))
        json.dump(cache, open(CP, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        bad = sum(1 for r in R if not r or not isinstance(r.get("a"), dict)); usd = sum((r or {}).get("cost") or 0 for r in R)
        ans = lambda r, a: YN.get(((r or {}).get("a") or {}).get(a) if isinstance((r or {}).get("a"), dict) else None, "n")
        o = dict(unread=bad, usd=usd, axes={})
        print(f"\n{m} · 못 읽음 {bad} · ${usd:.3f}")
        for a in AXN:
            h = np.array([L[x["id"]][a] == "y" for x in it]); hm = np.array([L[x["id"]][a] in ("y", "m") for x in it])
            p = np.array([ans(r, a) == "y" for r in R]); pm = np.array([ans(r, a) in ("y", "m") for r in R])
            prec = float((W * (h & p)).sum() / max((W * p).sum(), 1e-12)); rec = float((W * (h & p)).sum() / max((W * h).sum(), 1e-12))
            k = kappa(h, p)
            z = dict(kappa=k, kappa_amb_yes=kappa(hm, pm), precision_w=prec, recall_w=rec, human_yes=int(h.sum()), llm_yes=int(p.sum()),
                     llm_amb=int(sum(ans(r, a) == "m" for r in R)), pass_=bool(k >= GATE["kappa"]))
            z["pass"] = z.pop("pass_")
            if a == "intol":
                miss = {}
                for x, hh, pp in zip(it, h, p):
                    if hh:
                        for t in (L[x["id"]].get("tg") or ["(안 고름)"]): q = miss.setdefault(t, [0, 0]); q[0] += 1; q[1] += (not pp)
                z["missed_by_target"] = {t: dict(human=v[0], llm_missed=v[1]) for t, v in miss.items()}
            o["axes"][a] = z
            print(f"  {AXN[a]}: κ {k:.2f} ({'통과' if z['pass'] else '못 넘음'}) · 애매=예 κ {z['kappa_amb_yes']:.2f} · 정밀 {prec:.2f} · 재현 {rec:.2f} (층 무게) · 사람 예 {z['human_yes']} · LLM 예 {z['llm_yes']} · LLM 애매 {z['llm_amb']}"
                  + (f" · 놓침 {z['missed_by_target']}" if a == "intol" else ""))
        out["models"][m] = o
    old = {}
    if os.path.exists(f"{SPLIT}/incivility_human.json"):
        h = json.load(open(f"{SPLIT}/incivility_human.json", encoding="utf-8")); old = {a: h["axes"][a]["kappa"] for a in AXN}
    out["old_model_kappa"] = old
    json.dump(out, open(f"{SPLIT}/incivility_llm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    Lr = ["# D101 공격성 LLM 판정 - 사람 대조 결과", "", "`python pipeline/incivility_llm.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [pipeline_gates.md](pipeline_gates.md) D101 (결과 전 커밋).", "",
          f"사람 라벨 {out['n']} 문항 (D90, 층 표본) · 통과 = 축마다 Cohen κ ≥ {GATE['kappa']} (애매 = 아니오) · 프롬프트 = docs/incivility.md 3 절 지침 그대로, 한 번만 돌림", "",
          "| 판정기 | 축 | κ | 통과 | 애매 = 예 κ | 정밀도 (층 무게) | 재현율 (층 무게) | 사람 예 · 판정 예 · 판정 애매 |", "|---|---|---|---|---|---|---|---|"]
    for a in AXN:
        if a in old: Lr.append(f"| 옛 모델 (D90 · UnSmile) | {AXN[a]} | {old[a]:.2f} | ✗ | | | | |")
    for m, o in out["models"].items():
        for a, z in o["axes"].items():
            Lr.append(f"| {m} | {AXN[a]} | {z['kappa']:.2f} | {'✓' if z['pass'] else '✗'} | {z['kappa_amb_yes']:.2f} | {z['precision_w']:.2f} | {z['recall_w']:.2f} | {z['human_yes']} · {z['llm_yes']} · {z['llm_amb']} |")
    Lr += ["", "못 읽은 답 · 비용: " + " · ".join(f"{m} {o['unread']} 개 · ${o['usd']:.3f}" for m, o in out["models"].items()), "",
           "불관용 대상 집단별 놓친 수 (사람 예 중 판정 아니오):", ""]
    for m, o in out["models"].items():
        Lr.append(f"- {m}: " + " · ".join(f"{t} {v['llm_missed']}/{v['human']}" for t, v in o["axes"]["intol"]["missed_by_target"].items()))
    open("docs/incivility_llm_report.md", "w", encoding="utf-8").write("\n".join(Lr) + "\n")


if __name__ == "__main__":
    main()
