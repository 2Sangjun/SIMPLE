# -*- coding: utf-8 -*-
"""
D128 갈등 적대 발전 (설계 docs/hostile_dev_design.md, 돌리기 전에 커밋). 적대 = 불관용.
  사람 라벨 200 (D90) -> 개발 100 · 시험 100 (불관용 사람 라벨 층별, 시드 128). 프롬프트 v2 = D101 지침 + 대상 집단 예시 보강.
  판정 = 같은 질문 3 번 (온도 .5) 의 다수결 (2 이상 예). 개발 100 에서만 지침을 한 번 고칠 수 있음 (V3, 밝힘). 시험 100 은 마지막에 한 번.
  python pipeline/incivility_llm2.py dev      -> 개발 100 (v2 · 기준선) 결과
  python pipeline/incivility_llm2.py test     -> 시험 100 (기준선 = D101 캐시, v2 다수결) - 통과 = 불관용 κ >= .61
  결과: cache/hostile/civil_llm2.json · docs/hostile_dev_report.md
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import requests
from dotenv import load_dotenv
from incivility_human import kappa
from measures import GATE

load_dotenv(); CP = "cache/hostile/civil_llm2.json"; _L = threading.Lock(); MODEL = "Qwen3.8-Flash-Next-NVFP4"; NV = 3
URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/chat/completions"
GUIDE_V2 = """너는 뉴스 댓글을 코딩하는 연구 보조다. 댓글 하나를 두 축에서 따로 판정한다 (둘 다 예일 수 있음).

[무례] (예 / 아니오 / 애매): 욕설 · 비속어, 사람에 대한 모욕 · 비하 별명 · 외모 · 지능 깎아내리기, 조롱 · 비꼬기로 깎아내림이 하나라도 있으면 예.
날 선 비판 · 반대 · 요구 ('해체하라', '사퇴하라', '틀렸다') 만 있으면 아니오 (강한 의견 ≠ 무례).

[불관용] (예 / 아니오 / 애매): 사람 개인이 아니라 **집단**을 깎아내리거나 배제 · 혐오하면 예. 집단 표지가 댓글에 직접 있어야 한다. 집단 종류와 표현 유형:
- 정치 성향 집단: 지지층 · 정당 지지자 전체를 낮추는 별명이나 일반화 ("OO 지지자는 다 ~", "2찍", "개딸", "좌빨", "수박", "빨갱이"). 정당 · 정부 · 특정 정치인 비판만 있으면 아니오.
- 지역: 특정 지역 사람 · 출신을 낮추는 말이나 일반화 ("전라도 놈들", "경상도 ~", "홍어", "서울 사람 ~", "지방 사람 ~").
- 국적 · 민족: 다른 나라 · 민족 · 이주민 · 외국인을 낮추는 말이나 일반화 ("짱깨", "쪽바리", "조선족 ~", "외노자는 ~", "다문화 ~").
- 성별 · 성소수자: 성별 전체 혐오 ("김치녀", "한남", "여자는 ~", "남자는 ~"), 성소수자 비하.
- 연령 · 장애 · 종교: 세대 · 노인 · 청소년 비하 ("틀딱", "급식충", "MZ는 ~"), 장애 비하로 쓴 말, 종교 집단 전체 비하 ("개독 ~").
- 직업 · 계층 · 직군 집단 전체 일반화 ("기레기는 다 ~" 처럼 집단 전체를 낮추는 말) 도 예.
한 사람 · 한 정치인 · 한 기관만 욕하면 아니오 (그건 무례). 집단 표지가 있어도 사실 진술만 하고 깎아내림이 없으면 아니오.
예이면 대상 집단 종류를 고른다 (정치 성향 · 지역 · 성별 · 국적 / 민족 · 기타).

애매는 아껴 쓴다."""


def prompt(x, guide):
    return (f"{guide}\n\n[댓글이 달린 기사 제목] {x['title']}\n[댓글] {' '.join(x['text'].split())}\n\n"
            '출력은 JSON 하나만: {"inc": "예" | "아니오" | "애매", "intol": "예" | "아니오" | "애매", "tg": [대상 집단, 불관용이 예일 때만]}')


def ask(x, guide, v, temp, cache, tag):
    ck = f"{tag}|{x['id']}|{v}"
    if ck in cache: return cache[ck]
    for t in range(10**9):                                    # 서버가 돌아올 때까지 무한 재시도 (키 문제 401 만 멈춤)
        try:
            r = requests.post(URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, timeout=300,
                              json={"model": MODEL, "messages": [{"role": "user", "content": prompt(x, guide)}], "temperature": temp, "max_tokens": 6000, "stream": False})
            if r.status_code == 401: sys.exit(f"401: {r.text[:100]}")
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"] or ""
                try: a = json.loads(txt[txt.rindex("{"):txt.rindex("}") + 1])
                except Exception: a = None
                cache[ck] = a
                with _L: json.dump(cache, open(CP, "w", encoding="utf-8"), ensure_ascii=False)
                return a
            print("  ", r.status_code, r.text[:80], flush=True)
        except Exception as e: print("  다시", str(e)[:80], flush=True)
        time.sleep(min(2 ** min(t, 6), 60))
    return None


def split():
    X = json.load(open("cache/hostile/civil_items.json", encoding="utf-8")); L = json.load(open("cache/hostile/civil_labels.json", encoding="utf-8"))
    it = [x for x in X["items"] if x["id"] in L and L[x["id"]].get("inc") and L[x["id"]].get("intol")]
    rg = np.random.default_rng(128); dev, test = [], []
    for lab in ("y", "n", "m"):
        g = [x for x in it if L[x["id"]]["intol"] == lab]; g = [g[i] for i in rg.permutation(len(g))]; h = len(g) // 2
        dev += g[:h]; test += g[h:]
    return L, sorted(dev, key=lambda x: x["id"]), sorted(test, key=lambda x: x["id"])


def maj(rs, ax): return sum(1 for a in rs if isinstance(a, dict) and a.get(ax) == "예") >= 2


def run(items, L, cache, guide, tag):
    def one(x): return [ask(x, guide, v, .5, cache, tag) for v in range(NV)]
    with ThreadPoolExecutor(2) as ex: return list(ex.map(one, items))


def main():
    ph = sys.argv[1] if len(sys.argv) > 1 else "dev"; L, dev, test = split(); items = dev if ph == "dev" else test
    cache = json.load(open(CP, encoding="utf-8")) if os.path.exists(CP) else {}
    print(f"{ph} {len(items)} 문항 (개발 {len(dev)} · 시험 {len(test)})", flush=True)
    R = run(items, L, cache, GUIDE_V2, "v2"); o = {}
    base = json.load(open("cache/hostile/civil_llm.json", encoding="utf-8"))
    for ax in ("inc", "intol"):
        h = np.array([L[x["id"]][ax] == "y" for x in items]); p = np.array([maj(r, ax) for r in R])
        b = np.array([((base.get(f"local:{MODEL}|{x['id']}") or {}).get("a") or {}).get(ax) == "예" for x in items])
        o[ax] = dict(kappa_v2=kappa(h, p), kappa_base=kappa(h, b), human_yes=int(h.sum()), v2_yes=int(p.sum()), base_yes=int(b.sum()))
        print(ax, o[ax], flush=True)
    o["pass_intol"] = bool(o["intol"]["kappa_v2"] >= GATE["kappa"])
    miss = {}
    for x, r in zip(items, R):
        if L[x["id"]]["intol"] == "y":
            for t in (L[x["id"]].get("tg") or ["(안 고름)"]): q = miss.setdefault(t, [0, 0]); q[0] += 1; q[1] += (not maj(r, "intol"))
    o["missed_by_target"] = miss
    rep = f"# D128 갈등 적대 - {'개발 100 (참고)' if ph == 'dev' else '시험 100 (통과 판정)'}\n\n`python pipeline/incivility_llm2.py {ph}`. 설계 = [hostile_dev_design.md](hostile_dev_design.md).\n\n| 축 | 기준선 κ (D101 지침) | v2 다수결 κ | 사람 예 | v2 예 | 기준선 예 |\n|---|---|---|---|---|---|\n"
    for ax, nm in (("inc", "무례"), ("intol", "불관용 (= 적대)")): z = o[ax]; rep += f"| {nm} | {z['kappa_base']:.2f} | {z['kappa_v2']:.2f} | {z['human_yes']} | {z['v2_yes']} | {z['base_yes']} |\n"
    rep += f"\n통과 (불관용 κ ≥ {GATE['kappa']}): {'예' if o['pass_intol'] else '아니오'}\n\n놓친 수 (사람 예 중 v2 아니오, 대상별): " + " · ".join(f"{t} {v[1]}/{v[0]}" for t, v in miss.items()) + "\n"
    open(f"docs/hostile_dev_report_{ph}.md", "w", encoding="utf-8").write(rep); json.dump(o, open(f"cache/hostile/civil_llm2_{ph}.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__": main()
