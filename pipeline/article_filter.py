# -*- coding: utf-8 -*-
"""
기사 거르기 - 쟁점을 묶기 전에, 키워드 퍼짐을 잴 수 없는 기사를 뺀다.

    네이버 검색은 키워드가 기사 **전문 어디에** 있어도 잡는다. 우리는 **제목 + 본문 앞 512 토큰**만 임베딩한다 (export_bodies.compose, D01).
    둘 다 '의심'일 뿐이고, 제목에 키워드가 든 기사들의 98% 보다 멀 때만 뺀다 (가까우면 벡터가 이미 주제 언저리 - 문자열만 없다).
    1) 측정 구멍 (무료)  키워드가 제목에도 임베딩 글에도 없다 -> 뺀다. 벡터가 키워드와 이어진 부분을 아예 보지 못한다
                        (예: 종합 뉴스 · 헤드라인 모음이 1000자 뒤에 '부캉이'를 한 줄 - 벡터는 아시안게임 이야기)
    2) 모음 (무료)      제목 꼴(라인업 · 헤드라인 · 주요 일정 · 오늘아침 · 이슈N · 外 ...) 또는 본문 항목 기호 3개 이상.
                        사람 정답 88 에서 재현 0.71 (Jev 모음 판정 0.57), 정밀 0.71 (experiments/jev/roundup_rule.py)
                        통째로 빼지 않고 **키워드 꼭지만 떼어** (본문을 줄 · 항목 기호 · 번호 · 화자로 조각내 키워드 든 조각, 길이 상한 없음 - D04)
                        그 꼭지가 키워드와 이어졌는지 Jev 에게 묻는다 (about 0 -> 뺀다). 남기면 지도 벡터도 그 꼭지 (map_spread_data 가 piece 를 임베딩).
                        모음은 퍼짐이 아니라 포장이라 꼭지만 쓴다
    3) 단일 기사         묻지 않고 남긴다 (D05, 2026-10-28). 관계 없는 기사는 거리 R 이 지도 바깥에 놓는다.
                        그 전에는 제목 + 앞 600자로 Jev 에게 관계를 물어 0 이면 뺐는데, 전문을 읽은 사람 정답과 0.59 로 거르지 않음 0.67 보다 나빴다
                        (뺀 33 가운데 19 가 사람은 남김 - experiments/evidence/t6_human.py). 넓은 키워드(특검)는 관계 판단 자체가 흐려서,
                        기사마다 판정하지 않고 좁은 키워드로 다시 모은다 (선행연구도 검색어 단계에서 푼다 - Stryker et al. 2006 · King et al. 2017)
    제목에 키워드가 있는 기사는 묻지 않고 남긴다 (표본 판정 95 ~ 100% 가 주로 그 이야기).

    판정 = judge.py (Jev). 비용은 모음 기사 수에 비례 (주제당 $0.001 안팎).
    결과 cache/filter/{주제}.json = {url: {"rule": "title|lead|hole", "kind", "about", "keep", "piece"?, "v": 4}} - v 4 인 url 은 다시 묻지 않는다.
    사람 확인용 표본: cache/filter/{주제}_check.md (뺀 것 · 남긴 것 무작위 15개씩)
"""
import json, os, random, re

import numpy as np

CACHE = "cache/filter"
FAR_Q = 0.98          # 의심 기사는 제목에 키워드가 든 기사들의 이 분위수보다 멀 때만 뺀다
B_SIZE = 20


def lead_of(text):
    """bodies 의 text (= 임베딩 글, 제목 \\n\\n 앞부분) -> 앞부분 (공백 정리). 이미 512 토큰에서 잘린 글이라 더 자르지 않는다"""
    return " ".join((text or "").split("\n\n", 1)[-1].split())


ROUND_TITLE = re.compile(r"라인업|헤드라인|주요\s?일정|브리핑|오늘아침|뉴스\s?\d|이슈\s?\d|外|짤e몽땅|관풍루|뉴스나우|이 시각|미리 보는|간추린|종합뉴스|아침 신문|조간")
MARK = re.compile(r"^\s*([◇▲■◆●○☞▶►]|\d{1,2}\.\s|<\d+>)")
SEP = re.compile(r"\n+|(?=[◇▲■◆●○☞▶►]\s?)|(?=\s\d{1,2}\.\s)|(?=<\d+>)|(?=진행자\s?>)|(?=[◎☏]\s?)")


def segments(body):
    """본문 -> 조각 (줄 · 항목 기호 · 번호 꼭지 · 화자 바뀜에서 자름, 15자 밑은 버림)"""
    return [s.strip() for s in SEP.split(body or "") if s and len(s.strip()) >= 15]


def is_roundup(title, body):
    return bool(ROUND_TITLE.search(title or "")) or sum(bool(MARK.match(s)) for s in segments(body)) >= 3


def piece_of(body, kre, cap=None):
    """키워드 든 조각을 차례대로 이어 붙인 것 (모음 기사의 키워드 꼭지). 상한 없음 (D04, 10/28 - 600 이던 때와 cos 중앙 1.00, T5)"""
    out = []
    for s in segments(body):
        if kre.search(s) and s not in out: out.append(s)
    return " / ".join(out)[:cap]


def _about(kw):
    return {"type": "choice", "instructions": f"이 기사의 앞부분은 '{kw}'와 어떤 관계인가?",
            "criteria": {"2": f"주된 내용이 '{kw}' 이야기",
                         "1": f"다른 이야기를 하지만 '{kw}'와 같은 사건 · 수사 · 재판 · 인물 · 장소 · 현상에 직접 이어진 내용이 나온다 (헷갈리면 이것)",
                         "0": f"'{kw}'와 이어진 내용이 앞부분에 없다 (키워드가 이름만 스치듯 나오는 것 포함)"}}


def judge(it, kw):
    """모음 기사의 떼어 온 꼭지 -> about (0 · 1 · 2) | None. 질문 글은 시험(filter_v2.py)과 같다 - 캐시도 같이 쓴다.
    단일 기사는 묻지 않는다 (D05). _about 은 그때의 단일 기사 질문 - 근거 실험(t45 · t6)이 같은 캐시 열쇠로 다시 읽는다"""
    import judge as J
    a = J.ask(f"'{kw}' 키워드로 모은 뉴스 기사 '{it['ti'][:90]}' 에서 '{kw}'가 나온 부분만 떼어 온 것\n{it['piece']}",
              {"about": {"type": "choice", "instructions": f"떼어 온 이 부분은 '{kw}'와 어떤 관계인가?",
                         "criteria": {"2": f"'{kw}' 이야기다", "1": f"다른 이야기지만 '{kw}'와 같은 사건 · 수사 · 재판 · 인물 · 장소 · 현상에 직접 이어진 내용이다",
                                      "0": f"'{kw}'가 이름만 스치듯 나올 뿐 이어진 내용이 없다"}}})
    return int(a["about"]["c"]) if a else None


def filter_articles(name, kws, A, B, X=None, full=None):
    """A = 기사 [{u, ti}], B = {url: {text}}, X = 기사 벡터 (A 와 같은 차례, 단위), full = {url: 본문 전문} (없으면 앞부분)
       -> 남길 기사 번호 집합, 셈, {url: 떼어 온 꼭지} (남긴 모음 기사)"""
    import judge as J
    kre = re.compile("|".join(map(re.escape, kws))); kw = kws[0]; full = full or {}
    os.makedirs(CACHE, exist_ok=True); path = f"{CACHE}/{name}.json"
    res = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
    ver = 4      # 4 (10/28): 단일 기사는 묻지 않음 (D05) · 꼭지 상한 없음 (D04). 3 은 10/26 에 버린 넓은 키워드 질문 ('그 키워드가 기소한 사건들')
    todo = []
    for i, a in enumerate(A):
        u = a["u"]; lead = lead_of(B[u]["text"]) if u in B else ""
        if kre.search(a["ti"]): res[u] = {"rule": "title", "keep": True}
        elif not kre.search(lead): res[u] = {"rule": "hole", "keep": False}
        elif res.get(u, {}).get("v") != ver:
            body = full.get(u) or lead
            if not is_roundup(a["ti"], body): res[u] = {"rule": "lead", "kind": "단일", "keep": True, "v": ver}
            else: todo.append({"u": u, "ti": a["ti"], "piece": piece_of(body, kre) or None})
    got = J.many(lambda it: judge(it, kw), [it for it in todo if it["piece"]])
    got = iter(got)
    for it in todo:
        r = {"rule": "lead", "kind": "모음", "v": ver}
        if it["piece"]:
            ab = next(got); ab = 1 if ab is None else ab           # 판정을 못 받으면 남긴다 (빼는 쪽만 조심)
            r.update(about=ab, keep=ab != 0, piece=it["piece"])
        else: r["keep"] = False                                  # 모음인데 키워드 꼭지를 못 떼면 잴 것이 없다
        res[it["u"]] = r
    if todo: print(f"  {name} 거르기 판정 Jev {J.USE['calls']}회 · ${J.USE['usd']:.4f}", flush=True)
    # 멀리 - 의심 기사(측정 구멍 · 모음 · 무관)라도 제목에 키워드가 든 기사들 98% 안쪽이면 남긴다. 벡터가 이미 그 주제 언저리에 있다
    #   (특검: 측정 구멍 253 가운데 191 은 조희대 · 한동훈 같은 같은 정국 기사 - 문자열 '특검'만 없다. 부캉이: 구멍 · 모음은 모두 98% 밖)
    #   넓은 키워드(특검)에서 Jev '무관'을 살리지 않는 안은 10/26 시험 후 버렸다 - 살아난 194 가운데 김건희 항소심 · 여인형 · 곽종근 · 이배용처럼
    #   특검이 기소한 재판이 많다 (Jev 가 '특검' 낱말만 보고 무관이라 함). 거리 규칙이 Jev 의 틀림을 고치고 있었다
    if X is not None:
        ti = [i for i, a in enumerate(A) if res[a["u"]]["rule"] == "title" and np.linalg.norm(X[i]) > 0]       # 벡터 없는 기사(0 줄)는 빼고
        o = X[ti].mean(0); o /= np.linalg.norm(o); dd = 1 - X @ o
        p98 = float(np.quantile(dd[ti], FAR_Q))
        for i, a in enumerate(A):                                # keep = 규칙 · Jev 의 답 그대로, near_kept = 거리로 다시 남김 (최종 = 둘 중 하나)
            r = res[a["u"]]; r["far"] = bool(dd[i] > p98)
            if not r["keep"] and not r["far"]: r["near_kept"] = True
            else: r.pop("near_kept", None)
    # 거리까지 잰 뒤에 쓴다 (10/28 전에는 그 앞에 써서 far 가 남지 않았다)
    json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    fin = lambda r: r.get("keep", True) or bool(r.get("near_kept"))
    keep = {i for i, a in enumerate(A) if fin(res.get(a["u"], {}))}
    st = {"all": len(A), "title": sum(res[a["u"]]["rule"] == "title" for a in A), "hole": sum(res[a["u"]]["rule"] == "hole" for a in A),
          "lead": sum(res[a["u"]]["rule"] == "lead" for a in A),
          "roundup": sum(res[a["u"]].get("kind") == "모음" for a in A), "unrelated": sum(res[a["u"]].get("about") == 0 and res[a["u"]].get("kind") != "모음" for a in A),
          "side": sum(res[a["u"]].get("about") == 1 and res[a["u"]].get("kind") != "모음" for a in A), "near_kept": sum(bool(res[a["u"]].get("near_kept")) for a in A), "keep": len(keep)}
    pieces = {a["u"]: res[a["u"]]["piece"] for i, a in enumerate(A) if i in keep and res[a["u"]].get("piece")}
    st["piece"] = len(pieces); st["judge"] = "jev"
    # 사람 확인용 표본
    rng = random.Random(name); dropped = [a for a in A if not fin(res[a["u"]])]; kept = [a for a in A if res[a["u"]]["rule"] == "lead" and res[a["u"]]["keep"]]
    with open(f"{CACHE}/{name}_check.md", "w", encoding="utf-8") as f:
        f.write(f"# {name} 거르기 확인 표본\n\n제목에 키워드가 없고 앞부분에 있는 기사 가운데 Jev 가 뺀 것 · 남긴 것. 맞으면 O, 틀리면 X 를 적어 주세요.\n\n")
        for lab, S in (("뺀 것", dropped), ("의심이지만 가까워 남긴 것", [a for a in A if res[a["u"]].get("near_kept")]), ("남긴 것 (앞부분에 키워드)", kept)):
            f.write(f"## {lab}\n\n| 판정 | 기사 | 앞부분 | O/X |\n|---|---|---|---|\n")
            for a in rng.sample(S, min(15, len(S))):
                r = res[a["u"]]; f.write(f"| {r.get('kind', '구멍')} · {r.get('about', '-')}{' · 멂' if r.get('far') else ''} | {a['ti'][:60]} | {lead_of(B[a['u']]['text'])[:140]}… | |\n")
            f.write("\n")
    print(f"  {name} 거르기: 기사 {st['all']} · 제목에 키워드 {st['title']} · 측정 구멍 {st['hole']} · 앞부분에만 {st['lead']} (모음 {st['roundup']} · 무관 {st['unrelated']} · 곁가지 {st['side']})"
          f" · 의심이지만 가까워 남김 {st['near_kept']} · **뺌 {st['all'] - st['keep']}** · 남김 {st['keep']} (꼭지만 {st['piece']})", flush=True)
    return keep, st, pieces
