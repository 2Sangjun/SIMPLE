# -*- coding: utf-8 -*-
"""
이슈 = 사람이 넣은 사건 키워드의 합집합 (12/01 개발자 '이슈는 사건보다 큰 것' · '저렇게 하자' · '북한도 비슷하게') - D110
이슈 시험: '이 이름 밑에 다음 주에 새 사건이 생기면 같은 이슈로 부를 만한가'. 사건 = 한 번 일어나고 끝나는 일, 주제 = 이슈 여럿을 담는 큰 영역.
기사 (제목) 가 사건 키워드 규칙에 걸리면 그 사건 기사 · 사건의 합집합이 이슈. 한 기사가 사건 둘에 걸려도 됨 (겹침을 보고서에 적음).
규칙: 사건 = 낱말 모두 제목에 (AND), 낱말 안 '/' = 또는.
특검 (9/21 ~ 10/6, 네 키워드 주제 섞음) 은 사건별 기사 수를 이미 보고 나서 정리함 (결과 뒤 - D110 에 밝힘). **북한은 규칙을 세기 전에 고정.**
python pipeline/issue_keywords.py
"""
import itertools, json, os, re, sys
import numpy as np
from email.utils import parsedate_to_datetime
from datetime import datetime, timedelta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import topics

# 이슈 이름 -> {사건 이름: [낱말 (또는 = '/')]}
SPECIAL = {
    "부캉이": {"부캉이": ["부캉이"]},
    "특검 재판": {"김건희 매관매직 상고": ["매관매직"], "김건희 위증": ["위증"], "로저비비에 선물 (김기현)": ["로저비비", "김기현"], "추경호 표결 방해 구형": ["추경호"],
              "박성재 내란 구형": ["박성재"], "여인형 계엄 가담 선고": ["여인형"], "윤석열 선거법 결심": ["선거법"], "김건희 특검 통일교 수사": ["통일교"]},
    "조희대 사법부 갈등": {"대법관 재제청": ["재제청"], "내란특수본 구성": ["특수본"]},
    "선관위 특검": {"선관위 대외비 (주진우)": ["주진우"], "선관위 감사원 입찰": ["감사원", "선관위"], "선관위 노태악 출국금지": ["노태악"]},
    "조작기소 특검법 공방": {"조작기소 특검법": ["조작기소"], "공소취소": ["공소취소"], "한동훈 특검법 (김승원)": ["김승원"]},
}
NK = {
    "바이낸스 해킹 (북한 가상자산)": {"바이낸스 8조 해킹": ["바이낸스"], "북한 해커 비트코인": ["비트코인", "해커"], "북한 피싱 · 해킹 조직": ["피싱/해킹조직"]},
    "북한 무력시위": {"600㎜ 방사포 사격": ["방사포"], "무인기 · 드론 공개": ["무인기/무인항공"], "집속탄두 위력시험": ["집속탄"], "탄도미사일 발사": ["탄도미사일/발사체"],
                  "무인항공기술 전시회": ["전시회", "김정은"], "해안포 (강화도)": ["해안포"], "아이언메이스 비난": ["아이언메이스"]},
    "대남 확성기 · 군사회담": {"대남 확성기": ["확성기"], "군사회담 제안": ["군사회담"]},
    "북미 대화 · 북한 외교": {"트럼프 · 김정은 대화": ["트럼프", "대화"], "루비오 · 국무 대화": ["국무", "김정은"], "스위스 외무장관 방북": ["스위스"], "최선희": ["최선희"], "한미일 외교장관 비핵화": ["한미일"]},
    "한미동맹 · 전작권 공방": {"한미동맹 (오세훈)": ["한미동맹"], "전작권": ["전작권"], "한미 정보협력": ["정보협력"]},
}
# 지방선거 (12/01 초안 docs/issue_jibang_draft.md, 기사 수를 본 뒤 정함 - 결과 뒤). 투표율 속보 남김 · 지역 단체장 안 묶음
JB = {
    "사전투표 · 투표율": {"사전투표": ["사전투표"], "투표율": ["투표율"]},
    "투표용지 부족 사태": {"투표용지 부족": ["투표용지/투표지", "부족"], "선관위 책임 · 사과": ["선관위", "사태/사과/책임"]},
    "서울시장 대결": {"정원오 · 오세훈": ["정원오/오세훈"]},
    "여야 막판 유세 · 심판론": {"당 대표 유세": ["장동혁/정청래"], "막판 총력전": ["막판/총력전/심판"]},
    "출구조사 · 개표 · 당선": {"출구조사": ["출구조사"], "개표": ["개표"], "당선": ["당선"]},
    "여론조사 · 판세": {"여론조사": ["여론조사"], "판세 · 격전지": ["우세/경합/격전지"]},
}
BULLETIN = re.compile(r"속보|(오전|오후|정오)\s*\d+시|\d+시\s*(현재|기준)|\d+\.\d+%")   # 시각 · 수치형 속보 (민감도 보고만)
SRC = [("특검 (9/21 ~ 10/6, 네 주제 섞음)", ["특검", "선관위특검", "조작기소특검", "부캉이"], SPECIAL, datetime(2026, 9, 21), datetime(2026, 10, 7)), ("북한 (10/30 ~ 11/02)", ["북한"], NK, datetime(2026, 10, 30), datetime(2026, 11, 3))]
SRC_ALL = SRC + [("지방선거 (5/25 ~ 6/5)", ["지방선거"], JB, datetime(2026, 5, 1), datetime(2026, 7, 1))]   # 지방선거는 bodies.json 이 없어 거르기 · 넓히기 (SRC 만 도는 옛 스크립트) 에서 뺌
KW = "cache/landscape/issue_keywords.json"


def _src_from_input():
    """이슈 규칙을 입력에서 (공개판). 1) 환경 변수 ISSUES 가 가리키는 JSON (docs/data_schema.md '이슈 규칙'), 2) 없으면 주제 하나 = 이슈 하나.
    위 SPECIAL · NK · JB 는 개발 자료 (특검 · 북한 · 지방선거) 의 규칙이라, 그 주제가 없으면 쓰지 않는다."""
    p = os.getenv("ISSUES")
    if p:
        out = []
        for g in json.load(open(p, encoding="utf-8"))["groups"]:
            ts = g["topics"]; TT = topics.load()
            d0 = datetime.fromisoformat(g.get("from") or min(TT[t].get("from", "1900-01-01") for t in ts))
            d1 = datetime.fromisoformat(g.get("to") or max(TT[t].get("to", "2999-12-31") for t in ts)) + timedelta(days=1)
            out.append((g["name"], ts, g["issues"], d0, d1))
        return out
    TT = topics.load()
    if any(t in TT and os.path.isdir(TT[t]["d"]) for t in ("특검", "북한")): return None     # 개발 자료가 있으면 위 규칙 그대로
    have = [t for t, v in TT.items() if os.path.exists(f"{v['d']}/bodies.json") and os.path.exists(f"{v['d']}/bodies.jsonl")]
    return [(t, [t], {t: {t: []}}, datetime(1900, 1, 1), datetime(2999, 1, 1)) for t in have]   # 낱말 없음 = 모든 기사


if (_S := _src_from_input()) is not None: SRC_ALL = SRC = _S


def pub_dates(T):
    """url -> 기사 시각. 지방선거 원 말뭉치는 bodies.json 이 없어 data.json 에서."""
    if T == "지방선거":
        return {b["url"].split("?")[0]: parsedate_to_datetime(b["pubDate"]).replace(tzinfo=None) for b in json.load(open("cache/지방_선거/all_now_naver/data.json", encoding="utf-8"))["articles"]}
    return {b["url"].split("?")[0]: parsedate_to_datetime(b["pubDate"]).replace(tzinfo=None) for b in json.load(open(f"{topics.load()[T]['d']}/bodies.json", encoding="utf-8"))}


def members(which="main"):
    """이슈 소속 (12/01 결과 뒤 수정): main = 제목에 사건 낱말 모두 (본 분석), upper = 제목 또는 본문 전문 (D111 검색 분포, 상한 보고만)."""
    return {n: {i: v[which] for i, v in d.items()} for n, d in json.load(open(KW, encoding="utf-8")).items()}


def hit(t, ws): return all(any(x in t for x in w.split("/")) for w in ws)


def main():
    L = ["# 이슈 = 사건 키워드의 합집합 (D110, 방법 확인용)", "", "`python pipeline/issue_keywords.py`. 사건 = 낱말 모두 제목에 (AND, '/' = 또는), 이슈 = 사건의 합집합. 매칭 (D111) = 네이버 검색처럼 제목 또는 본문 전문에 낱말 모두 (전문 없으면 앞부분).", ""]
    out = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        A = {}
        if ts == ["지방선거"]:   # 원 말뭉치엔 bodies 가 없음: 기사 = data.json, 전문 = 지방선거_새표본 bodies.jsonl 에 있는 같은 기사 (URL 같은 것만)
            for b in json.load(open("cache/지방_선거/all_now_naver/data.json", encoding="utf-8"))["articles"]:
                A.setdefault(b["url"].split("?")[0], (b["title"], parsedate_to_datetime(b["pubDate"]).replace(tzinfo=None), ""))
            ts = ["지방선거_새표본"]
        else:
          for T in ts:
            for b in json.load(open(f"{topics.load()[T]['d']}/bodies.json", encoding="utf-8")):
                t = parsedate_to_datetime(b["pubDate"]).replace(tzinfo=None)
                if d0 <= t < d1: A.setdefault(b["url"].split("?")[0], (b["title"], t, b["text"]))
        full = {}
        for T in ts:
            for ln in open(f"{topics.load()[T]['d']}/bodies.jsonl", encoding="utf-8"):
                r = json.loads(ln)
                if r.get("body"): full.setdefault(r["url"].split("?")[0], r["body"])
        U = list(A); ti = [A[u][0] for u in U]; tx = [A[u][0] + " " + full.get(u, A[u][2]) for u in U]   # D111: 제목 + 본문 전문 (없으면 앞부분)
        print(name, "전문 있는 기사", sum(u in full for u in U), "/", len(U))
        evT = {(i, e): {k for k, t in enumerate(ti) if hit(t, ws)} for i, E in EV.items() for e, ws in E.items()}
        ev = {(i, e): {k for k, t in enumerate(tx) if hit(t, ws)} | evT[(i, e)] for i, E in EV.items() for e, ws in E.items()}   # 제목 또는 (제목 + 앞부분) 에 낱말 모두
        issT = {i: set().union(*[s for (ii, _), s in evT.items() if ii == i]) for i in EV}
        iss = {i: set().union(*[s for (ii, _), s in ev.items() if ii == i]) for i in EV}
        L += [f"## {name} - 기사 {len(ti):,}", "", "| 이슈 | 제목만 | 제목 + 전문 | 사건 (제목 + 전문 기사) |", "|---|---|---|---|"]
        bul = {k for k, t in enumerate(ti) if BULLETIN.search(t)} if EV is JB else set()
        for i in sorted(iss, key=lambda i: -len(iss[i])): L.append(f"| {i} | {len(issT[i])} | {len(iss[i])} | " + " · ".join(f"{e} {len(s)}" for (ii, e), s in ev.items() if ii == i) + " |")
        if bul: L += ["", f"민감도 (시각 · 수치형 속보 {len(bul)} 건, 본 값은 남긴 쪽): " + " · ".join(f"{i} {len(iss[i])} → {len(iss[i] - bul)}" for i in sorted(iss, key=lambda i: -len(iss[i])))]
        cov = set().union(*iss.values()); covT = set().union(*issT.values())
        L += ["", f"어느 이슈에도 안 걸린 기사: 제목만 {len(ti) - len(covT)} ({(len(ti) - len(covT)) / len(ti):.0%}) → 제목 + 전문 {len(ti) - len(cov)} ({(len(ti) - len(cov)) / len(ti):.0%})", "",
              "본문에서만 걸린 기사 예 (이슈마다 무작위 6 개, 씨앗 111 - 맞는지 눈으로 볼 것):", ""]
        rg = np.random.default_rng(111)
        for i in iss:
            ex = sorted(iss[i] - issT[i]); pk = rg.choice(ex, size=min(6, len(ex)), replace=False) if ex else []
            L += [f"- **{i}** (+{len(ex)})"] + [f"  - {ti[k][:60]}" for k in pk]
        L += [""]
        ov = [(a, b, len(iss[a] & iss[b])) for a, b in itertools.combinations(iss, 2) if iss[a] & iss[b]]
        L += ["이슈끼리 겹침: " + (" · ".join(f"{a} ∩ {b} {n}" for a, b, n in ov) if ov else "없음"), ""]
        oe = [(a[1], b[1], len(ev[a] & ev[b])) for a, b in itertools.combinations(ev, 2) if a[0] != b[0] and ev[a] & ev[b] and len(ev[a] & ev[b]) >= 3]
        L += ["사건끼리 겹침 (이슈가 다른 쌍, 3 건 이상): " + (" · ".join(f"{a} ∩ {b} {n}" for a, b, n in oe) if oe else "없음"), ""]
        L += ["안 걸린 기사 예 (앞 12 개):", ""] + [f"- {ti[k][:60]}" for k in [k for k in range(len(ti)) if k not in cov][:12]] + [""]
        out[name] = {i: {"main": sorted(U[k] for k in issT[i]), "upper": sorted(U[k] for k in iss[i])} for i in iss}
    json.dump(out, open(KW, "w", encoding="utf-8"), ensure_ascii=False)
    open("docs/issue_keywords_report.md", "w", encoding="utf-8").write(chr(10).join(L) + chr(10))
    print(chr(10).join(L))


if __name__ == "__main__":
    main()
