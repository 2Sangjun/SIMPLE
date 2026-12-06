# -*- coding: utf-8 -*-
"""Multi-View 화면 자료 합치기. python pipeline/multiview_ui_data.py  -> cache/landscape/multiview_ui.json
읽기만 함 (수집 · LLM 호출 없음). 없는 파일은 null + 사유. 화면 (multiview_ui.py) 은 build() 결과 하나만 읽음."""
import json, os, glob, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from axes import SPLIT
except Exception:
    SPLIT = os.getenv("SPLIT_DIR", "cache/spread_demo_1103")
SPLIT_DIR = SPLIT if os.path.isabs(SPLIT) else os.path.join(ROOT, SPLIT)
OUT = os.path.join(ROOT, "cache", "landscape", "multiview_ui.json")
# 관점 7 개 상태 = docs/multiview_design.md ★ 표의 '상태' 열 (12/01)
STATUS = [
    ("참여도", "초벌", "메타 · 초벌 값 있음"),
    ("갈등", "초벌", "메타 · 초벌 값 있음 (한 표 · 반응 무게)"),
    ("지지도", "설계만", "LLM (대상 뽑기 + 입장) · D114 대상 뽑기 시험 중"),
    ("파급력", "초벌", "임베딩 · 초벌 값 있음"),
    ("복잡도", "초벌", "임베딩 · LLM · 초벌 값 있음"),
    ("이슈 생애", "초벌", "메타 · 곡선 있음"),
    ("보편성", "설계만", "LLM · 임베딩 · D115 단계 1 만 있음"),
]

def rd(path, why):
    """(내용, 사유). 없거나 깨졌으면 (None, 사유)."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, why + " - 파일 없음"
    except Exception as e:
        return None, why + " - 읽기 실패 (%s)" % type(e).__name__

def support():
    files = sorted(glob.glob(os.path.join(ROOT, "cache", "support", "open_*.json")))
    if not files:
        return {"status": "대기", "reason": "D114 대상 뽑기 결과 없음 (cache/support/open_*.json)", "topics": {}}
    topics = {}
    for p in files:
        d, why = rd(p, "support")
        t = os.path.basename(p)[5:-5]
        if not isinstance(d, dict):
            topics[t] = {"error": why}; continue
        tg = {}
        for blk in d.values():
            for r in (blk.get("res") or []) if isinstance(blk, dict) else []:
                tn = r.get("target")
                if tn is None:
                    continue
                x = tg.setdefault(tn, {"plus": 0, "minus": 0, "zero": 0})
                x["plus" if r.get("dir") == "+" else "minus" if r.get("dir") == "-" else "zero"] += 1
        n = sum(len(b.get("res") or []) for b in d.values() if isinstance(b, dict))
        topics[t] = {"n_judged": n, "n_blocks": len(d), "targets": tg}
    return {"status": "실행 중", "reason": "D114 일부 결과 (미완) - 대상별 +/− 건수는 시험 표본", "topics": topics}

def universality():
    s, why = rd(os.path.join(ROOT, "cache", "universality", "s.json"), "D115 단계 1")
    st2 = sorted(glob.glob(os.path.join(ROOT, "cache", "universality", "rho*.json")) + glob.glob(os.path.join(ROOT, "cache", "universality", "stage2*.json")))
    stage2 = None
    if st2:
        stage2, _ = rd(st2[0], "D115 단계 2")
    return {"stage1": s, "stage1_reason": why, "stage2": stage2,
            "stage2_status": None if stage2 else "대기", "stage2_reason": None if stage2 else "단계 2 (집단 범위 ρ) 결과 없음"}

def corpus_labels():
    """이슈 키 앞 두 글자 = 원천 말뭉치 이름 앞 두 글자 (issue_keywords.SRC). 이슈 소속 주제가 아님 -> 묶음 라벨로만 씀."""
    import re
    try:
        src = open(os.path.join(ROOT, "pipeline", "issue_keywords.py"), encoding="utf-8").read()
    except Exception:
        return {}
    out = {}
    for m in re.finditer(r'\("([^"(]+?)\s*\((\d+/\d+)\s*~\s*(\d+/\d+)', src):
        out[m.group(1).strip()[:2]] = "%s~%s 묶음" % (m.group(2), m.group(3))
    return out

# 화면 이름 (12/01 개발자 '한 단어 내지 한 키워드 구절로'). 키 · 캐시 · 소속 규칙 (issue_keywords.py) 은 그대로, 화면 표시만 바꿈
SHORT = {"부캉이": "부캉이", "특검 재판": "특검 재판", "조희대 사법부 갈등": "조희대 대법원장", "선관위 특검": "선관위 특검", "조작기소 특검법 공방": "조작기소 특검법 공소취소",
         "바이낸스 해킹 (북한 가상자산)": "북한 해킹", "북한 무력시위": "북한 방사포", "대남 확성기 · 군사회담": "대남 확성기", "북미 대화 · 북한 외교": "북미 대화", "한미동맹 · 전작권 공방": "전작권",
         "사전투표 · 투표율": "사전투표", "투표용지 부족 사태": "투표용지 부족", "서울시장 대결": "서울시장 후보", "여야 막판 유세 · 심판론": "막판 유세", "출구조사 · 개표 · 당선": "출구조사", "여론조사 · 판세": "여론조사 판세"}  # D127: 화면 이름 = 수집에 쓴 검색어


def label_issues(iss):
    """이슈마다 label (이름만) · corpus (묶음 라벨) 추가. 키는 그대로."""
    if not isinstance(iss, dict):
        return iss
    cl = corpus_labels()
    for k, v in iss.items():
        if isinstance(v, dict):
            pre, _, nm = k.partition(" · ")
            v["label"] = SHORT.get(nm, nm) if nm else k; v["full"] = nm or k
            v["corpus"] = cl.get(pre, pre + " 묶음") if nm else ""
    sa = sec_all()
    for k, v in iss.items():
        if isinstance(v, dict) and k in sa: v["sec_all"] = sa[k]
    return iss

SECS = ["정치", "경제", "사회", "생활/문화", "IT/과학", "세계", "오피니언", "연예", "스포츠", "기타"]
def sec_all():
    """12/03 이슈 지형 줄 끝 섹션 몫 막대: 이슈에 든 기사 전체의 네이버 섹션 (D136 sections.json). 섹션 못 받은 기사는 기타."""
    try:
        import multiview_issue as MI
        sm = json.load(open(os.path.join(ROOT, "cache", "section", "sections.json"), encoding="utf-8")); F = MI.members("main"); out = {}
        for name, ts, *_ in MI.SRC_ALL:
            for i, v in F[name].items():
                n = [0] * len(SECS)
                for u in v:
                    a = (sm.get(u) or {}).get("act"); n[SECS.index(a) if a in SECS else len(SECS) - 1] += 1
                out[f"{name[:2]} · {i}"] = {"cats": SECS, "n": n}
        return out
    except Exception:
        return {}

def pair_dist():
    """12/03 복잡도 탐색 행 '평균 쌍 거리' (cx_pair, docs/measure_card_pairdist_draft.md). 이슈 기사 쌍 1 - cos 평균, 이슈 전체 값만 (시간 줄 없음). cache/landscape/multiview_issue_pair.json 에 저장해 재사용."""
    f = os.path.join(ROOT, "cache", "landscape", "multiview_issue_pair.json")
    if os.path.exists(f):
        return json.load(open(f, encoding="utf-8"))
    try:
        import multiview_issue as MI, multiview_issue_free as FR
        import numpy as np
        F = MI.members("main"); out = {}
        for name, ts, *_ in MI.SRC_ALL:
            D, row, day = MI.combine(ts)
            for i, v in F[name].items():
                idx = np.array([row[u] for u in v if u in row])
                if len(idx) > 1: out[f"{name[:2]} · {i}"] = FR.free(D["X"][idx])[0]
        json.dump(out, open(f, "w", encoding="utf-8"), ensure_ascii=False); return out
    except Exception:
        return {}

def _fold(w):
    return None if w is None else 2 * min(w, 1 - w)

def balance_rows(it):
    """12/03 D138 갈등 찬반 균형 (댓글 작성 시각 창) = 1 - |공감 - 비공감| ÷ 합 = 2 min(w, 1 - w), w = 반응 무게 (비공감 몫). D130 에서 같은 정보라 맞붙음으로 대신했던 것을 개발자 요청으로 첫 줄에 다시 씀.
    반응 무게 줄에서 접어 만듦 (같은 창 · 같은 점). 구간은 접은 값 범위."""
    for k, r in it.items():
        b = r.get("갈등 반응 무게") if isinstance(r, dict) else None
        if not b: continue
        pts = []
        for p in b.get("pts") or []:
            q = dict(p); q["v"] = _fold(p["v"]); a, c = _fold(p["lo"]), _fold(p["hi"])
            q["lo"], q["hi"] = (min(a, c), 1.0 if p["lo"] <= .5 <= p["hi"] else max(a, c)); pts.append(q)
        r["갈등 공감 방향"] = {**{x: y for x, y in b.items() if x not in ("pts", "pv", "raw", "ci")}, "pts": [{**p, "v": 1 - 2 * p["v"], "lo": 1 - 2 * p["hi"], "hi": 1 - 2 * p["lo"]} for p in b.get("pts") or []], "pv": None if b.get("pv") is None else 1 - 2 * b["pv"]}   # 12/03 공감 +1 ↔ 비공감 −1 (반응 무게 뒤집음)
        r["갈등 찬반 균형"] = {**{x: y for x, y in b.items() if x not in ("pts", "pv", "raw", "ci")}, "pts": pts, "pv": _fold(b.get("pv"))}

# D126 이슈 수집 창 늘리기 (D122) 기사 목록 -> 이슈 생애 곡선에 합침. 기사 수만 (댓글 · 본문 없음), 기존 곡선에 있는 날은 건드리지 않고 없는 날만 더함.
EXT = {"특검 · 부캉이": ["부캉이"], "특검 · 조작기소 특검법 공방": ["조작기소 특검법", "공소취소"], "특검 · 선관위 특검": ["선관위 특검"],
       "북한 · 바이낸스 해킹 (북한 가상자산)": ["북한 해킹"], "북한 · 북한 무력시위": ["북한 방사포"], "북한 · 북미 대화 · 북한 외교": ["북미 대화"], "북한 · 한미동맹 · 전작권 공방": ["전작권"],
       "특검 · 특검 재판": ["특검 재판"], "특검 · 조희대 사법부 갈등": ["조희대 대법원장"], "북한 · 대남 확성기 · 군사회담": ["대남 확성기"],
       "지방 · 사전투표 · 투표율": ["사전투표"], "지방 · 투표용지 부족 사태": ["투표용지 부족"], "지방 · 서울시장 대결": ["서울시장 후보"],
       "지방 · 여야 막판 유세 · 심판론": ["막판 유세"], "지방 · 출구조사 · 개표 · 당선": ["출구조사"], "지방 · 여론조사 · 판세": ["여론조사 판세"]}
ALIVE = 0.25

def extend_curves(iss):
    from collections import Counter
    for k, r in iss.items():
        c = r.get("curve"); kws = [m for kk, m in EXT.items() if k.startswith(kk.split(" (")[0])]
        if not c or not kws: continue
        have = set(c["days"]); extra = Counter(); seen = set()
        for kw in kws[0]:
            f = os.path.join(ROOT, "cache", "issue_extend", kw + ".json")
            if not os.path.exists(f): continue
            for a in json.load(open(f, encoding="utf-8")).get("arts", []):
                if a["link"] in seen: continue
                seen.add(a["link"])
                if a["pubDate"] not in have: extra[a["pubDate"]] += 1
        if not extra: continue
        d = dict(zip(c["days"], zip(c["art"], c["com"]))); ext = sorted(extra)
        for dd in ext: d[dd] = (extra[dd], None)
        ds = sorted(d); art = [d[x][0] for x in ds]; pk = max(art)
        c.update(days=ds, art=art, com=[d[x][1] for x in ds], peak_share=pk / sum(art), alive=sum(1 for x in art if x >= ALIVE * pk), span=len(ds), first=ds[0], last=ds[-1],
                 peak_day=ds[art.index(pk)], ext=ext)

def build():
    out = {"built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "reasons": {}}
    def put(key, val, why):
        out[key] = val
        if val is None: out["reasons"][key] = why
    iss, why = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue.json"), "이슈 단위 자료 (multiview_issue.py, 이슈 규칙 issue_keywords.py 가 있어야 생김)")
    if isinstance(iss, dict): extend_curves(iss)
    put("issues", label_issues(iss), why)
    put("issue_time", *rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_time.json"), "issue_time (D117)"))
    it, iss = out.get("issue_time"), out.get("issues")
    if isinstance(it, dict): balance_rows(it)
    if isinstance(it, dict) and isinstance(iss, dict):   # D121 댓글 거리 기간 값 · 순위를 이슈 값에 합침 (화면 관점 탭용)
        xs = {k: it[k]["댓글 거리"]["pv"] for k in iss if k in it and (it[k].get("댓글 거리") or {}).get("pv") is not None}; o = sorted(xs, key=lambda k: -xs[k])
        for k, r in iss.items():
            r.setdefault("vals", {})["댓글 거리"] = xs.get(k); r.setdefault("ci", {})["댓글 거리"] = (it.get(k, {}).get("댓글 거리") or {}).get("ci")
            r.setdefault("rank", {})["댓글 거리"] = o.index(k) + 1 if k in xs else None
    if isinstance(it, dict) and isinstance(iss, dict):   # D141 참여도 세부 세 줄 (댓글 시각 창) 기간 값 · 순위
        for lab in ("답글 이어짐", "집중도", "지속성"):
            xs = {k: it[k][lab]["pv"] for k in iss if k in it and (it[k].get(lab) or {}).get("pv") is not None}; o = sorted(xs, key=lambda k: -xs[k])
            for k, r in iss.items():
                r.setdefault("vals", {})[lab] = xs.get(k); r.setdefault("ci", {})[lab] = None; r.setdefault("rank", {})[lab] = o.index(k) + 1 if k in xs else None
    if isinstance(iss, dict):   # D150 · D151 (12/06 초안) 공통 시간축 자료: 날짜별 댓글 · 관점 줄 · 기울기 (multiview_issue_trend.py)
        tr, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_trend.json"), "issue_trend")
        for k, r in iss.items():
            if tr and k in tr: r["trend"] = tr[k]
    if isinstance(iss, dict):   # 12/06 파급력 갈래 수 · 이슈 생애 반응 속도 (multiview_issue_branches.py, 이슈 전체 값)
        br, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_branches.json"), "issue_branches")
        for k, r in iss.items():
            b = (br or {}).get(k) or {}
            r.setdefault("vals", {})["갈래 수"] = b.get("갈래수"); r["vals"]["반응 속도"] = b.get("지연중앙_h"); r["vals"]["반응 속도 n"] = b.get("n_지연"); r["branches"] = b.get("갈래")
    if isinstance(iss, dict):   # 12/06 정서 = KOTE 분류기 (emotion_kote.py, 범주 묶음 = emotion_cats.py) 범주 top1 · 있음 몫
        em, _ = rd(os.path.join(ROOT, "cache", "landscape", "emotion_issue.json"), "emotion_issue")
        if em:
            from emotion_cats import EMO_CATS, EMO_ETC, CAT2NAME
            MC = [c for c in EMO_CATS if c["main"]]
            den = {k: max(1 - (e.get("범주_top1") or {}).get("anger", 0.0), 1e-6) for k, e in em.items()}
            tot = sum(e["n"] for e in em.values())
            base = {c["key"]: sum((e.get("범주_top1") or {}).get(c["key"], 0) / den[k] * e["n"] for k, e in em.items()) / tot for c in MC}
            for k, r in iss.items():
                e = em.get(k)
                if not e: continue
                cs = e.get("범주_top1") or {}; ang = cs.get("anger", 0.0); dn = max(1 - ang, 1e-6)
                top = sorted(((c["key"], cs.get(c["key"], 0.0) / dn) for c in MC), key=lambda x: -x[1])
                r["emo"] = dict(n=e["n"], anger=ang, etc=cs.get("etc", 0.0) / dn, top=[[CAT2NAME[x], v, x] for x, v in top],
                                more=sorted(([CAT2NAME[c["key"]], cs.get(c["key"], 0.0) / dn - base[c["key"]]] for c in MC), key=lambda x: -x[1])[:3],
                                ex=e.get("예") or {})
                r.setdefault("vals", {})["분노 1순위 몫"] = ang      # 12/06 정합성 #8: 분노 계열이 1순위인 댓글 몫 (확률 평균 · 문턱 넘음 몫과 다름)
                r["vals"]["정서 1순위 몫"] = top[0][1]
                for x, v in top: r["vals"]["정서: " + CAT2NAME[x]] = v
    if isinstance(iss, dict):   # 12/06 요구 = 문형 · 낱말 사전 (demand_lex.py) 유형별 댓글 몫
        dm, _ = rd(os.path.join(ROOT, "cache", "landscape", "demand_issue.json"), "demand_issue")
        if dm:
            from emotion_cats import DEMAND_TYPES
            DI = (dm.get("issues") or {})
            DE, _ = rd(os.path.join(ROOT, "cache", "landscape", "demand_free_embed.json"), "demand_free_embed"); DE = DE or {}
            for k, r in iss.items():
                d = DI.get(k)
                if not d: continue
                ty = [[t["name"], (d.get("유형", {}).get(t["key"]) or {}).get("전체몫", 0.0), (d.get("유형", {}).get(t["key"]) or {}).get("n", 0), t["key"]] for t in DEMAND_TYPES]
                ex = {t["key"]: [dict(t=x.get("sent") or x["text"], w=x.get("word"), tier=x.get("tier")) for x in (dm.get("examples") or {}).get(f"{k}|{t['key']}", [])] for t in DEMAND_TYPES}   # 근거 문장 · 낱말 (demand_lex.evidence)
                r["dem"] = dict(n=d["n"], share=d["요구몫"], types=sorted(ty, key=lambda x: -x[1]), none=1 - d["요구몫"], ex=ex)
                r.setdefault("vals", {})["유형 요구 댓글 몫"] = d["요구몫"]      # 12/06 정합성 #1: 사전 7 유형 낱말 + 요구 문형 (문형만 센 '문형 요구 몫' 과 다름)
                fe = (DE.get("이슈") or {}).get(k)
                if fe:   # 요구 내용 묶음 (D148, demand_free_embed.py): 문형 요구 몫 · 막연만 몫 · 상위 3 이름 (내용 있는 요구 댓글 중 몫)
                    r["dem"]["free"] = dict(share=fe["요구몫"], vague=fe["막연만몫"], top=fe["상위"], spread=fe["흩어짐"],
                                            only={c["이름"]: c["주제전용"] for c in DE.get("묶음", []) if c.get("주제전용")})
                    r["vals"]["문형 요구 댓글 몫"] = fe["요구몫"]
                for nm, sh, _n, _k in ty: r["vals"]["요구: " + nm] = sh
    if isinstance(it, dict) and isinstance(iss, dict):   # D138참여도 첫 줄 댓글 흐름 + 갈등 찬반 균형: 관점 화면용 이슈 전체 값 (댓글 흐름 = 창별 log(1+시간당 댓글) 평균, 찬반 균형은 접은 pv)
        for lab in ("댓글 흐름", "갈등 찬반 균형", "갈등 공감 방향", "보편성 전체 말", "보편성 집단 말", "보편성 집단 종류"):   # 12/03: 보편성 세 줄도 이슈 전체 값 (pv) + 순위를 채움 (빠져 있어 오른쪽 칸이 비었음)
            xs = {}
            for k in iss:
                row = it.get(k, {}).get(lab) or {}
                if row.get("pv") is not None: xs[k] = row["pv"]
                elif lab == "댓글 흐름" and row.get("pts"):
                    vs = [p["v"] for p in row["pts"] if p.get("v") is not None]
                    if vs: xs[k] = sum(vs) / len(vs)
            o = sorted(xs, key=lambda k: -xs[k])
            for k, r in iss.items():
                r.setdefault("vals", {})[lab] = xs.get(k); r.setdefault("ci", {})[lab] = None; r.setdefault("rank", {})[lab] = o.index(k) + 1 if k in xs else None
    if isinstance(iss, dict):   # 평균 쌍 거리 (탐색 등급) 이슈 전체 값 + 순위
        pd_ = pair_dist(); o = sorted(pd_, key=lambda k: -pd_[k])
        for k, r in iss.items():
            if k in pd_:
                r.setdefault("vals", {})["복잡도 쌍거리"] = pd_[k]; r.setdefault("ci", {})["복잡도 쌍거리"] = None; r.setdefault("rank", {})["복잡도 쌍거리"] = o.index(k) + 1
    if isinstance(iss, dict):   # D140 파급력 주제 수 (기사 임베딩 덩어리 수) 이슈 전체 값 + 순위 (multiview_issue_topics.py, 시간 줄 없음)
        tc, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_topics.json"), "D140 주제 수")
        if isinstance(tc, dict):
            o = sorted(tc, key=lambda k: -tc[k])
            for k, r in iss.items():
                if k in tc:
                    r.setdefault("vals", {})["파급력 주제 수"] = tc[k]; r.setdefault("ci", {})["파급력 주제 수"] = None; r.setdefault("rank", {})["파급력 주제 수"] = o.index(k) + 1
    if isinstance(it, dict):   # 복잡도 댓글 쌍거리 시간 줄 (multiview_issue_cpair.py --time)
        ct_, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_cpair_time.json"), "댓글 쌍거리 시간 줄")
        if isinstance(ct_, dict):
            for k, s_ in ct_.items():
                if k in it: it[k]["복잡도 댓글 쌍거리"] = s_
    if isinstance(it, dict):   # 파급력 주제 수 시간 줄 (multiview_issue_topics.py --time): 시각 가까운 기사 24 건의 덩어리 수
        tt, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_topics_time.json"), "주제 수 시간 줄")
        if isinstance(tt, dict):
            for k, s in tt.items():
                if k in it: it[k]["파급력 주제 수"] = s
    if isinstance(it, dict):   # 창 선택 (12/03): 24 · 48 h 로 시작한 시간 줄을 alt 로 붙임 (메인 줄만). 주제 수는 기사 24 건 고정이라 창 선택 없음
        MAINT = ("댓글 흐름", "갈등 찬반 균형", "보편성 전체 말")
        for w in (24,):
            a_, _ = rd(os.path.join(ROOT, "cache", "landscape", f"multiview_issue_time_w{w}.json"), f"시간 줄 {w}h")
            c_, _ = rd(os.path.join(ROOT, "cache", "landscape", f"multiview_issue_cpair_time_w{w}.json"), f"댓글 쌍거리 {w}h")
            for k in it:
                for lab, row in ((a_ or {}).get(k) or {}).items():
                    if isinstance(row, dict) and (lab in MAINT or lab.startswith("지지도: ")) and lab in it[k] and isinstance(it[k][lab], dict):
                        it[k][lab].setdefault("alt", {})[str(w)] = {x: row[x] for x in ("pts", "pv", "W", "Rt", "readable") if x in row}
                if isinstance(c_, dict) and k in c_ and isinstance(it[k].get("복잡도 댓글 쌍거리"), dict):
                    it[k]["복잡도 댓글 쌍거리"].setdefault("alt", {})[str(w)] = {x: c_[k][x] for x in ("pts", "W", "Rt", "readable") if x in c_[k]}
    if isinstance(iss, dict):   # D145 복잡도 댓글 쌍거리 (기사 방향 뺌) 이슈 전체 값 + 순위 (multiview_issue_cpair.py, 시간 줄 없음)
        cp, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_cpair.json"), "D145 댓글 쌍거리")
        if isinstance(cp, dict):
            o = sorted(cp, key=lambda k: -cp[k])
            for k, r in iss.items():
                if k in cp:
                    r.setdefault("vals", {})["복잡도 댓글 쌍거리"] = cp[k]; r.setdefault("ci", {})["복잡도 댓글 쌍거리"] = None; r.setdefault("rank", {})["복잡도 댓글 쌍거리"] = o.index(k) + 1
    raw, why = rd(os.path.join(SPLIT_DIR, "multiview_raw.json"), "topics")
    put("topics", raw and {"topic": raw.get("topic"), "ref": raw.get("ref"), "note": raw.get("note")}, why)
    sp, why = rd(os.path.join(SPLIT_DIR, "multiview_spread_tangle.json"), "spread_win")
    put("spread_win", sp and {"win": sp.get("win"), "discr": sp.get("discr"), "rule": sp.get("rule")}, why)
    rs, why = rd(os.path.join(SPLIT_DIR, "multiview_resolution_d107.json"), "resolution")
    put("resolution", rs and {k: rs.get(k) for k in ("res", "cases", "gate", "rho_spread_complex", "rho_n")}, why)
    out["support"] = support()
    out["universality"] = universality()
    lx, _ = rd(os.path.join(ROOT, "cache", "universality", "lex_level.json"), "lex_level")
    li, _ = rd(os.path.join(ROOT, "cache", "landscape", "lex_issue.json"), "lex_issue")
    out["lex"] = {"issues": li, "level": lx, "targets": {os.path.basename(f)[4:-5]: json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(ROOT, "cache", "support", "lex_*.json")))}}
    out["status"] = [{"name": n, "state": s, "note": t} for n, s, t in STATUS]
    for x in out["status"]:  # 결과 파일이 생기면 상태 문구만 바꿈 (식 · 문턱은 안 만듦)
        if x["name"] == "지지도" and out["support"]["status"] == "실행 중":
            x["state"] = "실행 중"
        if x["name"] == "보편성" and out["universality"]["stage1"]:
            x["state"] = "단계 1 만"
    return out

if __name__ == "__main__":
    b = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(b, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(OUT, os.path.getsize(OUT), "bytes; null:", list(b["reasons"]))
