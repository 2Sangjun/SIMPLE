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
    ("옹호와 비난", "설계만", "LLM (비난 · 옹호 대상 이름) · 설계 docs/advocacy_blame_design_1207.md, 옹호는 재실행 대기"),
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
        r["갈등 찬반 균형_옛"] = {**{x: y for x, y in b.items() if x not in ("pts", "pv", "raw", "ci")}, "pts": pts, "pv": _fold(b.get("pv"))}   # 12/07 갈등 메인을 '갈림' (= D130 댓글 맞붙음) 으로 바꿈: 내부 키 '갈등 찬반 균형' 은 그대로 두고 값만 맞붙음 줄로. 옛 접은 값은 _옛 으로 남김
        m = r.get("갈등 댓글 맞붙음")
        if isinstance(m, dict) and m.get("pts"):   # 갈림 = 맞붙음 ÷ 2 = 반응 중 소수 쪽 몫 (최대 .5)
            h2 = lambda x: None if x is None else x / 2
            r["갈등 찬반 균형"] = {**{x: y for x, y in m.items() if x not in ("pts", "pv")}, "pts": [{**p, "v": h2(p["v"]), "lo": h2(p["lo"]), "hi": h2(p["hi"])} for p in m["pts"]], "pv": h2(m.get("pv"))}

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
    put("cmap", *rd(os.path.join(ROOT, "cache", "landscape", "multiview_conflict_map_ui.json"), "④ 갈등 지도 (multiview_conflict_map_ui_data.py)"))
    if isinstance(out.get("cmap"), dict):   # 정서 자유 서술 (emotion_cb_issue.py) 을 지도 점에 겹침: 표본 댓글 본문으로 점을 찾음 (지도 점 = 본문 앞 160자)
        try:
            tx_ = json.load(open(os.path.join(ROOT, "cache", "landscape", "multiview_conflict_map_text.json"), encoding="utf-8"))
            sys.path.insert(0, os.path.join(ROOT, "pipeline"))
            import emotion_cb_issue as EI
            cwd_ = os.getcwd(); os.chdir(ROOT)
            try:
                cr_ = EI.comment_rows()
                import emotion_llm_heat as LH; CW_ = LH.place()   # D164 감정 낱말 → 4x4 칸 번호 (지도 점 색 = 히트맵 칸)
            finally: os.chdir(cwd_)
            pos_ = {}
            for k_, L_ in tx_.items():
                m_ = {}
                for j_, t_ in enumerate(L_): m_.setdefault(t_, []).append(j_)
                pos_[k_] = m_
            used_ = set()
            for x_, r_ in cr_:
                k_ = x_["issue"]; c_ = out["cmap"].get(k_)
                if c_ is None: continue
                cand_ = [j for j in pos_.get(k_, {}).get(" ".join(x_["text"].split())[:160], []) if (k_, j) not in used_]
                if not cand_: continue
                j_ = cand_[0]; used_.add((k_, j_)); e_ = c_.setdefault("ee", dict(i=[], p=[], w=[], c=[]))
                e_["i"].append(j_); e_["p"].append(None if r_["none"] else r_["pol"])
                e_["w"].append([] if r_["none"] else [[t, round(v, 3)] for t, v in sorted(r_["w"].items(), key=lambda z: -z[1])])
                cv_ = [0.0] * 16
                if not r_["none"]:
                    for t, v in r_["w"].items():
                        if t in CW_: cv_[CW_[t]] += v
                e_["c"].append(max(range(16), key=lambda j: cv_[j]) if max(cv_) > 0 else -1)   # 가장 큰 몫의 칸 (-1 = 감정 없음 · 배치 안 된 낱말뿐)
        except Exception as ex_:
            out["reasons"]["emo_map"] = "정서 지도 겹침 실패: %s" % ex_
    if isinstance(out.get("cmap"), dict):   # D166 다양성 지도: 지도 점마다 갈래 번호 (dg, -1 = 덮지 않음) · 갈래 중심 점 번호 (dc) (multiview_div_map.py)
        dm_, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_div_map.json"), "D166 다양성 지도 (multiview_div_map.py)")
        if isinstance(dm_, dict):
            for k_, c_ in out["cmap"].items():
                v_ = dm_.get(k_)
                if v_ and len(v_["g"]) == c_.get("n"): c_["dc"] = v_["c"]; c_["dg"] = v_["g"]
    if isinstance(out.get("cmap"), dict):   # D165 요구 지도 영역: 지도 점마다 요구 목적어 낱말 (ov 낱말 · op 시작 위치 · ot 번호, demand_object_map.py)
        om_, _ = rd(os.path.join(ROOT, "cache", "landscape", "demand_object_map.json"), "D165 요구 목적어 지도 (demand_object_map.py)")
        if isinstance(om_, dict):
            for k_, c_ in out["cmap"].items():
                v_ = om_.get(k_)
                if v_ and len(v_["op"]) == c_.get("n", -1) + 1: c_["ov"] = v_["ov"]; c_["op"] = v_["op"]; c_["ot"] = v_["ot"]
    if isinstance(out.get("cmap"), dict):   # 정서 퍼뜨리기 (emotion_map_spread.py): 지도 점 전부의 추정 극성 (pl x10) · 감정 있을 확률 (pe %)
        es_, _ = rd(os.path.join(ROOT, "cache", "landscape", "emotion_map_est.json"), "정서 지도 퍼뜨리기 (emotion_map_spread.py)")
        if isinstance(es_, dict):
            for k_, c_ in out["cmap"].items():
                if k_ in es_ and len(es_[k_]["pl"]) == c_["n"]: c_["pl"] = es_[k_]["pl"]; c_["pe"] = es_[k_]["pe"]
        ce_, _ = rd(os.path.join(ROOT, "cache", "landscape", "emotion_map_cell.json"), "정서 칸 퍼뜨리기 (emotion_map_cell.py)")
        if isinstance(ce_, dict):   # 지도 점 전부의 정서 칸 (ec, 이슈별 칸 몫 = 히트맵 칸 몫으로 맞춤) · 그 칸 확률 % (ecp) · 1 = LLM 판정 (ecs)
            for k_, c_ in out["cmap"].items():
                if k_ in ce_ and len(ce_[k_]["ec"]) == c_["n"]: c_["ec"] = ce_[k_]["ec"]; c_["ecp"] = ce_[k_]["ecp"]; c_["ecs"] = ce_[k_]["ecs"]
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
        if em:   # D164 정서 히트맵 (승인 전 시안, KOTE): 쾌-불쾌 4 × 각성 4 칸 몫 (중립 열 뺌, 합 100%) · 16 이슈 평균 · 칸마다 큰 라벨 2개
            from emotion_grid import GRID, COLS4
            hm_ = {}
            for k, e in em.items():
                p_ = e["평균확률"]; c_ = [0.0] * 16; lb_ = [[] for _ in range(16)]
                for l, (v, a) in GRID.items():
                    if v in COLS4 and l in p_: j_ = (a - 1) * 4 + COLS4[v]; c_[j_] += p_[l]; lb_[j_].append((l.split("(")[0].split("/")[0], p_[l]))
                t_ = sum(c_) or 1; hm_[k] = ([x / t_ for x in c_], [[l for l, _ in sorted(z, key=lambda q: -q[1])[:2]] for z in lb_], e["n"])
            b_ = [sum(h[0][j] for h in hm_.values()) / len(hm_) for j in range(16)]
            for k, (c_, lb_, n_) in hm_.items():
                if k in iss: iss[k]["emo_heat"] = {"c": [round(x, 4) for x in c_], "b": [round(x, 4) for x in b_], "lab": lb_, "n": n_}
            lh_, _ = rd(os.path.join(ROOT, "cache", "landscape", "emotion_llm_heat.json"), "D164 정서 히트맵 LLM 판 (emotion_llm_heat.py)")
            if isinstance(lh_, dict) and "_base" in lh_:   # 12/19 개정안: 칸 값 = LLM 감정 낱말 손 배치 (화면 기본). KOTE 판은 emo_heat_kote 로 남김
                for k, h_ in lh_.items():
                    if k in iss and k != "_base":
                        if "emo_heat" in iss[k]: iss[k]["emo_heat_kote"] = iss[k]["emo_heat"]
                        iss[k]["emo_heat"] = {"c": h_["c"], "b": lh_["_base"]["c"], "lab": h_["lab"], "n": h_["n"], "src": "llm", "ratio": h_["배수"], "sig": h_["갈림"]}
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
    if isinstance(iss, dict):   # 12/07 옹호와 비난 (advocacy_blame.py fold -> ab_issue.json). 없으면 비난만 llm_issue.json (책임) 에서 채움, 옹호 = None (재실행 대기)
        ab, _ = rd(os.path.join(ROOT, "cache", "landscape", "ab_issue.json"), "ab_issue")
        if ab:
            for k, r in iss.items():
                e = (ab.get("issues") or {}).get(k)
                if not e: continue
                r["ab"] = dict(src="ab", **{x: e.get(x) for x in ("n", "first", "B", "A", "B_ci", "A_ci", "targets", "rest", "conc_b", "conc_a", "eff_b", "eff_a", "clash", "ex", "bins", "slope")})
                r.setdefault("vals", {})["비난 댓글 몫"] = e["B"]; r["vals"]["옹호 댓글 몫"] = e["A"]
        else:
            li_, _ = rd(os.path.join(ROOT, "cache", "landscape", "llm_issue.json"), "llm_issue")
            for k, r in iss.items():
                e = ((li_ or {}).get("issues") or {}).get(k)
                if not e or e.get("책임_있음") is None: continue
                tg = e.get("책임_대상") or []; tot = sum(c for _, c in tg) or 1
                r["ab"] = dict(src="llm_issue", n=e["n"], first=e.get("첫날"), B=e["책임_있음"], A=None, B_ci=None, A_ci=None, targets=[[w, c, None] for w, c in tg[:6]], rest=None,
                               conc_b=(tg[0][1] / tot) if tg else None, conc_a=None, eff_b=None, eff_a=None, clash={}, ex={},
                               bins=[dict(from_day=b["from_day"], to_day=b["to_day"], n=b["n"], b=b["책임"], a=None) for b in e.get("시각칸") or []], slope={"B": (e.get("기울기") or {}).get("책임"), "A": None})
                r.setdefault("vals", {})["비난 댓글 몫"] = e["책임_있음"]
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
    if isinstance(iss, dict):   # D161 화제 이동 (초과 이동 + p, multiview_issue_drift.json) · D162 이슈 단위 갈등 대표 (multiview_issue_conflict.json 의 A), 이슈 전체 값 + 순위
        for fn, lab, key, why in (("multiview_issue_drift.json", "화제 이동", "excess", "D161 화제 이동"), ("multiview_issue_conflict.json", "갈등 대표", "A", "D162 갈등 대표"), ("multiview_issue_shape.json", "다양성 쌍거리", "pair", "다양성 보조 (댓글 쌍거리, D158)"), ("multiview_div_map.json", "다양성", "q2", "D166 개정 다양성 = 실효 갈래 수")):
            dd, _ = rd(os.path.join(ROOT, "cache", "landscape", fn), why)
            if not isinstance(dd, dict): continue
            if lab == "다양성":   # D166 개정 (12/19): 실효 갈래 수 (Hill q=2) 1000 x 20회 평균 ± sd, 전체 갈래 수 (중심 개수) 보조 (multiview_div_map.py, 댓글 1000 미만 이슈는 값 없음)
                dd = {k: {"q2": v["q2"], "sd": v["q2_sd"], "K": v["K"]} for k, v in dd.items() if v.get("q2") is not None}
            xs = {k: v[key] for k, v in dd.items() if k in iss and (lab != "화제 이동" or v["p"] < .05)}   # p>=.05 는 '이동 없음' (값 없음)
            o = sorted(xs, key=lambda k: -xs[k])
            for k, r in iss.items():
                r.setdefault("vals", {})[lab] = xs.get(k); r.setdefault("ci", {})[lab] = None; r.setdefault("rank", {})[lab] = o.index(k) + 1 if k in xs else None
                if lab == "다양성": r["div_sd"] = (dd.get(k) or {}).get("sd"); r["div_all"] = (dd.get(k) or {}).get("K")
                if lab == "화제 이동": r["drift_p"] = (dd.get(k) or {}).get("p"); r["drift_excess"] = (dd.get(k) or {}).get("excess")
        dr_, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_drift_dir.json"), "화제 이동 방향 낱말 (탐색)")
        if isinstance(dr_, dict):   # 이동 p<.05 이슈만, 출발 · 도착 낱말은 서술일 뿐 검정 아님
            for k, r in iss.items():
                v_ = dr_.get(k)
                if v_ and (r.get("vals") or {}).get("화제 이동") is not None:
                    r["drift_dir"] = {"fr": [w[0] for w in v_["fr"][:4]], "to": [w[0] for w in v_["to"][:4]], "start": v_.get("start"), "end": v_.get("end")}
    if isinstance(iss, dict):   # 요구 워드 클라우드 (demand_cloud.py, 탐색): 이슈 대 나머지 로그 승산비 상위 낱말, 분류 없음
        OBJ_ = os.path.exists(os.path.join(ROOT, "cache", "landscape", "demand_object.json"))   # D165 (12/19 승인): 목적어 구름 (demand_object.py), 없으면 옛 구름
        dc_, _ = rd(os.path.join(ROOT, "cache", "landscape", "demand_object.json" if OBJ_ else "demand_cloud.json"), "D165 요구 목적어 구름" if OBJ_ else "요구 워드 클라우드 (탐색)")
        if isinstance(dc_, dict):
            for k, r in iss.items():
                v_ = dc_.get(k)
                if v_:
                    r["demand_words"] = [] if v_.get("구름없음") else v_["낱말"]; r["demand_n"] = v_["요구댓글"]
                    if OBJ_: r["demand_obj"] = {"n": v_["목적어댓글"], "share": v_["몫"], "none": bool(v_.get("구름없음"))}
        df_, _ = rd(os.path.join(ROOT, "cache", "landscape", "demand_object_df.json" if OBJ_ else "demand_cloud_df.json"), "요구 낱말 빈도표 (닮은 이슈)")
        if isinstance(df_, dict):   # 이슈별 낱말 분포 사이 Jensen-Shannon 거리 (log2, 0~1), 가장 가까운 3 이슈를 카드에 (서술용, 검정 아님)
            import numpy as _np
            ks_ = [k for k in df_ if k in iss and df_[k] and not (iss[k].get("demand_obj") or {}).get("none")]; V_ = sorted({w for k in ks_ for w in df_[k]}); ix_ = {w: i for i, w in enumerate(V_)}
            M_ = _np.zeros((len(ks_), len(V_)))
            for i, k in enumerate(ks_):
                for w, v in df_[k].items(): M_[i, ix_[w]] = v
            P_ = M_ / _np.maximum(M_.sum(1, keepdims=True), 1)
            def _kl(a, b):
                z = a > 0; return float(_np.sum(a[z] * _np.log2(a[z] / b[z])))
            nis_ = {}   # 공통 요구 낱말 = 이슈의 2/3 이상 (16 중 10) 에 나오는 낱말, 고유 = 이슈 대 나머지 승산비 상위 중 공통이 아닌 낱말
            for k in ks_:
                for w in df_[k]: nis_[w] = nis_.get(w, 0) + 1
            com_ = {w for w, c_ in nis_.items() if c_ >= _np.ceil(len(ks_) * 2 / 3)}
            for k in ks_:
                n_ = int(iss[k].get("demand_n") or 0)
                if not n_: continue
                if not com_: continue   # 공통 낱말이 없으면 (목적어 구름은 이슈마다 달라 대개 없음) 나누지 않고 구름 하나로
                iss[k]["demand_com"] = sorted(([w, v / n_] for w, v in df_[k].items() if w in com_), key=lambda z: -z[1])[:6]
                iss[k]["demand_uni"] = [[x[0], x[2] / n_] for x in iss[k].get("demand_words", []) if x[0] not in com_][:6]
            for i, k in enumerate(ks_):
                ds = []
                for j, k2 in enumerate(ks_):
                    if j != i: m_ = (P_[i] + P_[j]) / 2; ds.append((.5 * _kl(P_[i], m_) + .5 * _kl(P_[j], m_), k2))
                ds.sort(); iss[k]["demand_sim"] = [[k2, round(d_, 2)] for d_, k2 in ds[:3]]
    if isinstance(iss, dict):   # 정서 LLM 자유 서술 (emotion_cb_issue.py, 탐색): 극성 분포 + 이슈 대 나머지 승산비 낱말
        ec_, _ = rd(os.path.join(ROOT, "cache", "landscape", "emotion_cb_issue.json"), "정서 자유 서술 (탐색)")
        if isinstance(ec_, dict):
            for k, r in iss.items():
                v_ = ec_.get(k)
                if v_: r["emo_words"] = v_["낱말"]; r["emo_top"] = v_.get("상위"); r["emo_llm"] = dict(n=v_["n"], ne=v_["감정"], none=v_["없음몫"], neg=v_["부정몫"], pos=v_["긍정몫"], mean=v_["평균극성"], dist=v_["극성분포"])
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
    if isinstance(iss, dict):   # 파급력 주제 흐름 (multiview_issue_topic_blocks.py): 시간순 24 건 칸마다 덩어리 크기 · 대표 제목
        tb, _ = rd(os.path.join(ROOT, "cache", "landscape", "multiview_issue_topic_blocks.json"), "주제 흐름 칸")
        if isinstance(tb, dict):
            for k, r in iss.items():
                if k in tb: r["topic_blocks"] = tb[k]
    if isinstance(it, dict):   # 창 선택 (12/03): 24 · 48 h 로 시작한 시간 줄을 alt 로 붙임 (메인 줄만). 주제 수는 기사 24 건 고정이라 창 선택 없음
        MAINT = ("댓글 흐름", "갈등 찬반 균형", "보편성 전체 말")
        for w in (24,):
            a_, _ = rd(os.path.join(ROOT, "cache", "landscape", f"multiview_issue_time_w{w}.json"), f"시간 줄 {w}h")
            c_, _ = rd(os.path.join(ROOT, "cache", "landscape", f"multiview_issue_cpair_time_w{w}.json"), f"댓글 쌍거리 {w}h")
            for k in it:
                for lab, row in ((a_ or {}).get(k) or {}).items():
                    if isinstance(row, dict) and lab in MAINT and lab in it[k] and isinstance(it[k][lab], dict):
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
    out["universality"] = universality()
    lx, _ = rd(os.path.join(ROOT, "cache", "universality", "lex_level.json"), "lex_level")
    li, _ = rd(os.path.join(ROOT, "cache", "landscape", "lex_issue.json"), "lex_issue")
    out["lex"] = {"issues": li, "level": lx}
    out["status"] = [{"name": n, "state": s, "note": t} for n, s, t in STATUS]
    for x in out["status"]:  # 결과 파일이 생기면 상태 문구만 바꿈 (식 · 문턱은 안 만듦)
        if x["name"] == "보편성" and out["universality"]["stage1"]:
            x["state"] = "단계 1 만"
    return out

if __name__ == "__main__":
    b = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(b, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(OUT, os.path.getsize(OUT), "bytes; null:", list(b["reasons"]))
