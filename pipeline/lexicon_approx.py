# -*- coding: utf-8 -*-
"""
서버(LLM) 없이 사전으로 근사한 임시판 - 서버가 돌아오면 LLM 판정으로 바꿈. 등급 = 탐색, 이름에 _lex.
  D115 단계 2 근사: 글마다 범위 0 · 1 · 2 를 '범위 말' 사전으로 (사전은 돌리기 전 고정, 결과 보고 안 고침)
  D114 근사: 대상 = 기사 제목 고유명사 위 N (기사 몫 순), 방향 = 감정 말 사전 (+ / − / 0)
python pipeline/lexicon_approx.py [주제 ...]  ->  cache/universality/lex_level.json · cache/support/lex_{주제}.json · docs/lexicon_approx_report.md
"""
import json, os, re, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from multiview_raw import rows, ok

# --- 사전 (고정) ---
ALL_RE = re.compile(r"(온 ?국민|전 ?국민|국민 ?(?!의 ?힘|의힘)|우리 ?사회|대한민국|우리 ?나라|모든 ?(사람|국민|시민)|누구나|모두의|사회 ?전체|전 ?사회)")
GRP_RE = re.compile(r"(청년|젊은 ?세대|[2-3]0 ?대|노인|중장년|세대|여성|남성|자영업|소상공인|노동자|직장인|근로자|공무원|군인|경찰|학생|학부모|청소년|주민|서민|취약계층|농민|기업|업계|지지층|유권자|보수|진보|야당|여당|영남|호남|수도권|지역)")
NEG = ["쓰레기", "개판", "미쳤", "미친", "범죄", "구속", "처벌", "탄핵", "내란", "사기", "거짓", "뻔뻔", "부끄", "한심", "꼴", "죄", "책임져", "사퇴", "물러", "수사", "역겹", "혐오", "싫", "나쁜", "적폐", "망", "추악", "파렴치", "반역", "매국", "빨갱이", "쓸어", "감옥", "심판", "규탄", "비리", "특혜", "폭력", "독재", "선동"]
POS = ["응원", "지지", "잘한", "잘했", "훌륭", "감사", "존경", "믿", "최고", "화이팅", "파이팅", "당선", "칭찬", "옳", "정의", "대단", "멋", "든든", "좋은", "찬성", "힘내", "고맙", "축하", "박수", "수고"]
NT = 12
DUP = {"윤석열": "尹", "이재명": "李", "민주": "민주당", "김정": "김정은", "부캉": "부캉이", "주애": "김주애"}   # 같은 대상의 다른 부름 - 앞 것이 있으면 뒤 것은 뺌 (별칭으로 이미 셈)
PLACE = set("서울 대구 부산 인천 광주 대전 울산 세종 경기 강원 충북 충남 전북 전남 경북 경남 제주 부산시 서울시 대구시 경남도 경북도 전남도 충남도 충북도 북항 한국 국내 정부 지역 시장 도지사 후보 선거 지방선거".split())
ALIAS = {"李": ["이재명", "이 대통령"], "尹": ["윤석열", "윤 전 대통령"], "與": ["여당"], "野": ["야당"], "靑": ["대통령실", "청와대"], "朴": ["박근혜"], "文": ["문재인"], "韓": ["한동훈"], "부캉이": ["부캉"], "김주애": ["주애"]}


def level(t):
    return 2 if ALL_RE.search(t) else 1 if GRP_RE.search(t) else 0


def direction(t):
    n = sum(t.count(w) for w in NEG); p = sum(t.count(w) for w in POS)
    return "-" if n > p else "+" if p > n else "0"


def comments(v):
    return [" ".join(c["text"].split()) for x in rows(f"{v['d']}/full_comments.jsonl") for c in x.get("comments", []) if ok(c)]


def main(argv):
    from support_targets import ents
    tp = topics.load(); os.makedirs("cache/support", exist_ok=True); os.makedirs("cache/universality", exist_ok=True)
    L = ["# 사전 근사 임시판 (탐색 등급, LLM 판정 대신)", "", "`python pipeline/lexicon_approx.py`. 사전은 돌리기 전 고정. 서버가 돌아오면 D114 · D115 단계 2 를 LLM 으로 바꿈.", "",
         "## D115 단계 2 근사: 범위 0 · 1 · 2 비율 (2 = 사회 전체 말, 1 = 집단 말, 0 = 없음)", "", "| 주제 | 기사 / 댓글 | 수 | 0 | 1 | 2 | 평균 | 임베딩 s 와 스피어만 ρ |", "|---|---|---|---|---|---|---|---|"]
    lv = {}; sup = ["", "## D114 근사: 대상별 댓글 수 · 방향 (+ / − / 0)", ""]
    for T in (argv or list(tp)):
        if T not in tp: print("건너뜀", T); continue
        v = tp[T]; arts = AX.J(T, "base").get("articles", []); ti = [a["ti"] for a in arts]; cm = comments(v)
        rho = {}
        for kind, xs in (("기사", ti), ("댓글", cm)):
            if not xs: continue
            ls = np.array([level(t) for t in xs]); c = np.bincount(ls, minlength=3) / max(len(ls), 1)
            lv[f"{T}|{kind}"] = dict(n=len(ls), p0=float(c[0]), p1=float(c[1]), p2=float(c[2]), mean=float(ls.mean()) if len(ls) else None)
            rr = "-"
            if kind == "기사":
                try:
                    from universality_embed import anchors, score
                    from ref_sections import topic_emb
                    from scipy.stats import spearmanr
                    E = topic_emb(T); A, G = anchors(); ks = [i for i, a in enumerate(arts) if a["u"] in E or a["u"].split("?")[0] in E]
                    s, _ = score(np.array([E[arts[i]["u"]] if arts[i]["u"] in E else E[arts[i]["u"].split("?")[0]] for i in ks]), A, G)
                    rr = f"{spearmanr(s, ls[ks])[0]:.2f}"; lv[f"{T}|{kind}"]["rho_s"] = float(rr)
                except Exception as e: rr = "계산 못 함 (%s)" % type(e).__name__
            L.append(f"| {T} | {kind} | {len(ls)} | {c[0]:.0%} | {c[1]:.0%} | {c[2]:.0%} | {ls.mean():.2f} | {rr} |")
        cnt = Counter(f for t in ti for f in ents(t) if f not in PLACE); top = [w for w, _ in cnt.most_common(NT)]
        tg = {w: Counter() for w in top}
        for t in cm:
            d = direction(t)
            for w in top:
                if any(a in t for a in [w] + ALIAS.get(w, [])): tg[w][d] += 1
        json.dump({"targets": {w: dict(c) for w, c in tg.items()}, "n_comments": len(cm), "method": "lexicon (탐색)"}, open(f"cache/support/lex_{T}.json", "w", encoding="utf-8"), ensure_ascii=False)
        sup += [f"**{T}** (기사 제목 고유명사 위 {NT}, 댓글 {len(cm)})", "", "| 대상 | 기사 수 | 댓글 수 | + | − | 0 |", "|---|---|---|---|---|---|"]
        for w in top:
            c = tg[w]; sup.append(f"| {w} | {cnt[w]} | {sum(c.values())} | {c['+']} | {c['-']} | {c['0']} |")
        sup.append("")
    json.dump(lv, open("cache/universality/lex_level.json", "w", encoding="utf-8"), ensure_ascii=False)
    open("docs/lexicon_approx_report.md", "w", encoding="utf-8").write("\n".join(L + sup) + "\n"); print("\n".join(L + sup))


def titles(T):
    if T == "지방선거": return {b["url"].split("?")[0]: b["title"] for b in json.load(open("cache/지방_선거/all_now_naver/data.json", encoding="utf-8"))["articles"]}
    return {a["u"].split("?")[0]: a["ti"] for a in AX.J(T, "base").get("articles", [])}


def issues():
    """이슈 16 개 (multiview_issue 와 같은 이름 · 같은 소속) 마다 범위 말 몫 · 대상별 방향 -> cache/landscape/lex_issue.json"""
    from issue_keywords import SRC_ALL, members
    from support_targets import ents
    tp = topics.load(); F = members("main"); out = {}
    for name, ts, EV, d0, d1 in SRC_ALL:
        tt = {}; cm = {}
        for T in ts:
            tt.update(titles(T))
            for x in rows(f"{tp[T]['d']}/full_comments.jsonl"):
                cm.setdefault(x["u"].split("?")[0], []).extend(" ".join(c["text"].split()) for c in x.get("comments", []) if ok(c))
        for i, urls in F[name].items():
            ti = [tt[u] for u in urls if u in tt]; co = [t for u in urls for t in cm.get(u, [])]; r = {"n_art": len(ti), "n_com": len(co), "level": {}}
            for kind, xs in (("기사", ti), ("댓글", co)):
                if not xs: continue
                ls = np.array([level(t) for t in xs]); c = np.bincount(ls, minlength=3) / len(ls); r["level"][kind] = dict(n=len(ls), p0=float(c[0]), p1=float(c[1]), p2=float(c[2]), mean=float(ls.mean()))
            cnt = Counter(f for t in ti for f in ents(t) if f not in PLACE); top = [w for w, _ in cnt.most_common(NT + 4)]; top = [w for w in top if DUP.get(w) not in top][:NT]; tg = {w: Counter() for w in top}
            for t in co:
                d = direction(t)
                for w in top:
                    if any(a in t for a in [w] + ALIAS.get(w, [])): tg[w][d] += 1
            r["targets"] = {w: dict(tg[w], art=cnt[w]) for w in top}; out[f"{name[:2]} · {i}"] = r
            print(name[:2], i, r["n_art"], r["n_com"], r["level"].get("댓글", {}).get("p2"), flush=True)
    json.dump(out, open("cache/landscape/lex_issue.json", "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    issues() if sys.argv[1:] == ["issue"] else main(sys.argv[1:])
