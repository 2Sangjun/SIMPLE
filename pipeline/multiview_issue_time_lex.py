# -*- coding: utf-8 -*-
"""
보편성 · 지지도 (사전 근사) 시간 줄 - 기존 이슈 시간 줄 (multiview_issue_time.json) 에 같은 창 규칙 (D120: 12 -> 24 -> 48 h, 단위 5 이상, 다시 뽑기 100) 으로 더함.
 '보편성' = 창 안 댓글 중 사회 전체 말 (국민 · 우리 사회 ...) 이 든 몫 · '지지도: 대상' = 이슈 대상마다 따로, 창 안 그 대상을 언급한 댓글 중 방향 있는 것의 순지지 (+ − −) ÷ (+ + −) (대상 사이 합치지 않음, 언급 +− 30 이상 위 4). 단위 = 댓글 단 기사. 사전 = lexicon_approx.
python pipeline/multiview_issue_time_lex.py   (먼저 python pipeline/lexicon_approx.py issue)
"""
import json, os, sys
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import topics
from issue_keywords import SRC_ALL, members
from multiview_raw import rows, ok
import multiview_issue_time as MT
import lexicon_approx as LX

# D144 보편성 집단 말 (사전 2 단계): '사회 전체 말' 아래 단계 = 어느 집단의 일로 말하나. 범주 여섯 (세대 · 성별 · 지역 · 직업 · 계층 · 정치 지지층), 낱말 고정.
import re
GCAT = {"세대": r"(청년|젊은 ?세대|[2-3]0 ?대|[4-6]0 ?대|노인|중장년|어르신|노년|기성세대|MZ|청소년|아이들|학생)", "성별": r"(여성|남성|여자|남자|페미|아줌마|아저씨)",
        "지역": r"(영남|호남|수도권|지방|서울|부산|대구|광주|전라도|경상도|충청|강원|제주|지역)", "직업": r"(자영업|소상공인|노동자|직장인|근로자|공무원|군인|경찰|검사|판사|기자|의사|교사|농민|기업|업계|택시|운전)",
        "계층": r"(서민|취약계층|중산층|저소득|부자|재벌|빈곤|약자|장애인|청약|무주택|세입자|월세)", "지지층": r"(지지층|지지자|유권자|보수|진보|좌파|우파|여당|야당|민주당|국민의 ?힘|국힘)"}
GRE = {k: re.compile(v) for k, v in GCAT.items()}
P = f"cache/landscape/multiview_issue_time{MT.SFX}.json"; NT_MIN = 30; NT_SHOW = 4; MINC = 1   # 창 안 분모 댓글 10 미만이면 값 없음


def main():
    F = members("main"); LI = json.load(open("cache/landscape/lex_issue.json", encoding="utf-8")); res = json.load(open(P, encoding="utf-8"))
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                per[i] = [(c, " ".join(c["text"].split())) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c) and c.get("date")]
        for iss, v in F[name].items():
            key = f"{name[:2]} · {iss}"; idx = np.array([row[u] for u in v if u in row]); tgs = LI[key]["targets"]
            top = sorted([w for w in tgs if tgs[w].get("+", 0) + tgs[w].get("-", 0) >= NT_MIN], key=lambda w: -(tgs[w].get("+", 0) + tgs[w].get("-", 0)))[:NT_SHOW]
            for k0 in [k for k in res[key] if k.startswith("지지도")]: res[key].pop(k0)
            CT = {}
            for j in idx:
                L = []
                for c, t in per.get(j, []):
                    h = (datetime.fromisoformat(c["date"][:19]) - ref).total_seconds() / 3600; row_ = [h, 1.0 if LX.ALL_RE.search(t) else 0.0]
                    for w in top:
                        d = LX.direction(t) if any(a in t for a in [w] + LX.ALIAS.get(w, [])) else "0"; row_ += [1.0 if d == "+" else 0.0, 1.0 if d == "-" else 0.0]
                    row_ += [1.0 if GRE[k].search(t) else 0.0 for k in GCAT]; L.append(row_)
                CT[j] = np.array(L) if L else np.zeros((0, 2 + 2 * len(top) + len(GCAT)))
            G = MT.grid(D, idx, CT); units = [j for j in idx if j in CT and len(CT[j])]; ut = [CT[j][:, 0] for j in units]
            def f_all(u, m):
                a = b = 0.0
                for k in u: s = m[k]; a += CT[units[k]][s, 1].sum(); b += s.sum()
                return a / b if b >= MINC else None
            def f_t(ci):
                def f(u, m):
                    pl = mi = 0.0
                    for k in u: s = m[k]; pl += CT[units[k]][s, 2 + 2 * ci].sum(); mi += CT[units[k]][s, 3 + 2 * ci].sum()
                    return (pl - mi) / (pl + mi) if pl + mi >= MINC else None
                return f
            g0 = 2 + 2 * len(top)
            def f_grp(u, m):   # 집단 말 몫 = 범주 여섯 중 하나라도 든 댓글 몫
                a = b = 0.0
                for k in u: s = m[k]; a += (CT[units[k]][s, g0:].sum(1) > 0).sum(); b += s.sum()
                return a / b if b >= MINC else None
            def f_div(u, m):   # 집단 종류 = 범주별 댓글 수의 실효 개수 exp(엔트로피), 집단 말 댓글 10 미만이면 값 없음
                c = np.zeros(len(GCAT)); n = 0
                for k in u: s = m[k]; c += CT[units[k]][s, g0:].sum(0); n += (CT[units[k]][s, g0:].sum(1) > 0).sum()
                if n < MINC: return None
                p = c[c > 0] / c.sum(); return float(np.exp(-(p * np.log(p)).sum()))
            jobs = [("보편성 전체 말", f_all), ("보편성 집단 말", f_grp), ("보편성 집단 종류", f_div)] + [("지지도: " + w, f_t(ci)) for ci, w in enumerate(top)]
            for lab, fv in jobs:
                MT.WS = MT.WS_WIDE if lab.startswith("지지도") else MT.WS_BASE   # 12/03: 지지도는 방향 있는 댓글 10 개를 채우려 96 · 192 h 까지 넓힘 (12 · 24 · 48 h 만 쓰면 댓글이 몰린 날만 점이 남았음)
                r = MT.series(G, ref, key, lab, ut, fv); MT.WS = MT.WS_BASE; r["W"] = 48 if lab.startswith("지지도") else r["W"]; allu = np.arange(len(units)); mm = [np.ones(len(t), bool) for t in ut]
                r["pv"] = fv(allu, mm); res[key][lab] = r
                print(key, lab, len(r["pts"]), "pv", None if r["pv"] is None else round(r["pv"], 3), "Rt", None if r["Rt"] is None else round(r["Rt"], 2), flush=True)
    json.dump(res, open(P, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
