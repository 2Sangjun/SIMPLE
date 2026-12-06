# -*- coding: utf-8 -*-
"""
이슈 코퍼스 거르기 (12/01 개발자 '그렇게 해보자', D111 뒤) - 기존 article_filter (D04 · D05, 네 주제에 쓴 것) 와 같은 규칙을 이슈마다. 새 손 값 없음.
이슈 소속 후보 = 사건 낱말이 제목 또는 본문 전문에 모두 있는 기사 (issue_keywords, D111)
  제목  : 사건 낱말이 제목에 모두 있음 -> 남김 (씨앗)
  구멍  : 제목에 없고 임베딩 글 (제목 + 앞 512 토큰) 에도 모두는 없음 (전문 어딘가에만) -> 뺌, 단 거리 규칙에서 가까우면 남김
  앞부분: 임베딩 글에 모두 있음 - 모음 아니면 묻지 않고 남김 (D05), 모음 (제목 꼴 · 항목 기호 3 개 이상) 이면 Jev 판정 대기 (OpenRouter 잔액 부족으로 못 부름 → 셈만)
  거리  : 이슈 씨앗 (제목) 중심과의 코사인 거리가 씨앗들의 98% 분위수보다 멀면 far, 구멍 · 모음 중 far 아닌 것은 near_kept (article_filter 와 같음, FAR_Q .98)
python pipeline/issue_filter.py
"""
import json, os, sys
from email.utils import parsedate_to_datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import topics
from ref_sections import topic_emb
from article_filter import lead_of, is_roundup, FAR_Q
from issue_keywords import SRC, hit


def main():
    L = ["# 이슈 코퍼스 거르기 (기존 거르기 규칙 그대로, Jev 모음 판정 전)", "", "`python pipeline/issue_filter.py`. 규칙 = article_filter (D04 · D05) - 새 손 값 없음. 모음 판정 (Jev) 은 OpenRouter 잔액 부족으로 못 불러 모음 기사는 **셈만** 하고 임시로 남김 (상한), 빼면 하한.", ""]
    out = {}
    for name, ts, EV, d0, d1 in SRC:
        A = {}; full = {}
        for T in ts:
            E = topic_emb(T); d = topics.load()[T]["d"]
            for ln in open(f"{d}/bodies.jsonl", encoding="utf-8"):
                r = json.loads(ln)
                if r.get("body"): full.setdefault(r["url"].split("?")[0], r["body"])
            for b in json.load(open(f"{d}/bodies.json", encoding="utf-8")):
                t = parsedate_to_datetime(b["pubDate"]).replace(tzinfo=None); u = b["url"].split("?")[0]
                e = E.get(b["url"]) if b["url"] in E else E.get(u)
                if d0 <= t < d1 and e is not None: A.setdefault(u, (b["title"], lead_of(b["text"]), np.asarray(e, "float32")))
        U = list(A); ti = [A[u][0] for u in U]; ld = [A[u][1] for u in U]; X = np.array([A[u][2] for u in U]); X /= np.linalg.norm(X, axis=1, keepdims=True)
        ft = [A[u][0] + " " + full.get(u, A[u][1]) for u in U]; rd = [is_roundup(ti[k], full.get(U[k]) or ld[k]) for k in range(len(U))]
        L += [f"## {name} - 임베딩 있는 기사 {len(U):,}", "", "| 이슈 | 제목 (씨앗) | 앞부분 단일 (남김) | 앞부분 모음 (Jev 대기) | 구멍 (전문에만) | 구멍 중 가까워 남김 | 구멍 중 멀어 뺌 | 하한 | 상한 |", "|---|---|---|---|---|---|---|---|---|"]
        out[name] = {}
        for i, E in EV.items():
            tm = {k for e, ws in E.items() for k in range(len(U)) if hit(ti[k], ws)}
            lm = {k for e, ws in E.items() for k in range(len(U)) if k not in tm and hit(ti[k] + " " + ld[k], ws)}
            fm = {k for e, ws in E.items() for k in range(len(U)) if k not in tm and k not in lm and hit(ft[k], ws)}
            S = sorted(tm); o = X[S].mean(0); o /= np.linalg.norm(o); dd = 1 - X @ o; p98 = float(np.quantile(dd[S], FAR_Q))
            single = {k for k in lm if not rd[k]}; roun = {k for k in lm if rd[k]}
            rescue = {k for k in fm | roun if dd[k] <= p98}; hole_near = fm & rescue; hole_far = fm - rescue
            low = tm | single | (rescue & (fm | roun)); up = low | roun
            L.append(f"| {i} | {len(tm)} | {len(single)} | {len(roun)} | {len(fm)} | {len(hole_near)} | {len(hole_far)} | {len(low)} | {len(up)} |")
            out[name][i] = dict(title=sorted(U[k] for k in tm), single=sorted(U[k] for k in single), roundup=sorted(U[k] for k in roun), hole_near=sorted(U[k] for k in hole_near), hole_far=sorted(U[k] for k in hole_far), p98=p98)
        L += [""]
    json.dump(out, open("cache/landscape/issue_filter.json", "w", encoding="utf-8"), ensure_ascii=False)
    open("docs/issue_filter_report.md", "w", encoding="utf-8").write(chr(10).join(L) + chr(10))
    print(chr(10).join(L))


if __name__ == "__main__":
    main()
