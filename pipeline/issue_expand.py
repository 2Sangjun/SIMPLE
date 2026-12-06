# -*- coding: utf-8 -*-
"""
이슈 = 제목 사건 키워드 씨앗 + 임베딩으로 넓히기 (12/01 개발자 '그렇게 해줘', D110 결과 뒤 수정 - 본문 매칭이 맞는 비율 약 1/3 이라서)
씨앗 = 제목에 사건 낱말이 모두 있는 기사 (issue_keywords.SPECIAL · NK, 낱말은 안 바꿈)
넓히기 = 씨앗 아닌 기사가 이슈 씨앗 중심 (기사 임베딩 bge 평균, 단위) 과의 코사인이 **씨앗 하나씩 빼고 잰 (leave-one-out) 씨앗 코사인의 5 번째 백분위수** 이상이면 이슈에 넣음. 손 문턱 없음 (백분위수 5 = 씨앗끼리도 5% 는 못 미치는 선).
한 기사가 이슈 여럿에 걸려도 됨 (겹침 보고). 눈 확인 = 넓혀서 들어온 기사 이슈마다 무작위 6 개 (씨앗 110).
python pipeline/issue_expand.py
"""
import json, os, sys
from email.utils import parsedate_to_datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import topics
from ref_sections import topic_emb
from issue_keywords import SRC, hit

PCT = 5; NSHOW = 6; ROUNDUP = ("헤드라인", "라인업", "주요 신문", "사설 모음", "주요 일정", "오늘의", "뉴스투나잇", "조간")


def main():
    L = ["# 이슈 = 제목 키워드 씨앗 + 임베딩으로 넓히기 (D110 결과 뒤 수정, 방법 확인용)", "",
         f"`python pipeline/issue_expand.py`. 씨앗 = 제목에 사건 낱말 모두. 넓히기 = 씨앗 중심과의 코사인이 씨앗 하나씩 빼고 잰 씨앗 코사인의 {PCT} 번째 백분위수 이상. 눈 확인 = 넓혀 들어온 기사 이슈마다 무작위 {NSHOW} 개 (씨앗 110).", ""]
    out = {}; rng = np.random.default_rng(110)
    for name, ts, EV, d0, d1 in SRC:
        A = {}
        for T in ts:
            E = topic_emb(T)
            for b in json.load(open(f"{topics.load()[T]['d']}/bodies.json", encoding="utf-8")):
                t = parsedate_to_datetime(b["pubDate"]).replace(tzinfo=None); u = b["url"].split("?")[0]
                e = E.get(b["url"]) if b["url"] in E else E.get(u)
                if d0 <= t < d1 and e is not None: A.setdefault(u, (b["title"], np.asarray(e, "float32")))
        U = list(A); ti = [A[u][0] for u in U]; X = np.array([A[u][1] for u in U]); X /= np.linalg.norm(X, axis=1, keepdims=True)
        L += [f"## {name} - 임베딩 있는 기사 {len(U):,}", "", "| 이슈 | 씨앗 (제목) | 넓혀 들어옴 | 합 | 문턱 (코사인) | 모음성 제목 (넓힘 중) |", "|---|---|---|---|---|---|"]
        mem = {}; seeds = {}; show = []
        for i, E in EV.items():
            S = np.array(sorted({k for e, ws in E.items() for k, t in enumerate(ti) if hit(t, ws)})); seeds[i] = S
            c = X[S].sum(0); loo = []
            for s in S:
                v = c - X[s]; loo.append(float(X[s] @ v / np.linalg.norm(v)))
            thr = float(np.percentile(loo, PCT)); sim = X @ (c / np.linalg.norm(c))
            ext = np.array([k for k in range(len(U)) if k not in set(S) and sim[k] >= thr]); mem[i] = set(S) | set(ext)
            ru = sum(1 for k in ext if any(w in ti[k] for w in ROUNDUP))
            L.append(f"| {i} | {len(S)} | {len(ext)} | {len(mem[i])} | {thr:.3f} | {ru} |")
            pick = rng.choice(ext, size=min(NSHOW, len(ext)), replace=False) if len(ext) else []
            show.append((i, [ti[k] for k in pick]))
        cov = set().union(*mem.values()); L += ["", f"어느 이슈에도 안 걸린 기사 {len(U) - len(cov)} ({(len(U) - len(cov)) / len(U):.0%})", "",
                                                "이슈 둘 이상에 걸린 기사: " + " · ".join(f"{n}개 이슈 {sum(1 for k in range(len(U)) if sum(k in m for m in mem.values()) == n)}" for n in (2, 3, 4)), "",
                                                "넓혀서 들어온 기사 무작위 표본 (맞는지 눈으로 볼 것):", ""]
        for i, tt in show: L += [f"- **{i}**"] + [f"  - {t[:64]}" for t in tt]
        L += [""]
        out[name] = {i: sorted(U[k] for k in m) for i, m in mem.items()}
    json.dump(out, open("cache/landscape/issue_expand.json", "w", encoding="utf-8"), ensure_ascii=False)
    open("docs/issue_expand_report.md", "w", encoding="utf-8").write(chr(10).join(L) + chr(10))
    print(chr(10).join(L))


if __name__ == "__main__":
    main()
