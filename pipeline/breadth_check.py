# -*- coding: utf-8 -*-
"""관심의 폭 (재정의 보편성) 시험 12/05: 날짜별 댓글 N 개 고정 표본 -> 작성자 폭, 참여도(댓글 수) 와 스피어만 상관.
python pipeline/breadth_check.py"""
import os, sys, random
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import topics
from multiview_raw import rows, ok
N = 50
for T, v in topics.load().items():
    by = defaultdict(list); au = defaultdict(set)
    for x in rows(f"{v['d']}/full_comments.jsonl"):
        for c in x.get("comments", []):
            if (c.get("level") or 1) in (1, "1") and ok(c) and c.get("author_masked_id"):
                by[c["date"][:10]].append((c["author_masked_id"], x["oid"])); au[c["author_masked_id"]].add(c["date"][:10])
    D = sorted(d for d in by if len(by[d]) >= N); vol, uq, rep, oid = [], [], [], []
    for d in D:
        s = random.Random(5).sample(by[d], N); a = [x[0] for x in s]; cnt = Counter(a)
        vol.append(len(by[d])); uq.append(len(cnt) / N); oid.append(len({x[1] for x in s}) / N)
        rep.append(np.mean([len(au[x]) >= 2 for x in cnt]))   # 여러 날 온 사람 몫
    if len(D) < 5: print(T, "날짜 부족", len(D)); continue
    r = lambda y: spearmanr(vol, y)[0]
    print(f"{T}: 날 {len(D)} · 작성자 고유율 평균 {np.mean(uq):.2f} (sd {np.std(uq):.2f}) ρ(댓글 수)={r(uq):+.2f} · 여러 날 온 사람 {np.mean(rep):.2f} ρ={r(rep):+.2f} · 기사 분산 ρ={r(oid):+.2f}")
