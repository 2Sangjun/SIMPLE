# -*- coding: utf-8 -*-
"""정서 지도 칸 퍼뜨리기 (12/19, LLM 없음): 지도 점 전부에 D164 정서 칸 (4x4, emotion_llm_heat.place) 을 추정해 점 색으로 쓴다.
 학습 = LLM 감정 판정 표본 댓글 중 배치된 감정 낱말이 있는 것 (이슈 16 개 합침), 라벨 = 가장 큰 몫의 칸.
 입력 = emotion_map_spread.py 와 같음 [bge 임베딩 1024 + 글자 1~3 gram tf-idf (본문 앞 160자)] -> 다항 로지스틱.
 이슈마다 칸 몫 맞춤: 칸 확률에 칸별 로그 보정값을 더해, 점 칸 비율 = 그 이슈 히트맵 칸 몫 (지수와 같은 값) 이 되게 함. 어느 댓글이 어느 칸인지는 모델 확률 순.
 판정 댓글 자신은 LLM 라벨 그대로 (ecs = 1), 나머지는 추정 (ecs = 0). 5-겹 교차 (12/19): 정확도 .59 (최빈 칸 .51), 조롱·경멸 재현율 .86 · 분노 .54. 5-겹 교차 정확도 · 이슈 단위 일치 (추정 칸 몫 vs 히트맵 칸 몫) 를 찍는다.
python pipeline/emotion_map_cell.py -> cache/landscape/emotion_map_cell.json {이슈: {ec: 칸 번호, ecp: 그 칸 확률 %, ecs: 1 = LLM 판정}} (지도 점 순서)
"""
import json, os, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "pipeline")
import numpy as np
from collections import Counter
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import multiview_conflict_field as CF
import emotion_cb_issue as EI
import emotion_llm_heat as LH
from emotion_map_spread import feats
OUT = "cache/landscape/emotion_map_cell.json"; MINC = 15   # 학습 댓글이 MINC 개 미만인 칸은 가장 가까운 큰 칸으로 합치지 않고 그냥 뺌 (확률 0)


def fit(X, tx, y):
    tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, sublinear_tf=True).fit(tx)
    return tv, LogisticRegression(C=2, max_iter=4000, class_weight=None).fit(feats(tv, X, tx), y)


def pred(M, X, tx):
    tv, lg = M; P = lg.predict_proba(feats(tv, X, tx)); return P, lg.classes_


def main():
    W = LH.place(); rows = EI.comment_rows()
    T = json.load(open("cache/landscape/multiview_conflict_map_text.json", encoding="utf-8"))
    heat = json.load(open("cache/landscape/emotion_llm_heat.json", encoding="utf-8"))
    PX = {}; tr = []; EM = {}
    for NAME in T:
        src = [ts for nm, ts, *_ in CF.SRC_ALL if NAME.startswith(nm[:2] + " · ")][0]
        key = tuple(src)
        if key not in EM:   # 지도 점 글 (본문 앞 160자) -> bge 임베딩 (CF.load 는 기사 분할 캐시가 있어야 해서 대신 글로 찾음)
            EM[key] = {}
            for t_ in src:
                for k_, v_ in CF.emb(t_).items(): EM[key].setdefault(CF.nz(k_)[:160], v_)
        X = np.asarray([EM[key].get(t, np.zeros(1024, np.float32)) for t in T[NAME]], np.float32)
        miss = int((np.abs(X).sum(1) == 0).sum()); X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        if miss: print("임베딩 못 찾은 점", NAME, miss, "/", len(X))
        PX[NAME] = X; pos = {}
        for j, t in enumerate(T[NAME]): pos.setdefault(t, []).append(j)
        used = set()
        for x, r in rows:
            if x["issue"] != NAME: continue
            c = [j for j in pos.get(CF.nz(x["text"])[:160], []) if j not in used]
            if not c: continue
            used.add(c[0])
            if r["none"]: continue
            v = np.zeros(16)
            for w, a in r["w"].items():
                if w in W: v[W[w]] += a
            if v.max() > 0: tr.append((NAME, c[0], int(v.argmax())))
    cnt = Counter(a[2] for a in tr); keep = {k for k, v in cnt.items() if v >= MINC}
    print("학습 댓글", len(tr), "칸별", sorted(cnt.items(), key=lambda z: -z[1]), "쓰는 칸", sorted(keep))
    tr = [a for a in tr if a[2] in keep]
    Xt = np.vstack([PX[a[0]][a[1]] for a in tr]); tt = np.array([T[a[0]][a[1]] for a in tr]); y = np.array([a[2] for a in tr])
    oof = np.zeros(len(tr), int)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xt, y):
        P, cl = pred(fit(Xt[a], tt[a], y[a]), Xt[b], tt[b]); oof[b] = cl[P.argmax(1)]
    base = Counter(y).most_common(1)[0][1] / len(y)
    print(f"5-겹 교차 정확도 {np.mean(oof == y):.3f} (가장 흔한 칸만 찍으면 {base:.3f}), 조롱·경멸(9) / 분노(12) 재현율 "
          f"{np.mean(oof[y == 9] == 9):.2f} / {np.mean(oof[y == 12] == 12):.2f}")
    M = fit(Xt, tt, y); own = {(a[0], a[1]): a[2] for a in tr}; out = {}; cmp_ = []
    for NAME, X in PX.items():
        P, cl = pred(M, X, np.array(T[NAME])); h = heat.get(NAME)
        L = np.log(np.maximum(P, 1e-9)); bias = np.zeros(len(cl))
        if h:   # 칸 몫 맞춤: argmax 로 뽑힌 칸 비율이 이 이슈 히트맵 칸 몫 (쓰는 칸끼리 다시 나눔) 과 같아지게 칸마다 로그 보정값을 더함
            tg = np.array([h["c"][c] for c in cl]) + 1e-4; tg /= tg.sum()
            for _ in range(300):
                sh = np.bincount((L + bias).argmax(1), minlength=len(cl)) / len(L) + 1e-4
                bias += .3 * (np.log(tg) - np.log(sh))
        Q = np.exp(L + bias); Q /= Q.sum(1, keepdims=True)
        ec = cl[Q.argmax(1)].astype(int); ecp = (Q.max(1) * 100).round().astype(int); ecs = np.zeros(len(ec), int)
        for (nm, j), c in own.items():
            if nm == NAME: ec[j], ecp[j], ecs[j] = c, 100, 1
        out[NAME] = dict(ec=ec.tolist(), ecp=ecp.tolist(), ecs=ecs.tolist())
        if h: cmp_.append((NAME, h["c"][9] - h["c"][12], np.mean(ec == 9) - np.mean(ec == 12)))
    r = spearmanr([c[1] for c in cmp_], [c[2] for c in cmp_])[0]
    print(f"이슈 단위 일치: (조롱·경멸 - 분노) 히트맵 몫 vs 추정 점 몫 spearman {r:.2f} (n={len(cmp_)})")
    for nm, a, b in sorted(cmp_, key=lambda z: -z[1]): print(f"  {nm[:22]:24s} 히트맵 {a:+.2f}  점 {b:+.2f}")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":")); print(OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
