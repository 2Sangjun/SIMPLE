# -*- coding: utf-8 -*-
"""정서 사전확률 보정 실험 (12/06, 개발용 - 규칙 안 바꿈).

문제: 1순위가 불평/불만 · 화남/분노 두 라벨에 45.6% 몰린다. KOTE 에서 가장 큰 두 클래스라
클래스 사전확률 효과일 수 있다. 보정을 넣으면 분포가 덜 몰리는지, 이슈 간 변별이 늘어나는지 본다.

보정 후보 (댓글 하나의 43 라벨 확률 P 에 대해):
  raw    : P 그대로 (지금 값)
  prior  : P / KOTE정답률      (사전확률 나누기)
  prior5 : P / sqrt(KOTE정답률)
  temp   : P ** 0.5            (사전 무관, 분포 평평하게)
각각 행 합 = 1 로 맞춘 뒤 1순위 라벨 · 범주를 센다.

  python pipeline/emotion_prior_check.py -> docs/emotion_prior_check.md
"""
import json, os, pickle, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from emotion_cats import EMO_CATS, EMO_ETC, CAT2NAME, LAB2CAT

RAW = "external/kote/raw.json"; PK = "cache/landscape/kote_model.pkl"; REP = "docs/emotion_prior_check.md"
PAIRS = [("raw", "지금"), ("prior", "사전확률 나누기"), ("prior5", "sqrt 사전확률"), ("temp", "제곱근 평평화")]


def base_rates():
    d = json.load(open(RAW, encoding="utf-8")); c = collections.Counter(); n = 0
    for v in d.values():
        k = collections.Counter()
        for r in v["labels"].values():
            for l in set(r): k[l] += 1
        for l, x in k.items():
            if x >= 2 and l != "없음": c[l] += 1
        n += 1
    return {l: c[l] / n for l in c}, n


def adjust(P, labs, base, how):
    Q = P.astype(np.float64)
    if how == "prior":
        Q = Q / np.array([base[l] for l in labs])[None, :]
    elif how == "prior5":
        Q = Q / np.sqrt(np.array([base[l] for l in labs]))[None, :]
    elif how == "temp":
        Q = np.sqrt(Q)
    s = Q.sum(1, keepdims=True); s[s <= 0] = 1
    return Q / s


def ent_eff(share):
    p = np.array([v for v in share.values() if v > 0]); p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    import topics
    from issue_keywords import SRC_ALL, members
    from multiview_raw import rows, ok
    import multiview_issue_time as MT
    base, ndoc = base_rates()
    m = pickle.load(open(PK, "rb")); vec, clf, labs = m["vec"], m["clf"], m["labs"]
    F = members("main")
    maincats = [c["key"] for c in EMO_CATS if c["main"]]
    catlab = {k: [l for l in labs if LAB2CAT[l] == k] for k in CAT2NAME}
    res = {}   # (how, issue) -> dict
    for name, ts, EV, d0, d1 in SRC_ALL:
        D, row, ref = MT.combine_h(ts); per = {}
        for T in ts:
            for x in rows(f"{topics.load()[T]['d']}/full_comments.jsonl"):
                i = row.get(x.get("u", "").split("?")[0])
                if i is None or i in per: continue
                per[i] = [" ".join(c["text"].split()) for c in x.get("comments", []) if (c.get("level") or 1) in (1, "1") and ok(c)]
        for iss, v in F[name].items():
            T = [t for j in (row[u] for u in v if u in row) for t in per.get(j, [])]
            if not T: continue
            P = clf.predict_proba(vec.transform(T)); key = f"{name[:2]} · {iss}"
            for how, _ in PAIRS:
                Q = adjust(P, labs, base, how)
                top = Q.argmax(1)
                labshare = {l: float(np.bincount(top, minlength=len(labs))[j] / len(T)) for j, l in enumerate(labs)}
                cshare = {k: float(sum(labshare[l] for l in catlab[k])) for k in CAT2NAME}
                res[(how, key)] = dict(n=len(T), lab=labshare, cat=cshare)
            print(key, len(T), flush=True)

    def grp(k):
        if "부캉이" in k: return "부캉이"
        if k.startswith("특검"): return "특검"
        if k.startswith("북한"): return "북한"
        return "지방"

    L = ["# 정서 사전확률 보정 실험 (12/06, 개발용)", "",
         "`python pipeline/emotion_prior_check.py`. 규칙은 안 바꿨다. 1순위가 불평 · 화남 두 라벨에 몰리는 것이 "
         "클래스 사전확률 효과인지 확인하려고 보정 네 가지를 같은 댓글에 걸어 비교한다.", "",
         f"KOTE 학습 정답률 = 평가자 2명 이상 기준 ({ndoc:,}건). 우리 16 이슈 · 댓글 98,525개.", "",
         "## 1. 라벨 몰림 (전체 16 이슈 1순위)", "",
         "| 보정 | 불평+화남 | 상위 2 라벨 | 유효 라벨 수 | 냉소가 1순위인 이슈 |", "|---|---|---|---|---|"]
    allkeys = [k for (how, k) in res if how == "raw"]
    N = sum(res[("raw", k)]["n"] for k in allkeys)
    for how, nm in PAIRS:
        agg = {l: sum(res[(how, k)]["lab"][l] * res[(how, k)]["n"] for k in allkeys) / N for l in labs}
        top2 = sum(sorted(agg.values(), reverse=True)[:2])
        cs = {k: sum(res[(how, k)]["cat"]["cynic"] * res[(how, k)]["n"] for k in allkeys) / N for k in allkeys}
        ncy = sum(1 for k in allkeys if max(maincats, key=lambda c: res[(how, k)]["cat"][c]) == "cynic")
        L.append(f"| {nm} | {agg['불평/불만'] + agg['화남/분노']:.3f} | {top2:.3f} | {ent_eff(agg):.1f} | {ncy}/16 |")
    L += ["", "## 2. 범주 몫 (분노 뺀 댓글 안, 댓글 수 가중)", "",
          "| 보정 | 묶음 | 냉소/경멸 | 불안/걱정 | 실망/허탈 | 의심/불신 | 응원/기대 | 그 밖 |", "|---|---|---|---|---|---|---|---|"]
    for how, nm in PAIRS:
        for g in ("부캉이", "특검", "북한", "지방"):
            ks = [k for k in allkeys if grp(k) == g]; n = sum(res[(how, k)]["n"] for k in ks)
            row = {c: sum(res[(how, k)]["cat"][c] / max(1 - res[(how, k)]["cat"]["anger"], 1e-9) * res[(how, k)]["n"] for k in ks) / n for c in maincats + ["etc"]}
            L.append(f"| {nm} | {g} | " + " | ".join(f"{row[c]:.3f}" for c in maincats + ["etc"]) + " |")
    L += ["", "## 3. 이슈 간 변별 (정치 15개 범위 · 표준편차)", "",
          "| 보정 | 의심/불신 범위 | 의심/불신 SD | 응원/기대 범위 | 응원/기대 SD | top1 범주 종류 |", "|---|---|---|---|---|---|"]
    for how, nm in PAIRS:
        ks = [k for k in allkeys if "부캉이" not in k]
        def vals(c):
            return np.array([res[(how, k)]["cat"][c] / max(1 - res[(how, k)]["cat"]["anger"], 1e-9) for k in ks])
        dv, sv = vals("distrust"), vals("support")
        kinds = len({max(maincats, key=lambda c: res[(how, k)]["cat"][c]) for k in ks})
        L.append(f"| {nm} | {dv.min():.2f} ~ {dv.max():.2f} | {dv.std():.3f} | {sv.min():.2f} ~ {sv.max():.2f} | {sv.std():.3f} | {kinds} |")
    L += ["", "## 4. 읽기", "",
          "- 사전확률 보정은 **모델이 아니라 표시 방식**을 바꾼다. 학습 · AUC 는 그대로다. 그래서 보정 뒤 값이 "
          "더 그럴듯해 보여도 **정확도가 올랐다는 뜻이 아니다**. 사람 라벨 없이는 어느 쪽이 맞는지 못 정한다.",
          "- 유효 라벨 수가 raw 보다 늘고, 냉소 1순위 이슈가 줄고, 의심 · 응원의 이슈 간 SD 가 커지면 "
          "'몰림이 사전확률 때문' 이라는 신호다. 늘지 않으면 몰림은 모델 · 도메인 문제다.",
          "- 사전확률을 나누는 것은 **KOTE 분포에 맞추는** 일이다. 정치 댓글의 실제 감정 분포가 KOTE 와 다르면 "
          "과보정이 된다. 특히 0.9x 였던 불평 · 화남이 1/3 로 줄고 0.1x 였던 기쁨 · 불안이 3배로 늘 수 있다.",
          "- 채택하려면 D 번호 승인이 필요하다. 사람 라벨 192 가 먼저다.", ""]
    open(REP, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({f"{how}|{k}": v for (how, k), v in res.items()}, open("cache/landscape/emotion_prior_issue.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
