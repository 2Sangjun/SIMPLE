# -*- coding: utf-8 -*-
"""정서 · 요구 사람 대조 결과 (12/06).
문항 = cache/landscape/emotion_items.json, 사람 답 = cache/landscape/emotion_labels.json (/emotion 화면).
모델 = cache/landscape/kote_model.pkl (정서) + pipeline/demand_lex.py classify (요구).
  정서: 모델 범주 1순위 · 상위 2개 vs 사람이 고른 범주 (2개까지). 범주마다 Cohen κ.
  요구: 사전 판정 집합 vs 사람이 고른 유형 (2개까지). 유형마다 κ · 정밀도 · 재현율 · F1.
python pipeline/emotion_check.py  -> cache/landscape/emotion_check.json · docs/emotion_demand_check_report.md
"""
import json, os, pickle, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from emotion_cats import EMO_CATS, EMO_ETC, MAIN_CATS, CAT2NAME, cat_scores, DEMAND_TYPES, DEMAND_NONE, demand_label
from demand_lex import classify as dclassify

ITEMS = "cache/landscape/emotion_items.json"; LABELS = "cache/landscape/emotion_labels.json"
PK = "cache/landscape/kote_model.pkl"; OUT = "cache/landscape/emotion_check.json"; REP = "docs/emotion_demand_check_report.md"
CK = [c["key"] for c in EMO_CATS] + [EMO_ETC["key"]]; EKEYS = [c["key"] for c in EMO_CATS] + ["none"]


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = float((a == b).mean())
    pa, pb = float(a.mean()), float(b.mean()); pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def prf(h, m):
    h, m = np.asarray(h, bool), np.asarray(m, bool); tp = int((h & m).sum())
    p = tp / max(int(m.sum()), 1); r = tp / max(int(h.sum()), 1); return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    if not os.path.exists(LABELS):
        print("사람 답 없음:", LABELS, "- /emotion 에서 먼저 답한다."); return
    D = json.load(open(ITEMS, encoding="utf-8")); L = json.load(open(LABELS, encoding="utf-8"))
    m = pickle.load(open(PK, "rb")); vec, clf, labs = m["vec"], m["clf"], m["labs"]
    it = [x for x in D["items"] if x["id"] in L and L[x["id"]].get("emo") and L[x["id"]].get("dem")]
    print(f"답한 문항 {len(it)} / {len(D['items'])}"); 
    if not it: return
    T = [x["text"] for x in it]; P = clf.predict_proba(vec.transform(T))
    cat = [cat_scores(labs, p) for p in P]
    top = [sorted(c, key=lambda k: -c[k]) for c in cat]
    label = [L[x["id"]]["emo"] for x in it]; dl = [L[x["id"]]["dem"] for x in it]
    dn = [x for x in range(len(it)) if "none" not in label[x]]
    # --- 정서 ---
    t1 = t1in = t2 = 0; n1 = 0
    for i in range(len(it)):
        if i in dn:
            n1 += 1; t1 += top[i][0] == label[i][0]; t1in += top[i][0] in label[i]
        t2 += bool(set(top[i][:2]) & set(label[i]))
    emo = dict(n=len(it), nonzero=len(dn), none=len(it) - len(dn), top1=n1,
               top1_hit=t1 / max(n1, 1), top1_in=t1in / max(n1, 1), top2_cover=t2 / max(len(it), 1), per={})
    for k in CK:
        if k == "etc":   # 사람은 '그 밖' 대신 '감정 없음' 을 고른다 - 그 둘을 같은 칸으로 견준다
            h = ["none" in label[i] for i in range(len(it))]
        else:
            h = [k in label[i] for i in range(len(it))]
        mm = [k in top[i][:2] for i in range(len(it))]
        p, r, f = prf(h, mm); emo["per"][k] = dict(name=CAT2NAME[k], human=int(sum(h)), model=int(sum(mm)), kappa=kappa(h, mm), precision=p, recall=r, f1=f)
    emo["human_prev"] = {k: sum((("none" in label[i]) if k == "none" else (k in label[i])) for i in range(len(it))) / len(it) for k in CK[:-1] + ["none"]}
    emo["model_top1"] = {k: sum(top[i][0] == k for i in range(len(it))) / len(it) for k in CK}
    emo["model_top2"] = {k: sum(k in top[i][:2] for i in range(len(it))) / len(it) for k in CK}
    # 사람이 '감정 없음' 인 문항에서 모델 max 범주 점수
    mx = [max(cat[i].values()) for i in range(len(it))]
    emo["maxscore"] = dict(human_none_median=float(np.median([mx[i] for i in range(len(it)) if "none" in label[i]])) if len(dn) < len(it) else None,
                           human_labeled_median=float(np.median([mx[i] for i in dn])) if dn else None)
    # --- 요구 ---
    dg = dict(n=len(it), human_none=sum("none" in d for d in dl), model_none=0, exact=0, overlap=0, jac=[], per={}, conf=Counter())
    for i in range(len(it)):
        hs = set() if "none" in dl[i] else set(dl[i]); ms = dclassify(T[i])
        dg["model_none"] += (not ms); dg["exact"] += (hs == ms); dg["overlap"] += bool(hs & ms)
        dg["jac"].append(len(hs & ms) / max(len(hs | ms), 1))
        dg["conf"][("·".join(sorted(demand_label(x) for x in hs)) or "없음") + " → " + ("·".join(sorted(demand_label(x) for x in ms)) or "없음")] += 1
    dg["exact"] /= len(it); dg["overlap"] /= len(it); dg["jac"] = float(np.mean(dg["jac"]))
    for d in DEMAND_TYPES:
        k = d["key"]; h = ["none" not in dl[i] and k in dl[i] for i in range(len(it))]; mm = [k in dclassify(T[i]) for i in range(len(it))]
        p, r, f = prf(h, mm); dg["per"][k] = dict(name=d["name"], human=int(sum(h)), model=int(sum(mm)), kappa=kappa(h, mm), precision=p, recall=r, f1=f)
    dg["per"]["none"] = dict(name=DEMAND_NONE["name"], human=dg["human_none"], model=dg["model_none"],
                             kappa=kappa(["none" in x for x in dl], [not dclassify(T[i]) for i in range(len(it))]))
    res = dict(n=len(it), emotion=emo, demand=dg)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # --- report ---
    RN = {k: v["name"] for k, v in emo["per"].items()}; RN.update({d["key"]: d["name"] for d in DEMAND_TYPES})
    Lr = ["# 정서 · 요구 사람 대조 결과 (12/06)", "",
          "`python pipeline/emotion_check.py`. 문항 = 이슈 16 개 × 12 (고정 표본). 답한 문항 %d / %d." % (len(it), len(D["items"])), "",
          "정서 = KOTE 분류기 범주 (1순위 · 상위 2) vs 사람 (2 개까지). 요구 = 사전 판정 vs 사람 (2 개까지). κ 는 우연 일치를 뺀 값 (.61 넘어야 통과라는 기존 문턱).", "",
          "## 정서", "",
          f"사람 1순위: 감정 없음 {emo['none']} / {len(it)} ({emo['none'] / len(it):.0%})",
          f"- 모델 1순위가 사람 1순위와 같음: **{emo['top1_hit']:.2f}** (감정 없음 뺀 {n1} 문항)",
          f"- 모델 1순위가 사람이 고른 둘 중 하나: {emo['top1_in']:.2f}",
          f"- 모델 상위 2 안에 사람이 고른 것 포함: {emo['top2_cover']:.2f}",
          "", "| 범주 | 사람 | 모델 (상위 2) | κ | 정밀도 | 재현율 | F1 |", "|---|---|---|---|---|---|---|"]
    for k, v in emo["per"].items():
        Lr.append(f"| {v['name']} | {v['human']} | {v['model']} | {v['kappa']:.2f} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |")
    Lr += ["", "사람 몫: " + " · ".join(f"{CAT2NAME.get(k, '감정 없음')} {emo['human_prev'][k]:.0%}" for k in EKEYS),
           "", "모델 1순위 몫: " + " · ".join(f"{CAT2NAME[k]} {emo['model_top1'][k]:.0%}" for k in CK),
           "", f"사람이 '감정 없음' 인 문항의 모델 최고 범주 점수 중앙 {emo['maxscore']['human_none_median']} vs 감정 있다 문항 {emo['maxscore']['human_labeled_median']}.",
           "", "## 요구", "",
           f"사람 요구 없음 {dg['human_none']} / {len(it)} ({dg['human_none'] / len(it):.0%}) · 모델 요구 없음 {dg['model_none']}",
           f"- 집합 완전 일치 {dg['exact']:.2f} · 하나라도 겹침 {dg['overlap']:.2f} · 자카드 평균 {dg['jac']:.2f}",
           "", "| 유형 | 사람 | 모델 | κ | 정밀도 | 재현율 | F1 |", "|---|---|---|---|---|---|---|"]
    for k, v in dg["per"].items():
        Lr.append(f"| {v['name']} | {v['human']} | {v['model']} | {v['kappa']:.2f} | " + (f"{v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} |" if "precision" in v else "- | - | - |"))
    Lr += ["", "많이 나온 어긋남 (사람 → 모델):", "", "| 쌍 | 수 |", "|---|---|"]
    shown = 0
    for c, n in dg["conf"].most_common():
        a, _, b = c.partition(" → ")
        if a != b:
            Lr.append(f"| {c} | {n} |"); shown += 1
            if shown >= 12: break
    Lr += ["", "## 읽기", "",
           "- 정서 1순위 맞힘 .6 아래면 1순위 하나로 카드에 쓰기 어렵다. 상위 2 안 포함으로 쓰거나 분포 전체를 보여 준다.",
           "- '감정 없음' 은 KOTE 에 거의 없어 (0.2%) 분류기가 배운 적이 없다. 사람 몫과 모델이 'etc' 로 보내는 몫을 견줘야 한다.",
           "- 요구는 낱말 · 문형 시드의 정밀도 · 재현율이다. 유형마다 사람 수가 적으면 (10 미만) κ 가 흔들린다.", ""]
    open(REP, "w", encoding="utf-8").write("\n".join(Lr) + "\n"); print(open(REP, encoding="utf-8").read()[-1200:])


if __name__ == "__main__":
    main()
