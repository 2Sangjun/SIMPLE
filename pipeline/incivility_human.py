# -*- coding: utf-8 -*-
"""
D90 사람 대조 결과 (설계 docs/incivility.md, 커밋 10fe486) - cache/hostile/civil_items.json + civil_labels.json
-> {SPLIT}/incivility_human.json · docs/incivility_human_report.md   (요청 없음, LLM 없음)

축마다 모델 (≥ .5) vs 사람 (애매 = 아니오) Cohen κ - 통과 = κ ≥ GATE (.61). 함께: 애매 = 예 κ · 문턱 .3 · .7 κ ·
층 무게로 되돌린 정밀도 · 재현율 · 코더 안 일치도 (2 차, 안정성) · 불관용 대상 집단별 모델이 놓친 몫.
python pipeline/incivility_human.py   (1 차를 다 마친 뒤 - 2 차는 있으면 함께)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from measures import GATE

MSUF = "_kmhas" if os.getenv("INC_MODEL") == "kmhas" else ""   # D97 새 모델 · 새 문항 150 (/civil2)
SPLIT = AX.SPLIT; AXN = {"inc": "무례", "intol": "불관용"}; MK = {"inc": "inc", "intol": "hate"}


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool); po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main():
    D90 = MSUF and os.getenv("INC_SET") == "d90"   # D97 고침: 새 모델을 D90 200 문항으로 (개발자 11/25) - 층 · 무게는 옛 모델 기준 그대로
    X = json.load(open(f"cache/hostile/civil_items{'' if D90 else MSUF}.json", encoding="utf-8")); L = json.load(open(f"cache/hostile/civil_labels{'' if D90 else MSUF}.json", encoding="utf-8"))
    if D90:
        from incivility import comment_flags
        H = json.load(open("cache/hostile/labels_kmhas.json", encoding="utf-8")); fl = comment_flags(H["p"], H["labels"])
        for x in X["items"]: a, b = fl(x["text"]); x["model"] = {"inc": a, "hate": b}
    it = [x for x in X["items"] if x["id"] in L and L[x["id"]].get("inc") and L[x["id"]].get("intol")]
    print(f"1 차 답한 문항 {len(it)} / {len(X['items'])}")
    W = np.array([X["weights"][f"{x['src']}|{x['stratum']}"]["pool"] / X["weights"][f"{x['src']}|{x['stratum']}"]["n"] for x in it])
    out = dict(n=len(it), gate=GATE["kappa"], axes={})
    for a in AXN:
        hum = lambda amb: np.array([L[x["id"]][a] == "y" or (amb and L[x["id"]][a] == "m") for x in it])
        mod = lambda t: np.array([x["model"][MK[a]] >= t for x in it])
        h, m = hum(False), mod(.5)
        prec = float((W * (h & m)).sum() / max((W * m).sum(), 1e-12)); rec = float((W * (h & m)).sum() / max((W * h).sum(), 1e-12))
        k = kappa(h, m)
        o = dict(kappa=k, kappa_amb_yes=kappa(hum(True), m), kappa_t3=kappa(h, mod(.3)), kappa_t7=kappa(h, mod(.7)), precision_w=prec, recall_w=rec,
                 human_yes=int(h.sum()), model_yes=int(m.sum()), amb=int(sum(L[x["id"]][a] == "m" for x in it)), passed=bool(k >= GATE["kappa"]))
        o["pass"] = o.pop("passed")
        if a == "intol":
            miss = {}
            for x, hh, mm in zip(it, h, m):
                if hh:
                    for t in (L[x["id"]].get("tg") or ["(안 고름)"]): z = miss.setdefault(t, [0, 0]); z[0] += 1; z[1] += (not mm)
            o["missed_by_target"] = {t: dict(human=v[0], model_missed=v[1]) for t, v in miss.items()}
        r2 = [x for x in X["items"] if x["id"] in X["round2"] and (x["id"] + "#2") in L and L[x["id"] + "#2"].get(a) and x["id"] in L]
        if r2: o["intra"] = dict(n=len(r2), kappa=kappa([L[x["id"]][a] == "y" for x in r2], [L[x["id"] + "#2"][a] == "y" for x in r2]))
        out["axes"][a] = o
        print(f"{AXN[a]}: κ {k:.2f} ({'통과' if o['pass'] else '못 넘음'}, 문턱 {GATE['kappa']}) · 정밀도 {prec:.2f} · 재현율 {rec:.2f} (층 무게) · 애매 {o['amb']}" + (f" · 코더 안 κ {o['intra']['kappa']:.2f} (n {o['intra']['n']})" if "intra" in o else " · 2 차 아직"))
    json.dump(out, open(f"{SPLIT}/incivility_human{MSUF}{'_d90' if D90 else ''}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    Lr = ["# D90 사람 대조 - 결과", "", "`python pipeline/incivility_human.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [incivility.md](incivility.md) 3 절 (커밋 10fe486).", "",
          f"1 차 답한 문항 {out['n']} · 통과 = 축마다 모델 vs 사람 Cohen κ ≥ {GATE['kappa']} (애매 = 아니오)", "",
          "| 축 | κ | 통과 | 애매 = 예 κ | 문턱 .3 κ | 문턱 .7 κ | 정밀도 (층 무게) | 재현율 (층 무게) | 사람 예 · 모델 예 · 애매 | 코더 안 κ (안정성) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a, o in out["axes"].items():
        Lr.append(f"| {AXN[a]} | {o['kappa']:.2f} | {'✓' if o['pass'] else '✗ → 탐색'} | {o['kappa_amb_yes']:.2f} | {o['kappa_t3']:.2f} | {o['kappa_t7']:.2f} | {o['precision_w']:.2f} | {o['recall_w']:.2f} | {o['human_yes']} · {o['model_yes']} · {o['amb']} | " + (f"{o['intra']['kappa']:.2f} (n {o['intra']['n']})" if "intra" in o else "2 차 아직") + " |")
    if out["axes"]["intol"].get("missed_by_target"):
        Lr += ["", "## 불관용 - 대상 집단별 모델이 놓친 수 (사람 = 예)", ""] + [f"- {t}: 사람 예 {v['human']} · 모델 놓침 {v['model_missed']}" for t, v in out["axes"]["intol"]["missed_by_target"].items()]
    Lr += ["", "코더 안 일치도 = 같은 사람이 7 일 뒤 다시 판정한 일치 (Krippendorff 2004 의 안정성) - 사람 사이 일치도 (재현성) 보다 약한 검사"]
    open(f"docs/incivility_human_report{MSUF}{'_d90' if D90 else ''}.md", "w", encoding="utf-8").write("\n".join(Lr) + "\n")


if __name__ == "__main__":
    main()
