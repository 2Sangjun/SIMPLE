# -*- coding: utf-8 -*-
"""
D99 정치 섹션 정책 - 검사 안 한 지수 (설계 docs/policy_check.md, 결과 보기 전에 고정해 커밋 2f943e0)
-> {SPLIT}/policy_check.json · docs/policy_check_report.md   (요청 없음, 비용 0)
python pipeline/policy_check.py   (relevance · interaction · incivility 다음 - 기사 값 arts 를 씀)
결과의 free[지수] = True 면 그 지수 스크립트가 모든 기사로 판정 (relevance.py · interaction.py · incivility.py 가 읽음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
from social_mbti import NB, clean
from arrival import verdict

SPLIT = AX.SPLIT; MIN = 30
IX = {"rel": ("relevance", "m", "논점 유지"), "k1": ("interaction", "k1", "상호작용"), "inc": ("incivility", "inc", "무례 (탐색)"), "intol": ("incivility", "intol", "불관용 (탐색)")}


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; F = {f: json.load(open(f"{SPLIT}/{f}.json", encoding="utf-8"))["topic"] for f in ("relevance", "interaction", "incivility")}
    out = dict(D="D99", min=MIN, res={}, free={}); L = ["# D99 정치 섹션 정책 - 검사 안 한 지수 - 결과", "", "`python pipeline/policy_check.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [policy_check.md](policy_check.md) (커밋 2f943e0).", "",
                                                    "| 지수 | 주제 | 정치 기사 (n) | 그 밖 기사 (n) | 차이 [95%] | δ | 판정 |", "|---|---|---|---|---|---|---|"]
    for k, (f, key, nm) in IX.items():
        out["res"][k] = {}; same = []
        for T in order:
            o = F[f][T]; A = [z for z in o.get("arts", []) if z.get(key) is not None and np.isfinite(z[key])]
            p = np.array([z[key] for z in A if z.get("pol") is True]); q = np.array([z[key] for z in A if z.get("pol") is False])
            if len(p) < MIN or len(q) < MIN: continue
            dl = (o.get("oth") or o["all"])["res"][key]["delta"]; rt = np.random.default_rng([99, zlib.crc32((T + k).encode())])
            D = [p[rt.integers(0, len(p), len(p))].mean() - q[rt.integers(0, len(q), len(q))].mean() for _ in range(NB)]; lo, hi = np.quantile(D, [.025, .975]); v = verdict(float(lo), float(hi), dl)
            out["res"][k][T] = dict(pol=float(p.mean()), oth=float(q.mean()), n_pol=len(p), n_oth=len(q), d=float(p.mean() - q.mean()), d_ci=[float(lo), float(hi)], delta=dl, verdict=v); same.append(v == "같은 자리")
            L.append(f"| {nm} | {T} | {p.mean():.3f} ({len(p)}) | {q.mean():.3f} ({len(q)}) | {p.mean() - q.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {dl:.3f} | **{v}** |")
        out["free"][k] = bool(same) and len(same) >= 2 and all(same)
        print(nm, " · ".join(f"{T} {x['verdict']}" for T, x in out["res"][k].items()), "→", "모든 기사로" if out["free"][k] else "정치 뺌 그대로", flush=True)
    L += ["", "결론 (두 주제 모두 같은 자리면 모든 기사로 판정): " + " · ".join(f"{IX[k][2]} {'**모든 기사로**' if v else '정치 뺌 그대로'}" for k, v in out["free"].items())]
    json.dump(clean(out), open(f"{SPLIT}/policy_check.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open("docs/policy_check_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
