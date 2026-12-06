# -*- coding: utf-8 -*-
"""
D95 일반화 - 난이도 맞춘 주제끼리 비교 (설계 docs/generalization.md 'D95', 결과 보기 전에 고정해 커밋 3f877f6)
-> {SPLIT}/generalization_match.json · docs/generalization_match_report.md   (요청 없음, 비용 0 - 제목 임베딩은 캐시)
python pipeline/generalization_match.py   (generalization.py 다음)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import MINC, NB, clean
from ref_sections import SEC, centroids, topic_emb, unit
from interaction import is_pol, ok
from generalization import MINE, spec, G_of, titles_vec

SPLIT = AX.SPLIT; K = 10; NBIN = 5; MINB = 5


def load(T, CEN, TV_all):
    A = AX.J(T, "base")["articles"]; XI = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8"))
    TT = {(x.get("u") or A[x["i"]].get("u")): A[x["i"]].get("ti") or "" for x in XI}
    d = topics.load()[T]["d"]; E = topic_emb(T); z = np.load(f"{d}/bge_comment_full.npz", allow_pickle=True); EK = {str(k): v for k, v in zip(z["keys"], z["emb"])}; del z
    art = {}
    for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
        x = json.loads(l); u = x.get("u")
        if u not in TT or u not in E or "comments" not in x: continue
        cs = [c for c in x["comments"] if ok(c)]
        if len(cs) < MINC: continue
        ce = [c["text"] for c in cs if c["text"] in EK]
        if len(ce) < MINE or TT[u] not in TV_all: continue
        a = unit(np.asarray(E[u], "float32")); es = SEC[int(np.argmax(CEN @ a))]
        art[u] = dict(C=unit(np.array([EK[t] for t in ce], "float32")), a=a, t=TV_all[TT[u]], pol=is_pol(u, es))
    return art


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; CEN, _ = centroids()
    titles = []
    for T in order:
        A = AX.J(T, "base")["articles"]; XI = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8")); titles += [A[x["i"]].get("ti") or "" for x in XI]
    TV = titles_vec([t for t in titles if t])
    R = {}
    for T in order:
        art = load(T, CEN, TV); oth = [u for u in art if art[u]["pol"] is False]; us = oth if len(oth) >= 5 else list(art)   # 판정 무리 = generalization.py 와 같게
        TA = np.stack([art[u]["a"] for u in us]); S = TA @ TA.T; np.fill_diagonal(S, -np.inf); k = min(K, len(us) - 1)
        diff = np.sort(S, 1)[:, -k:].mean(1); rows = [spec(art[u]["C"], j, TA, art[u]["t"]) for j, u in enumerate(us)]
        R[T] = [(float(d), r) for d, r in zip(diff, rows) if r]
        print(f"{T}: 판정 기사 {len(R[T])} · 난이도 중앙 {np.median([d for d, _ in R[T]]):.3f}", flush=True)
    pooled = np.array([d for T in order for d, _ in R[T]]); edges = np.quantile(pooled, np.linspace(0, 1, NBIN + 1)); edges[-1] += 1e-9
    b_of = lambda d: int(np.clip(np.searchsorted(edges, d, side="right") - 1, 0, NBIN - 1))
    cnt = {T: np.bincount([b_of(d) for d, _ in R[T]], minlength=NBIN) for T in order}
    keep = [b for b in range(NBIN) if all(cnt[T][b] >= MINB for T in order)]
    pb = np.bincount([b_of(d) for d in pooled], minlength=NBIN).astype(float); w = np.array([pb[b] for b in keep]); w = w / w.sum() if len(w) else w
    cover = {T: float(sum(cnt[T][b] for b in keep) / max(len(R[T]), 1)) for T in order}
    def Gm(rows_by_b): return float(sum(wi * G_of(rows_by_b[b]) for wi, b in zip(w, keep)))
    out = dict(D="D95", k=K, nbin=NBIN, edges=edges.tolist(), keep=keep, counts={T: cnt[T].tolist() for T in order}, cover=cover, topic={})
    BS = {}
    for T in order:
        byb = {b: [r for d, r in R[T] if b_of(d) == b] for b in keep}; rt = np.random.default_rng([95, zlib.crc32(T.encode())])
        BS[T] = np.array([Gm({b: [byb[b][i] for i in rt.integers(0, len(byb[b]), len(byb[b]))] for b in keep}) for _ in range(NB)]) if keep else np.array([])
        g = Gm(byb) if keep else np.nan
        out["topic"][T] = dict(G_match=g, ci=[float(np.quantile(BS[T], .025)), float(np.quantile(BS[T], .975))] if keep else None,
                               bins={int(b): dict(n=len(byb[b]), G=G_of(byb[b])) for b in keep}, cover=cover[T])
    G0 = json.load(open(f"{SPLIT}/generalization.json", encoding="utf-8"))["topic"]
    testable = keep and min(cover.values()) >= .5; pairs = []
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            ca, cb = G0[a]["G"]["ci"], G0[b]["G"]["ci"]
            if ca[0] > cb[1] or cb[0] > ca[1]:
                s0 = np.sign(G0[a]["G"]["topic"] - G0[b]["G"]["topic"]); D = BS[a] - BS[b] if keep else np.array([0.])
                lo, hi = float(np.quantile(D, .025)), float(np.quantile(D, .975)); held = bool(testable and np.sign(out["topic"][a]["G_match"] - out["topic"][b]["G_match"]) == s0 and (lo > 0 or hi < 0))
                pairs.append(dict(a=a, b=b, orig=[G0[a]["G"]["topic"], G0[b]["G"]["topic"]], match=[out["topic"][a]["G_match"], out["topic"][b]["G_match"]], d_ci=[lo, hi], held=held))
    out.update(testable=bool(testable), pairs=pairs, all_held=bool(testable and all(p["held"] for p in pairs)))
    json.dump(clean(out), open(f"{SPLIT}/generalization_match.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["# D95 일반화 - 난이도 맞춘 주제끼리 비교 - 결과", "", "`python pipeline/generalization_match.py` 가 만든다 - 손으로 고치지 말 것. 설계 = [generalization.md](generalization.md) 'D95' (결과 보기 전에 고정, 커밋 3f877f6).", "",
         f"난이도 = 판정 무리 안 가장 가까운 기사 {K} 개와의 cos 평균 · 합친 {NBIN} 분위 칸 · 쓰는 칸 {[b + 1 for b in keep]} (네 주제 모두 {MINB} 기사 이상)", "",
         "| 주제 | 원래 G [95%] | 맞춘 G [95%] | 쓰는 칸이 덮는 기사 몫 | 칸별 기사 수 (1 ~ 5 칸) |", "|---|---|---|---|---|"]
    for T in order:
        o = out["topic"][T]; g0 = G0[T]["G"]
        L.append(f"| {T} | {g0['topic']:.3f} [{g0['ci'][0]:.3f}, {g0['ci'][1]:.3f}] | " + (f"{o['G_match']:.3f} [{o['ci'][0]:.3f}, {o['ci'][1]:.3f}]" if o["ci"] else "-") + f" | {o['cover']:.0%} | {' · '.join(map(str, cnt[T].tolist()))} |")
    L += ["", f"검사 가능 (네 주제 모두 절반 이상 덮음): **{'예' if testable else '아니오'}**", "", "| 쌍 (원래 구간 안 겹침) | 원래 G | 맞춘 G | 맞춘 차이 [95%] | 유지 |", "|---|---|---|---|---|"]
    L += [f"| {p['a']} - {p['b']} | {p['orig'][0]:.3f} · {p['orig'][1]:.3f} | {p['match'][0]:.3f} · {p['match'][1]:.3f} | [{p['d_ci'][0]:+.3f}, {p['d_ci'][1]:+.3f}] | {'✓' if p['held'] else '✗ 난이도에 민감'} |" for p in pairs]
    L += ["", f"결론: 주제끼리 비교 = **{'판정 (모든 쌍 유지)' if out['all_held'] else '유지 못 한 쌍은 난이도에 민감 표시' if testable else '검사 불가 - 참고 그대로'}** · 보통 뉴스 판정은 공통 지지가 없어 화면에서 뺌 (D95)"]
    open("docs/generalization_match_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[-12:]))


if __name__ == "__main__":
    main()
