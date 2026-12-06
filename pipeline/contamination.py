# -*- coding: utf-8 -*-
"""
D92 오염도 (설계 docs/contamination.md, 결과 보기 전에 고정해 커밋 0241e64)   (요청 없음, LLM 없음)
  python pipeline/contamination.py          표시 · 지수 -> cache/contam/flags.json · {SPLIT}/contamination.json
  (CONTAM_EXCL=1 로 arrival · voices · interaction · relevance · incivility 를 다시 돌린 뒤)
  python pipeline/contamination.py compare  판정 견줌 -> docs/contamination_report.md
복붙 = 정규화 10 자 이상 같은 글을 다른 가림 ID 둘 이상이 60 분 안에 (무리 전부) · 링크 = URL 꼴, 같은 URL 두 계정 60 분 = 조정 링크.
"""
import json, os, re, sys, zlib
from collections import defaultdict
from datetime import datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import axes as AX
import topics
from social_mbti import MINC, NB, clean
from ref_levels import REF
from ref_sections import SEC, centroids, topic_emb, unit
from arrival import verdict
from interaction import is_pol

SPLIT = AX.SPLIT; MINL = 10; TAU = 60
NORM = lambda t: re.sub(r"[\s\W_]+", "", t.lower())
URL = re.compile(r"https?://\S+|www\.\S+|naver\.me/\S+|youtu\.be/\S+|\b[\w-]+\.(?:com|net|kr|org|co\.kr|me|tv|io)/\S*")
ok = lambda c: str(c.get("deleted")) != "True" and c.get("text") and c.get("date")


def groups(P, key):
    """P = [(키, 분, 가림 ID, 인덱스)] → 표시할 인덱스: 같은 키 · 다른 ID 둘 이상 · 앞뒤 간격 60 분 안에 이어진 무리"""
    by = defaultdict(list); out = set()
    for p in P:
        if p[0]: by[p[0]].append(p)
    for k, v in by.items():
        if len(v) < 2: continue
        v.sort(key=lambda z: z[1]); run = [v[0]]
        for z in v[1:] + [None]:
            if z is not None and z[1] - run[-1][1] <= TAU: run.append(z); continue
            if len({r[2] for r in run}) >= 2: out.update(r[3] for r in run)
            if z is not None: run = [z]
    return out


def flag(arts):
    """arts = [(u, [댓글 dict])] → 댓글마다 (복붙, 링크, 조정 링크)"""
    P, L, ix = [], [], []
    for a, (u, cs) in enumerate(arts):
        for j, c in enumerate(cs):
            t = datetime.fromisoformat(c["date"][:19]).timestamp() / 60; n = NORM(c["text"]); m = URL.search(c["text"])
            P.append((n if len(n) >= MINL else None, t, c.get("author_masked_id"), len(ix))); L.append((m.group(0).rstrip(".,)") if m else None, t, c.get("author_masked_id"), len(ix))); ix.append((a, j))
    cp, cl = groups(P, 0), groups(L, 0)
    return [(k in cp, L[k][0] is not None, k in cl) for k in range(len(ix))], ix


def main():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; CEN, sec = centroids()
    FL = {"c": [], "rows": defaultdict(list)}; RES = {}
    # 보통 뉴스
    R = []
    for l in open(f"{REF}/comments.jsonl", encoding="utf-8"):
        r = json.loads(l); cs = [c for c in r.get("comments", []) if ok(c)]
        if len(cs) >= MINC and sec.get(r["u"]): R.append((r["u"], cs))
    f, ix = flag(R); share = defaultdict(lambda: np.zeros(3)); n = defaultdict(int)
    for (a, j), z in zip(ix, f):
        share[a] += np.array(z, float); n[a] += 1
        if z[0] or z[1]: FL["c"].append(str(R[a][1][j].get("comment_no")))
    RV = [(sec[R[a][0]], share[a] / n[a]) for a in range(len(R))]
    rg = np.random.default_rng([92, 0]); SS, SB, DL = {}, {}, {}
    for k, nm in enumerate(("copy", "link", "any")):
        SS[nm], SB[nm] = {}, {}
        for s in SEC:
            y = np.array([(v[0] if nm == "copy" else v[1] if nm == "link" else min(v[0] + v[1], 1)) for z, v in RV if z == s])
            SS[nm][s] = float(y.mean()) if len(y) else None; SB[nm][s] = np.array([y[rg.integers(0, len(y), len(y))].mean() for _ in range(NB)]) if len(y) >= 3 else None
        DL[nm] = float(np.std([SS[nm][s] for s in SEC if SS[nm][s] is not None], ddof=1))
    print(f"보통 뉴스 기사 {len(R)} · 복붙 {np.mean([v[0] for _, v in RV]):.4f} · 링크 {np.mean([v[1] for _, v in RV]):.4f}")
    for T in order:
        d = topics.load()[T]["d"]; A = AX.J(T, "base")["articles"]; XI = json.load(open(f"{SPLIT}/{T}/index_arts.json", encoding="utf-8"))
        want = {(x.get("u") or A[x["i"]].get("u")) for x in XI}; arts = []
        for l in open(f"{d}/full_comments.jsonl", encoding="utf-8-sig"):
            x = json.loads(l)
            if x.get("u") in want and "comments" in x:
                cs = [c for c in x["comments"] if ok(c)]
                if len(cs) >= MINC: arts.append((x["u"], cs))
        f, ix = flag(arts); share = defaultdict(lambda: np.zeros(3)); n = defaultdict(int); days = defaultdict(lambda: np.zeros(2)); t0 = datetime.fromisoformat(AX.J(T, "base")["issue"]["t0"])
        for (a, j), z in zip(ix, f):
            share[a] += np.array(z, float); n[a] += 1; c = arts[a][1][j]; dd = int((datetime.fromisoformat(c["date"][:19]) - t0).total_seconds() // 86400); days[dd] += [z[0] or z[1], 1]
            if z[0] or z[1]: FL["c"].append(str(c.get("comment_no"))); FL["rows"][arts[a][0]].append(" ".join(c["text"].split())[:80])
        E = topic_emb(T); lab = [SEC[int(np.argmax(CEN @ unit(np.asarray(E[u], "float32"))))] for u, _ in arts if u in E]; w = {s: lab.count(s) / max(len(lab), 1) for s in SEC}
        rt = np.random.default_rng([92, zlib.crc32(T.encode())]); o = {}
        for k, nm in enumerate(("copy", "link", "any")):
            y = np.array([(share[a][0] if nm == "copy" else share[a][1] if nm == "link" else min(share[a][0] + share[a][1], n[a])) / n[a] for a in range(len(arts))])
            TB = np.array([y[rt.integers(0, len(y), len(y))].mean() for _ in range(NB)]); use = [s for s in SEC if w[s] > 0 and SB[nm][s] is not None]; ws = np.array([w[s] for s in use]); ws = ws / ws.sum()
            ref = float(sum(wi * SS[nm][s] for wi, s in zip(ws, use))); RB = sum(wi * SB[nm][s] for wi, s in zip(ws, use)); lo, hi = np.quantile(TB - RB, [.025, .975])
            o[nm] = dict(topic=float(y.mean()), ref=ref, d_ci=[float(lo), float(hi)], verdict=verdict(float(lo), float(hi), DL[nm]))
        o["coord_link"] = int(sum(z[2] for z in f)); o["n"] = len(f); o["days"] = [dict(d=k, share=float(v[0] / v[1]), n=int(v[1])) for k, v in sorted(days.items())]
        RES[T] = o
        print(f"{T}: 댓글 {len(f)} | 복붙 {o['copy']['topic']:.4f} vs {o['copy']['ref']:.4f} {o['copy']['verdict']} · 링크 {o['link']['topic']:.4f} vs {o['link']['ref']:.4f} {o['link']['verdict']} · 조정 링크 댓글 {o['coord_link']} · 표시 합 {o['any']['topic']:.4f}")
    os.makedirs("cache/contam", exist_ok=True); json.dump({"c": FL["c"], "rows": FL["rows"]}, open("cache/contam/flags.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(clean(dict(D="D92", topic=RES, order=order, min_len=MINL, tau=TAU)), open(f"{SPLIT}/contamination.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("표시 댓글", len(FL["c"]))


PICK = {"arrival": lambda t: {"도착 q50": t["res"]["clock"]["q50"]["verdict"]},
        "voices": lambda t: {"결집": (t.get("oth") or t)["res"]["gini"]["verdict"], "누적 이익": (t.get("oth") or t)["res"]["wp"]["verdict"]},
        "interaction": lambda t: {"상호작용 k1": t[t["judge"]]["res"]["k1"]["verdict"], "답글 위치": t[t["judge"]]["res"]["rw"]["verdict"]},
        "relevance": lambda t: {"논점 유지": t[t["judge"]]["res"]["m"]["verdict"]},
        "incivility": lambda t: {"무례": t[t["judge"]]["res"]["inc"]["verdict"], "불관용": t[t["judge"]]["res"]["intol"]["verdict"]}}


def compare():
    order = json.load(open(f"{SPLIT}/meta.json", encoding="utf-8"))["order"]; C = json.load(open(f"{SPLIT}/contamination.json", encoding="utf-8"))
    L = ["# D92 오염도 - 결과", "", "`python pipeline/contamination.py` (+ compare) 가 만든다 - 손으로 고치지 말 것. 설계 = [contamination.md](contamination.md) (결과 보기 전에 고정, 커밋 0241e64).", "",
         "## 오염도 지수 (기사 같은 무게, 같은 섹션 구성 보통 뉴스 D82)", "", "| 주제 | 댓글 | 복붙 주제 · 보통 뉴스 | 판정 | 링크 주제 · 보통 뉴스 | 판정 | 조정 링크 댓글 | 표시 합 |", "|---|---|---|---|---|---|---|---|"]
    for T in order:
        o = C["topic"][T]; L.append(f"| {T} | {o['n']} | {o['copy']['topic']:.2%} · {o['copy']['ref']:.2%} | {o['copy']['verdict']} | {o['link']['topic']:.2%} · {o['link']['ref']:.2%} | {o['link']['verdict']} | {o['coord_link']} | {o['any']['topic']:.2%} |")
    L += ["", "## 보정 검사 - 표시 댓글을 빼고 다시 낸 판정", "", "| 주제 | 지표 | 원래 | 뺀 뒤 | |", "|---|---|---|---|---|"]; sens = []
    for nm, f in PICK.items():
        if not (os.path.exists(f"{SPLIT}/{nm}.json") and os.path.exists(f"{SPLIT}/{nm}_clean.json")): L.append(f"| - | {nm} | (아직 안 돌림) | | |"); continue
        A, B = json.load(open(f"{SPLIT}/{nm}.json", encoding="utf-8")), json.load(open(f"{SPLIT}/{nm}_clean.json", encoding="utf-8"))
        for T in order:
            a, b = f(A["topic"][T]), f(B["topic"][T])
            for k in a:
                same = a[k] == b[k]; sens += [] if same else [f"{T} {k}"]
                L.append(f"| {T} | {k} | {a[k]} | {b[k]} | {'오염과 무관' if same else '**오염에 민감**'} |")
    L += ["", "오염에 민감: " + (" · ".join(sens) if sens else "없음")]
    open("docs/contamination_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("민감:", sens or "없음")


if __name__ == "__main__":
    compare() if sys.argv[1:] == ["compare"] else main()
