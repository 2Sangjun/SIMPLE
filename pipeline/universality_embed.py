# -*- coding: utf-8 -*-
"""
보편성 임베딩 먼저 (D115, 설계 docs/universality_design.md, 기준 문장은 돌리기 전 고정)
s(x) = 평균 cos(x, 전체 기준 3 문장) - max cos(x, 집단 기준 15 문장)  (단위 길이, 클수록 넓음)
단계 1: python pipeline/universality_embed.py        -> 주제 4 · 특검 · 북한 이슈 기사 s + 댓글 s + 보통 뉴스 대비, cache/universality/s.json · docs/universality_embed_report.md
단계 2: python pipeline/universality_embed.py llm    -> 표본 (주제마다 기사 50 + 댓글 50, 씨앗 115) LLM 0 · 1 · 2 판정 + 스피어만 ρ (D59 GATE .70), docs/universality_llm_report.md
임베딩 = 자체 서버 BAAI/bge-m3 (저장된 임베딩과 코사인 1.000 확인)
"""
import json, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import requests
from dotenv import load_dotenv
import axes as AX
import topics
from multiview_raw import rows, ok
from ref_sections import topic_emb

load_dotenv(); CD = "cache/universality"; REF = "cache/ref/v2"; NB = 200
URL = os.getenv("SIMPLE_LLM_BASE", "http://localhost:8000") + "/api/embeddings"
ALL = ["모든 국민이 영향을 받는 일이다", "우리 사회 전체의 문제다", "누구에게나 해당되는 일이다"]
GRP = ["청년 · 20 ~ 30 대 세대의 일이다", "노인 · 중장년 세대의 일이다", "여성의 일이다", "남성의 일이다", "자영업자 · 소상공인의 일이다", "노동자 · 직장인의 일이다", "농민 · 어민의 일이다",
       "공무원 · 군인 · 경찰의 일이다", "학생 · 청소년 · 학부모의 일이다", "서울 · 수도권 주민의 일이다", "지방 · 특정 지역 주민의 일이다", "저소득 · 취약계층의 일이다", "부동산 · 자산가 · 고소득층의 일이다", "정치인 · 정당 · 정치권 내부의 일이다"]
GRP = GRP   # 14 개 (설계 문서의 '15 개' 는 세어 보니 14 - 문서에 고쳐 적음)
ORDER = ["특검", "부캉이", "북한", "지방선거"]


def unit(x): x = np.asarray(x, "float32"); return x / np.linalg.norm(x, axis=-1, keepdims=True)


def anchors():
    p = f"{CD}/anchors.json"; os.makedirs(CD, exist_ok=True)
    if os.path.exists(p): d = json.load(open(p, encoding="utf-8")); return unit(d["all"]), unit(d["grp"])
    r = requests.post(URL, headers={"Authorization": f"Bearer {os.getenv('DASHSCOPE_API_KEY')}"}, json={"model": "BAAI/bge-m3", "input": ALL + GRP}, timeout=300).json()
    V = [x["embedding"] for x in sorted(r["data"], key=lambda x: x["index"])]; json.dump(dict(all=V[:len(ALL)], grp=V[len(ALL):]), open(p, "w"))
    return unit(V[:len(ALL)]), unit(V[len(ALL):])


def score(X, A, G):
    X = unit(X); a = (X @ A.T).mean(1); g = X @ G.T; return a - g.max(1), g.argmax(1)


def ci(s, rng): b = [s[rng.integers(0, len(s), len(s))].mean() for _ in range(NB)]; return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    A, G = anchors(); rng = np.random.default_rng(115); out = {}
    za = np.load(f"{REF}/bge_article.npz", allow_pickle=True); rs, _ = score(za["emb"], A, G)
    zc = np.load(f"{REF}/bge_comment.npz", allow_pickle=True); rcs, _ = score(zc["emb"], A, G)
    out["ref"] = dict(art_mean=float(rs.mean()), art_sd=float(rs.std()), art_n=len(rs), com_mean=float(rcs.mean()), com_sd=float(rcs.std()), com_n=len(rcs))
    L = ["# 보편성 임베딩 점수 (D115 단계 1)", "", "`python pipeline/universality_embed.py`. s = 평균 cos(전체 기준 3) − max cos(집단 기준 14), 클수록 넓음. 보통 뉴스 대비 z = (평균 − 보통 뉴스 평균) ÷ 보통 뉴스 표준편차. 구간 = 다시 뽑기 95%.", "",
         f"보통 뉴스: 기사 {len(rs)} 평균 {rs.mean():.3f} (sd {rs.std():.3f}) · 댓글 {len(rcs)} 평균 {rcs.mean():.3f} (sd {rcs.std():.3f})", "",
         "| 단위 | 글 | 기사 / 댓글 | 수 | s 평균 | 구간 | 보통 뉴스 대비 z | 가장 가까운 집단 위 3 |", "|---|---|---|---|---|---|---|---|"]
    def line(name, kind, s, gi):
        ref = (rs if kind == "기사" else rcs); lo, hi = ci(s, rng); top = np.bincount(gi, minlength=len(GRP)).argsort()[::-1][:3]
        L.append(f"| {name} | {kind} | {len(s)} | {s.mean():.3f} | {lo:.3f} ~ {hi:.3f} | {(s.mean() - ref.mean()) / ref.std():+.2f} | " + " · ".join(f"{GRP[k][:8]} {np.mean(gi == k):.0%}" for k in top) + " |")
        out[f"{name}|{kind}"] = dict(n=len(s), mean=float(s.mean()), lo=lo, hi=hi, z=float((s.mean() - ref.mean()) / ref.std()))
    show = {}
    F = json.load(open("cache/landscape/issue_filter.json", encoding="utf-8")); Aall = {}
    for T in ORDER:
        v = topics.load()[T]; E = topic_emb(T); arts = AX.J(T, "base")["articles"]; ti = {}
        keys = [a["u"] for a in arts if a["u"] in E or a["u"].split("?")[0] in E]; X = np.array([E[k] if k in E else E[k.split("?")[0]] for k in keys])
        s, gi = score(X, A, G); line(T, "기사", s, gi); Aall.update({k.split("?")[0]: float(x) for k, x in zip(keys, s)}); order = np.argsort(s)
        tt = {a["u"]: a["ti"] for a in arts}; show[T] = (["▼ " + tt[keys[i]][:50] for i in order[:5]], ["▲ " + tt[keys[i]][:50] for i in order[-5:]])
        z = np.load(f"{v['d']}/bge_comment_full.npz", allow_pickle=True); EK = {str(k): e for k, e in zip(z["keys"], z["emb"])}; del z
        txt = [c["text"] for x in rows(f"{v['d']}/full_comments.jsonl") for c in x.get("comments", []) if ok(c) and c["text"] in EK]
        cs, cg = score(np.array([EK[t] for t in txt]), A, G); line(T, "댓글", cs, cg); order = np.argsort(cs)
        show[T + " 댓글"] = (["▼ " + " ".join(txt[i].split())[:50] for i in order[:5]], ["▲ " + " ".join(txt[i].split())[:50] for i in order[-5:]])
    L += ["", "## 이슈 (특검 · 북한, D113 이후 하한 집합 = 제목 + 앞부분 단일 + 구멍 가까움) 기사 s", "", "| 이슈 | 기사 | s 평균 | 구간 | 보통 뉴스 대비 z |", "|---|---|---|---|---|"]
    for name, d in F.items():
        for i, v in d.items():
            us = [u for k in ("title", "single", "hole_near") for u in v[k] if u in Aall]
            if len(us) < 10: continue
            s = np.array([Aall[u] for u in us]); lo, hi = ci(s, rng); L.append(f"| {name[:2]} · {i} | {len(s)} | {s.mean():.3f} | {lo:.3f} ~ {hi:.3f} | {(s.mean() - rs.mean()) / rs.std():+.2f} |")
            out[f"{name[:2]} · {i}|이슈"] = dict(n=len(s), mean=float(s.mean()), lo=lo, hi=hi)
    L += ["", "## 눈 확인 - s 가 가장 낮은 5 (▼) · 높은 5 (▲)", ""]
    for k, (lo_, hi_) in show.items(): L += [f"**{k}**", ""] + [f"- {t}" for t in lo_ + hi_] + [""]
    json.dump(out, open(f"{CD}/s.json", "w", encoding="utf-8"), ensure_ascii=False); open("docs/universality_embed_report.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def ask(items):
    from support_targets import llm
    body = chr(10).join(f"{k + 1}. {t}" for k, t in enumerate(items))
    r = llm(f"""뉴스 기사 · 댓글 {len(items)} 개다. 글마다 **누구의 일로 이야기되는지** 고르라. 글에 쓰인 것만 보고 하나만.
2 = 사회 전체의 일 (국민 모두 · 모든 사람 · 우리 사회)
1 = 여러 집단에 걸친 일
0 = 한 사람 · 한 기관 · 한 집단 안의 일

{body}

출력은 JSON 하나만: {{"items": [{{"i": 1, "level": 0 또는 1 또는 2}}, ...]}} (글 {len(items)} 개 모두)""")
    try: return {int(x["i"]) - 1: int(x["level"]) for x in (r or {}).get("items", [])}
    except (KeyError, ValueError, TypeError): return {}


def llm_stage():
    import concurrent.futures as cf, threading
    from scipy.stats import spearmanr
    A, G = anchors(); cp = f"{CD}/llm_level.json"; C = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else {}; lock = threading.Lock(); S = []
    for T in ORDER:
        v = topics.load()[T]; E = topic_emb(T); arts = [a for a in AX.J(T, "base")["articles"] if a["u"] in E or a["u"].split("?")[0] in E]
        rg = np.random.default_rng([115, zlib.crc32(T.encode())]); pa = [arts[i] for i in rg.choice(len(arts), 50, replace=False)]
        bt = {b["url"].split("?")[0]: b["text"] for b in json.load(open(f"{v['d']}/bodies.json" if os.path.exists(f"{v['d']}/bodies.json") else v["bod"], encoding="utf-8"))}
        for a in pa:
            k = a["u"] if a["u"] in E else a["u"].split("?")[0]; S.append((T, "기사", a["u"], f"{a['ti']} - " + " ".join(bt.get(a["u"].split("?")[0], "").split())[:300], E[k]))
        z = np.load(f"{v['d']}/bge_comment_full.npz", allow_pickle=True); EK = {str(k): e for k, e in zip(z["keys"], z["emb"])}; del z
        txt = [" ".join(c["text"].split())[:150] for x in rows(f"{v['d']}/full_comments.jsonl") for c in x.get("comments", []) if ok(c) and c["text"] in EK and (c.get("level") or 1) in (1, "1")]
        raw = {" ".join(t.split())[:150]: t for t in txt}
        for t in rg.choice(len(txt), 50, replace=False): S.append((T, "댓글", f"c{t}", txt[t], EK[next(k for k in EK if " ".join(k.split())[:150] == txt[t])]))
    sc, _ = score(np.array([x[4] for x in S]), A, G); jobs = [(i, S[i:i + 10]) for i in range(0, len(S), 10)]
    def one(j):
        i, b = j
        if str(i) in C: return
        r = ask([x[3] for x in b])
        if r:
            with lock: C[str(i)] = {str(k): v for k, v in r.items()}; json.dump(C, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    with cf.ThreadPoolExecutor(2) as ex: list(ex.map(one, jobs))
    lv = {}
    for i, b in jobs:
        for k, v in C.get(str(i), {}).items():
            if int(k) < len(b) and v in (0, 1, 2): lv[i + int(k)] = v
    L = ["# 보편성 임베딩 점수 vs LLM 판정 (D115 단계 2)", "", "표본 = 주제마다 기사 50 + 댓글 50 (씨앗 115) = 400 글, 자체 서버 Qwen3.8 0 · 1 · 2. 통과 = 스피어만 ρ ≥ .70 (D59 GATE).", "", f"판정 받은 글 {len(lv)} / {len(S)}", "", "| 묶음 | n | ρ (s ↔ LLM 단계) | LLM 단계 평균 | 0 · 1 · 2 몫 |", "|---|---|---|---|---|"]
    def row(name, idx):
        idx = [i for i in idx if i in lv]
        if len(idx) < 10: return
        r = spearmanr(sc[idx], [lv[i] for i in idx])[0]; c = np.bincount([lv[i] for i in idx], minlength=3) / len(idx)
        L.append(f"| {name} | {len(idx)} | {r:.2f} | {np.mean([lv[i] for i in idx]):.2f} | {c[0]:.0%} · {c[1]:.0%} · {c[2]:.0%} |")
    row("전체", range(len(S))); row("기사", [i for i, x in enumerate(S) if x[1] == "기사"]); row("댓글", [i for i, x in enumerate(S) if x[1] == "댓글"])
    for T in ORDER:
        for kd in ("기사", "댓글"): row(f"{T} {kd}", [i for i, x in enumerate(S) if x[0] == T and x[1] == kd])
    open("docs/universality_llm_report.md", "w", encoding="utf-8").write(chr(10).join(L) + chr(10)); print(chr(10).join(L))


if __name__ == "__main__":
    llm_stage() if sys.argv[1:] == ["llm"] else main()
